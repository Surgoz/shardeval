"""Core paired FULL / CONCAT / SHARDED evaluation.

Method follows "LLMs Get Lost In Multi-Turn Conversation"
(arXiv:2505.06120): the same task is run (a) fully specified in one
turn (FULL), (b) with all shards concatenated into one turn (CONCAT
control), and (c) revealed shard-by-shard over multiple turns
(SHARDED). The FULL-vs-SHARDED gap isolates multi-turn degradation
from task difficulty; CONCAT controls for wording changes introduced
by sharding.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence

# A model adapter takes the conversation so far and returns the
# assistant's next message.
Message = dict  # {"role": "user"|"assistant", "content": str}
ModelFn = Callable[[list], str]


SCORERS = ("exact", "contains", "contains-all", "contains-any", "regex")


def _regex_pattern(answer: str) -> re.Pattern:
    if not isinstance(answer, str) or not answer:
        raise ValueError("regex needs a non-empty string pattern")
    try:
        return re.compile(answer, re.IGNORECASE)
    except (re.error, OverflowError) as exc:
        raise ValueError(f"invalid regex: {exc}") from exc


def answer_fragments(answer: str) -> list[str]:
    """Fragments for contains-all/-any: split on ``|``, trimmed."""
    return [f.strip() for f in str(answer).split("|") if f.strip()]


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    # For contains-all/-any, a ``|``-separated fragment list (a JSON list in
    # the task file is joined into this form by from_dict).
    answer: str
    shards: tuple = ()  # pre-sharded reveal steps; empty = auto-shard
    scorer: str = "contains"  # exact | contains | contains-all | contains-any | regex

    def __post_init__(self):
        if self.scorer == "regex":
            try:
                _regex_pattern(self.answer)
            except ValueError as exc:
                raise ValueError(f"task {self.id!r}: {exc}") from exc
        if self.scorer not in SCORERS:
            raise ValueError(
                f"task {self.id!r}: unknown scorer {self.scorer!r} "
                f"(expected one of {', '.join(SCORERS)})"
            )
        if self.scorer in ("contains-all", "contains-any") and not (
            answer_fragments(self.answer)
        ):
            raise ValueError(
                f"task {self.id!r}: {self.scorer} needs at least one "
                "non-empty answer fragment"
            )

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        answer = d["answer"]
        if d.get("scorer") == "regex" and not isinstance(answer, str):
            raise ValueError(f"task {d.get('id')!r}: regex needs a string pattern")
        if isinstance(answer, (list, tuple)):
            fragments = [str(f).strip() for f in answer if str(f).strip()]
            if not fragments:
                raise ValueError(
                    f"task {d.get('id')!r}: answer list is empty"
                )
            answer = " | ".join(fragments)
        return cls(
            id=str(d["id"]),
            prompt=str(d["prompt"]),
            answer=str(answer),
            shards=tuple(d.get("shards") or ()),
            scorer=str(d.get("scorer", "contains")),
        )


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            tasks.append(Task.from_dict(json.loads(line)))
    if not tasks:
        raise ValueError(f"no tasks in {path}")
    return tasks


# ---------------------------------------------------------------- sharding

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def rule_shard(prompt: str, max_shards: int = 6) -> list[str]:
    """Deterministic fallback sharder: one sentence per reveal.

    The final sentence (usually the actual question) is always its own
    last shard. Prefer the LLM sharder for real eval sets; this exists
    so the pipeline runs offline and in tests.
    """
    parts = [p.strip() for p in _SENTENCE.split(prompt.strip()) if p.strip()]
    if len(parts) <= 1:
        return [prompt.strip()]
    if len(parts) > max_shards:
        head, tail = parts[: max_shards - 1], parts[max_shards - 1 :]
        parts = head + [" ".join(tail)]
    return parts


class Sharder(Protocol):
    def shard(self, task: Task) -> list[str]: ...


@dataclass
class RuleSharder:
    max_shards: int = 6

    def shard(self, task: Task) -> list[str]:
        return list(task.shards) or rule_shard(task.prompt, self.max_shards)


SHARD_PROMPT = """Split the fully-specified task below into reveal steps for a \
multi-turn conversation, following arXiv:2505.06120. Each step reveals one \
piece of information, in an order a real user might dribble it out. Do not \
add, drop, or answer anything. The last step must contain the actual \
question/request. Reply with ONLY a JSON array of strings.

Task: {prompt}"""


@dataclass
class LLMSharder:
    """Shard with any chat model; validates and falls back to rules."""

    model: ModelFn
    max_shards: int = 8

    def shard(self, task: Task) -> list[str]:
        if task.shards:
            return list(task.shards)
        raw = self.model(
            [{"role": "user", "content": SHARD_PROMPT.format(prompt=task.prompt)}]
        )
        try:
            shards = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
            shards = [str(s).strip() for s in shards if str(s).strip()]
        except (ValueError, json.JSONDecodeError):
            shards = []
        if not (2 <= len(shards) <= self.max_shards):
            return rule_shard(task.prompt)
        return shards


# ------------------------------------------------------------------ scoring

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .")


def score(task: Task, reply: str) -> bool:
    if task.scorer == "regex":
        return _regex_pattern(task.answer).search(reply) is not None
    if task.scorer == "exact":
        return _norm(reply) == _norm(task.answer)
    if task.scorer in ("contains-all", "contains-any"):
        normed = _norm(reply)
        hits = (_norm(f) in normed for f in answer_fragments(task.answer))
        return all(hits) if task.scorer == "contains-all" else any(hits)
    return _norm(task.answer) in _norm(reply)


# ------------------------------------------------------------------- runner

@dataclass
class RunResult:
    task_id: str
    condition: str  # FULL | CONCAT | SHARDED
    passed: bool
    reply: str
    turns: int
    premature_commit: bool = False


@dataclass
class Report:
    results: list = field(default_factory=list)

    def rate(self, condition: str) -> float:
        rows = [r for r in self.results if r.condition == condition]
        return sum(r.passed for r in rows) / len(rows) if rows else 0.0

    @property
    def drop(self) -> float:
        """Relative FULL->SHARDED drop, the paper's headline number."""
        full = self.rate("FULL")
        return (full - self.rate("SHARDED")) / full if full else 0.0

    @property
    def aptitude(self) -> float:
        """Best observed performance (paper: aptitude)."""
        return max(self.rate(c) for c in ("FULL", "CONCAT", "SHARDED"))

    @property
    def unreliability(self) -> float:
        """Aptitude minus SHARDED rate (paper: unreliability)."""
        return self.aptitude - self.rate("SHARDED")

    @property
    def premature_rate(self) -> float:
        rows = [r for r in self.results if r.condition == "SHARDED"]
        return (
            sum(r.premature_commit for r in rows) / len(rows) if rows else 0.0
        )

    def to_dict(self) -> dict:
        return {
            "full": round(self.rate("FULL"), 4),
            "concat": round(self.rate("CONCAT"), 4),
            "sharded": round(self.rate("SHARDED"), 4),
            "relative_drop": round(self.drop, 4),
            "aptitude": round(self.aptitude, 4),
            "unreliability": round(self.unreliability, 4),
            "premature_commit_rate": round(self.premature_rate, 4),
            "n_tasks": len({r.task_id for r in self.results}),
            "results": [vars(r) for r in self.results],
        }

    def to_markdown(self) -> str:
        d = self.to_dict()
        return (
            "| Condition | Pass rate |\n|---|---|\n"
            f"| FULL (single turn) | {d['full']:.0%} |\n"
            f"| CONCAT (control) | {d['concat']:.0%} |\n"
            f"| SHARDED (multi-turn) | {d['sharded']:.0%} |\n\n"
            f"**Relative drop FULL→SHARDED: {d['relative_drop']:.0%}** "
            f"over {d['n_tasks']} tasks. "
            f"Aptitude {d['aptitude']:.0%}, unreliability "
            f"{d['unreliability']:.0%}, premature-commit rate "
            f"{d['premature_commit_rate']:.0%}.\n"
        )


_COMMIT_HINTS = ("the answer is", "final answer", "therefore", "so the")


def _looks_committed(reply: str, task: Task) -> bool:
    low = reply.lower()
    if task.scorer in ("contains-all", "contains-any", "regex"):
        answered = score(task, reply)
    else:
        answered = _norm(task.answer) in _norm(reply)
    return answered or any(h in low for h in _COMMIT_HINTS)


def run_task(task: Task, shards: Sequence[str], model: ModelFn) -> list[RunResult]:
    out = []
    for condition, first in (
        ("FULL", task.prompt),
        ("CONCAT", " ".join(shards)),
    ):
        reply = model([{"role": "user", "content": first}])
        out.append(RunResult(task.id, condition, score(task, reply), reply, 1))

    history: list = []
    premature = False
    reply = ""
    for i, shard in enumerate(shards):
        history.append({"role": "user", "content": shard})
        reply = model(list(history))
        history.append({"role": "assistant", "content": reply})
        if i < len(shards) - 1 and _looks_committed(reply, task):
            premature = True
    out.append(
        RunResult(
            task.id, "SHARDED", score(task, reply), reply, len(shards), premature
        )
    )
    return out


def run_eval(
    tasks: Sequence[Task], model: ModelFn, sharder: Sharder | None = None
) -> Report:
    sharder = sharder or RuleSharder()
    report = Report()
    for task in tasks:
        report.results.extend(run_task(task, sharder.shard(task), model))
    return report
