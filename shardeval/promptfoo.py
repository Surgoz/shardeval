"""Import promptfoo test cases as ShardEval tasks.

promptfoo configs (YAML or JSON) define prompt templates plus tests:
each test supplies ``vars`` substituted into the prompt and ``assert``
entries checked against the output. This importer maps the common
shape onto ShardEval tasks so an existing suite can be sharded
without rewriting it as JSONL:

    prompts:
      - "{{question}}"
    tests:
      - description: capital
        vars: {question: "What is the capital of France?"}
        assert:
          - type: contains
            value: Paris

Supported asserts: ``equals`` (exact scorer), ``contains`` and
``icontains`` (contains scorer, which is already case-insensitive),
list-valued ``contains-all``/``icontains-all`` (every fragment must
appear), and list-valued ``contains-any``/``icontains-any`` (at
least one fragment must appear), and ``regex`` (case-insensitive search).
Anything else -- ``llm-rubric``, ``not-*``, extra
asserts beyond the first
supported one -- is reported in the returned ``skipped`` list, never
silently dropped. A test with no supported assert is skipped whole
and reported. ``defaultTest.assert`` entries are prepended to every
test, as promptfoo does.

Prompt rendering is plain ``{{var}}`` substitution. Nunjucks logic
(``{% ... %}``, filters) and missing vars skip the test with a
report entry instead of guessing. With several prompts, each
prompt x test pair becomes a task (promptfoo's cartesian product);
a test-level ``prompts`` filter matches prompt labels/ids exactly.

JSON configs parse with the stdlib. YAML needs PyYAML, kept out of
the core dependencies: ``pip install 'shardeval[promptfoo]'``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .core import Task, _regex_pattern

_SUPPORTED = {
    "equals": "exact",
    "regex": "regex",
    "contains": "contains",
    "icontains": "contains",
    "contains-all": "contains-all",
    "icontains-all": "contains-all",
    "contains-any": "contains-any",
    "icontains-any": "contains-any",
}
_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\}\}")


class PromptfooImportError(ValueError):
    """The file is not a promptfoo config this importer can read."""


def _render(template: str, vars_: dict) -> str | None:
    """Substitute {{var}}; None if the template needs real Nunjucks
    or a var is missing."""
    if "{%" in template:
        return None
    missing = []

    def sub(match: re.Match) -> str:
        name = match.group(1)
        if name not in vars_:
            missing.append(name)
            return ""
        return str(vars_[name])

    rendered = _VAR.sub(sub, template)
    if missing or "{{" in rendered:
        return None
    return rendered


def _prompt_entries(config: dict, skipped: list) -> list[dict]:
    """Normalize prompts to [{label, template}]; report unusable ones."""
    raw = config.get("prompts") or []
    if isinstance(raw, (str, dict)):
        raw = [raw]
    entries = []
    for i, prompt in enumerate(raw):
        if isinstance(prompt, str):
            label, template = prompt, prompt
        elif isinstance(prompt, dict):
            template = prompt.get("raw") or prompt.get("label") or ""
            label = prompt.get("label") or prompt.get("id") or template
        else:
            skipped.append(f"prompt {i}: unsupported prompt entry {prompt!r}")
            continue
        if not template or template.startswith("file://"):
            skipped.append(
                f"prompt {label!r}: file:// and empty prompts are not "
                "imported; inline the prompt text"
            )
            continue
        names = {str(label), str(template)}
        if isinstance(prompt, dict):
            names |= {str(prompt[k]) for k in ("id", "label") if prompt.get(k)}
        entries.append({"label": str(label), "names": names,
                        "template": str(template)})
    return entries


def _pick_assert(asserts: list, vars_: dict, where: str, skipped: list):
    """First supported assert -> (answer, scorer); report the rest."""
    chosen = None
    for assertion in asserts:
        if not isinstance(assertion, dict):
            skipped.append(f"{where}: unsupported assert {assertion!r}")
            continue
        atype = str(assertion.get("type", ""))
        value = assertion.get("value")
        if atype not in _SUPPORTED:
            skipped.append(f"{where}: unsupported assert type {atype!r} skipped")
            continue
        if _SUPPORTED[atype] in ("contains-all", "contains-any"):
            if not isinstance(value, list) or not value:
                skipped.append(
                    f"{where}: {atype!r} needs a non-empty list value, skipped"
                )
                continue
            fragments = []
            for fragment in value:
                rendered_fragment = _render(str(fragment), vars_)
                if rendered_fragment is None or not rendered_fragment.strip():
                    fragments = None
                    break
                fragments.append(rendered_fragment.strip())
            if fragments is None:
                skipped.append(
                    f"{where}: assert value {value!r} needs a missing var"
                )
                continue
            rendered = " | ".join(fragments)
        elif atype == "regex" and not isinstance(value, str):
            skipped.append(f"{where}: regex needs a string pattern, skipped")
            continue
        elif not isinstance(value, (str, int, float)):
            skipped.append(f"{where}: unsupported assert type {atype!r} skipped")
            continue
        else:
            rendered = _render(str(value), vars_)
            if rendered is None:
                skipped.append(
                    f"{where}: assert value {value!r} needs a missing var"
                )
                continue
        if atype == "regex":
            try:
                _regex_pattern(rendered)
            except ValueError as exc:
                skipped.append(f"{where}: {exc}, skipped")
                continue
        if chosen is not None:
            skipped.append(
                f"{where}: extra assert {atype!r} skipped "
                "(one scorer per task; first supported assert wins)"
            )
            continue
        chosen = (rendered, _SUPPORTED[atype])
    return chosen


def tasks_from_promptfoo(config) -> tuple[list[Task], list[str]]:
    """Map a parsed promptfoo config (dict, or bare test list)."""
    skipped: list[str] = []
    if isinstance(config, list):
        config = {"tests": config}
    if not isinstance(config, dict):
        raise PromptfooImportError("promptfoo config must be a mapping or test list")
    tests = config.get("tests")
    if not isinstance(tests, list) or not tests:
        raise PromptfooImportError("promptfoo config has no tests list")
    default_asserts = []
    default_test = config.get("defaultTest")
    if isinstance(default_test, dict) and isinstance(
        default_test.get("assert"), list
    ):
        default_asserts = default_test["assert"]
    prompts = _prompt_entries(config, skipped)

    tasks: list[Task] = []
    seen_ids: set[str] = set()
    for i, test in enumerate(tests):
        if not isinstance(test, dict):
            skipped.append(f"test {i}: unsupported test entry {test!r}")
            continue
        where = f"test {i}"
        if test.get("description"):
            where = f"test {i} ({test['description']})"
        vars_ = test.get("vars") or {}
        if not isinstance(vars_, dict):
            skipped.append(f"{where}: vars must be a mapping")
            continue
        asserts = default_asserts + list(test.get("assert") or [])
        picked = _pick_assert(asserts, vars_, where, skipped)
        if picked is None:
            skipped.append(f"{where}: no supported assert, test skipped")
            continue
        answer, scorer = picked

        entries = prompts
        wanted = test.get("prompts")
        if wanted:
            wanted = [str(w) for w in wanted]
            entries = [e for e in prompts if e["names"] & set(wanted)]
            if not entries:
                skipped.append(
                    f"{where}: prompts filter {wanted} matches no prompt "
                    "label/id exactly, test skipped"
                )
                continue
        if not entries:
            # Tests-only file: fall back to a lone question-like var.
            for key in ("question", "prompt", "input"):
                if isinstance(vars_.get(key), str):
                    entries = [{"label": key, "template": "{{" + key + "}}"}]
                    break
            else:
                skipped.append(
                    f"{where}: config has no prompts and vars carry no "
                    "question/prompt/input, test skipped"
                )
                continue

        base_id = str(test.get("description") or f"promptfoo-{i}")
        for j, entry in enumerate(entries):
            prompt = _render(entry["template"], vars_)
            if prompt is None or not prompt.strip():
                skipped.append(
                    f"{where}: prompt {entry['label']!r} needs Nunjucks "
                    "logic or a missing var, skipped"
                )
                continue
            task_id = base_id if len(entries) == 1 else f"{base_id}-p{j}"
            suffix = 2
            unique = task_id
            while unique in seen_ids:
                unique = f"{task_id}-{suffix}"
                suffix += 1
            seen_ids.add(unique)
            tasks.append(
                Task(id=unique, prompt=prompt, answer=answer, scorer=scorer)
            )
    if not tasks:
        raise PromptfooImportError(
            "no importable promptfoo tests; skipped: " + "; ".join(skipped)
        )
    return tasks, skipped


def load_promptfoo(path: str | Path) -> tuple[list[Task], list[str]]:
    """Load a promptfoo .yaml/.yml/.json config -> (tasks, skipped)."""
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise PromptfooImportError(
                "YAML promptfoo configs need PyYAML: "
                "pip install 'shardeval[promptfoo]' "
                "(or convert the config to JSON)"
            ) from exc
        try:
            config = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise PromptfooImportError(f"invalid YAML in {path}: {exc}") from exc
    else:
        try:
            config = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PromptfooImportError(f"invalid JSON in {path}: {exc}") from exc
    return tasks_from_promptfoo(config)
