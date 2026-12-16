# ShardEval

[![CI](https://github.com/aniketatgithub/shardeval/actions/workflows/ci.yml/badge.svg)](https://github.com/aniketatgithub/shardeval/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Your agent passes single-turn evals and fails real conversations.**
ShardEval shards your existing eval tasks into multi-turn conversations
and measures the drop.

Based on *LLMs Get Lost In Multi-Turn Conversation*
([arXiv:2505.06120](https://arxiv.org/abs/2505.06120), ICLR 2026
Outstanding Paper), which found an average **39% performance drop** when
fully-specified tasks were revealed shard-by-shard instead of all at
once. The authors' code is a fixed-task research artifact; ShardEval is
the bring-your-own-evals version: same paired design, your tasks, your
model, a CI gate on the gap.

## The paired design

Every task runs three ways with the same scorer:

| Condition | What the model sees |
|---|---|
| **FULL** | The whole task in one turn (your current eval) |
| **CONCAT** | All shards concatenated into one turn (wording control) |
| **SHARDED** | Shards revealed one per turn, like a real user |

Report: pass rate per condition, relative FULL→SHARDED drop, aptitude
(best observed), unreliability (aptitude − SHARDED), and
premature-commit rate (answering before all shards arrived — the
paper's signature failure mode).

## 60-second demo (no API key)

```bash
git clone https://github.com/aniketatgithub/shardeval && cd shardeval
python -m shardeval --demo   # PyPI release pending
```

Demo mode uses a simulated model scripted to exhibit the failure mode,
so you can see the report shape offline. Its numbers are illustrative,
not measured from a real model — the output says so.

## Run your own evals

Tasks are JSONL — `id`, `prompt`, `answer`, optional pre-made `shards`
and `scorer` (`contains` default, `exact`, `contains-all` for
multi-fact answers, or `contains-any` when any of several phrasings
passes — for both, `answer` is a list or a `|`-separated string and
fragments match case-insensitively). For `regex`, supply one non-empty
Python regular expression as `answer`. It searches the original reply
case-insensitively, preserving whitespace and punctuation. For example,
`"answer": "order-[0-9]+", "scorer": "regex"` matches `See ORDER-42.`
Use trusted patterns only. Python's regex engine has no match timeout.

Here is a JSONL task using the default scorer.

```json
{"id": "refund-1", "prompt": "Order 8812 arrived damaged. It cost $40. Refund policy is full refund within 30 days. It arrived 5 days ago. How much should we refund?", "answer": "40"}
```

```bash
export OPENAI_API_KEY=...            # any OpenAI-compatible endpoint
shardeval tasks.jsonl --model gpt-4o-mini --llm-shard
shardeval tasks.jsonl --model my-model --base-url http://localhost:11434/v1
```

`--llm-shard` shards with the model itself (validated, falls back to
sentence rules); without it, sharding is deterministic sentence splits,
or your own `shards` if provided.

Spreadsheet instead? Export CSV with `id,prompt,answer` columns
(optional `shards`, `|`-separated, and `scorer`) and point ShardEval
at it — `.csv` inputs, or `--from csv`, are read as CSV. Rows that
can't become tasks (missing answer, duplicate id, unknown scorer)
are reported on stderr with their line number, never silently
dropped:

```bash
shardeval tasks.csv --model "$MODEL"
```

## Already have promptfoo tests?

Point ShardEval at the config and it shards that suite as-is:

```bash
pip install 'shardeval[promptfoo]'   # PyYAML, only for YAML configs
shardeval promptfooconfig.yaml --model "$MODEL"
shardeval tests.json --from promptfoo --demo   # JSON needs no extra
```

`.yaml`/`.yml`/`.json` inputs are read as promptfoo configs (`prompts`
templates with `{{vars}}`, `tests` with `vars` + `assert`, plus
`defaultTest.assert`). `equals` maps to the exact scorer, `contains` /
`icontains` to the contains scorer, list-valued `contains-all` /
`icontains-all` to the contains-all scorer, and list-valued
`contains-any` / `icontains-any` to the contains-any scorer.
`regex` uses the case-insensitive Python search described above.
Unsupported asserts (`llm-rubric`, `not-*`, extra asserts past the first supported one) and
unimportable tests are reported on stderr, never silently dropped —
check that output before trusting the pass rates, since a dropped
assert makes a task easier than promptfoo had it.

## CI gate

Fail the build when multi-turn degradation regresses:

```bash
shardeval tasks.jsonl --model "$MODEL" --max-drop 0.15   # exit 2 if exceeded
shardeval tasks.jsonl --model "$MODEL" --junit report.xml  # JUnit XML for CI
```

The JUnit report has one testcase per task: a task fails when it
passes FULL but fails SHARDED (the per-task multi-turn drop, with both
replies in the failure body), and is skipped when the FULL baseline
already fails, since that drop is not attributable to sharding. The
testsuite name carries the FULL → SHARDED drop summary.

## Library use

```python
from shardeval import load_tasks, run_eval

report = run_eval(load_tasks("tasks.jsonl"), my_model_fn)  # fn(messages)->str
print(report.to_markdown())
```

## Benchmark harness (paper task set)

The Lost-in-Conversation task set is wired up but **not yet measured**:
`python -m shardeval.benchmark fetch` downloads it from
microsoft/lost_in_conversation (MIT) at a pinned commit, SHA-256
verified, into a gitignored cache; `subset` builds the deterministic
40-task stratified subset (math 10, code 10, actions 8, data2text 6,
summary 6) with mechanically constructed FULL/CONCAT/SHARDED
conditions. FULL exists for 30/40 subset tasks — where the upstream
record has no fully-specified instruction, the report says so instead
of renaming CONCAT. Protocol and reporting template:
[benchmarks/README.md](benchmarks/README.md). The scorer/runner
(`python -m shardeval.benchmark_run --model <id> --date <YYYY-MM-DD>`)
executes a real model over all three conditions with the same
per-family scorer (math final answer, code tests — LiveCodeBench rows
stdin/stdout on public cases, stated in every row — actions reference
calls, data2text/summary labelled lexical proxies), writes raw JSONL
under `benchmarks/results/<date>-<model>/`, and refuses demo/simulated
models. No benchmark numbers are claimed until a real model run fills
the template.

## Honesty notes

- The paper's −39% is *their* number on *their* tasks/models. ShardEval
  measures your drop on your tasks; expect a different number.
- Sharding quality matters: sentence-split shards are a floor, LLM
  shards are closer to the paper's setup. Inspect shards before
  trusting a result (`--json` includes every reply).
- `contains` scoring is crude. For open-ended tasks, plug a judge in as
  the scorer via the library API.

## License

MIT. Method credit: Laban et al., arXiv:2505.06120. Not affiliated with
the authors.

## Related

- [camelguard](https://github.com/aniketatgithub/camelguard) — plan-then-execute runtime so untrusted tool output cannot steer agent control flow
- [compactionguard](https://github.com/aniketatgithub/compactionguard) — stop context compaction from dropping your agent's constraints
- [oncall-skills](https://github.com/aniketatgithub/oncall-skills) — change-safety checks for production changes, as agent skills + CI gate
- [conformal-gate](https://github.com/aniketatgithub/conformal-gate) — split-conformal emit/abstain gate for LLM judges, with a stated marginal error bound
