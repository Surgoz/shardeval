"""Import CSV task files as ShardEval tasks.

Many eval sets live in spreadsheets. Export one as CSV with a header
row and ShardEval reads it directly (``--from csv``, or a ``.csv``
input):

    id,prompt,answer,shards,scorer
    refund-1,"Order 8812 arrived damaged, it cost $40. How much
    should we refund?",40,Order 8812 arrived damaged.|It cost $40.,contains

``id``, ``prompt`` and ``answer`` columns are required; ``shards``
(optional, ``|``-separated reveal steps) and ``scorer`` (optional:
``contains`` default, ``exact``, ``regex``, ``contains-all`` or
``contains-any`` with a
``|``-separated answer) may be omitted. Header names are matched
case-insensitively. Quoting follows the stdlib ``csv`` module, so
commas and newlines inside quoted fields work as exported.

Rows that cannot become tasks -- missing id/prompt/answer, an unknown
scorer, a duplicate id, more fields than the header -- are reported
in the returned ``skipped`` list with their line number, never
silently dropped. Fully blank rows are ignored. Unknown columns are
reported once and ignored. A file with no header, missing required
columns, or no importable rows raises :class:`CsvImportError`.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .core import SCORERS, Task

_REQUIRED = ("id", "prompt", "answer")
_KNOWN = _REQUIRED + ("shards", "scorer")


class CsvImportError(ValueError):
    """The file is not a CSV task file this importer can read."""


def tasks_from_csv(text: str) -> tuple[list[Task], list[str]]:
    """Parse CSV text -> (tasks, skipped-row reports)."""
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise CsvImportError("empty CSV: expected a header row "
                             "with id,prompt,answer columns")
    # Map normalized header name -> actual key DictReader uses.
    columns: dict[str, str] = {}
    skipped: list[str] = []
    for name in reader.fieldnames:
        key = (name or "").strip().lower()
        if key in _KNOWN and key not in columns:
            columns[key] = name
        elif key:
            skipped.append(f"column {name!r} ignored (expected one of "
                           f"{', '.join(_KNOWN)})")
    missing = [c for c in _REQUIRED if c not in columns]
    if missing:
        raise CsvImportError(
            f"CSV header is missing required column(s): "
            f"{', '.join(missing)} (got {reader.fieldnames!r})"
        )

    def cell(row: dict, column: str) -> str:
        value = row.get(columns[column]) if column in columns else None
        return value.strip() if isinstance(value, str) else ""

    tasks: list[Task] = []
    seen_ids: set[str] = set()
    for row in reader:
        line = reader.line_num
        if row.get(None):  # more fields than the header has columns
            skipped.append(f"line {line}: more fields than the header, "
                           "row skipped (quote fields containing commas)")
            continue
        if not any(isinstance(v, str) and v.strip() for v in row.values()):
            continue  # fully blank row
        task_id = cell(row, "id")
        prompt = cell(row, "prompt")
        scorer = cell(row, "scorer") or "contains"
        # Leading and trailing spaces can be part of a pattern.
        answer = row[columns["answer"]] if scorer == "regex" else cell(row, "answer")
        absent = [name for name, value in
                  (("id", task_id), ("prompt", prompt), ("answer", answer))
                  if not value]
        if absent:
            skipped.append(f"line {line}: missing "
                           f"{', '.join(absent)}, row skipped")
            continue
        if task_id in seen_ids:
            skipped.append(f"line {line}: duplicate id {task_id!r}, "
                           "row skipped")
            continue
        if scorer not in SCORERS:
            skipped.append(f"line {line}: unknown scorer {scorer!r} "
                           f"(expected one of {', '.join(SCORERS)}), "
                           "row skipped")
            continue
        shards = tuple(s.strip() for s in cell(row, "shards").split("|")
                       if s.strip())
        try:
            task = Task(id=task_id, prompt=prompt, answer=answer,
                        shards=shards, scorer=scorer)
        except ValueError as exc:
            skipped.append(f"line {line}: {exc}, row skipped")
            continue
        seen_ids.add(task_id)
        tasks.append(task)
    if not tasks:
        raise CsvImportError(
            "no importable CSV rows; skipped: " + "; ".join(skipped))
    return tasks, skipped


def load_csv(path: str | Path) -> tuple[list[Task], list[str]]:
    """Load a CSV task file -> (tasks, skipped)."""
    path = Path(path)
    # utf-8-sig: spreadsheet exports often carry a BOM.
    return tasks_from_csv(path.read_text(encoding="utf-8-sig"))
