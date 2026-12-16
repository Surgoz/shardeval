"""CSV importer: spreadsheet shape in, unusable rows reported."""

import unittest
from pathlib import Path

from shardeval.csv_import import CsvImportError, load_csv, tasks_from_csv

FIXTURES = Path(__file__).parent / "fixtures"


class TestCsvImport(unittest.TestCase):
    def test_fixture_quoted_commas_shards_and_missing_answer(self):
        tasks, skipped = load_csv(FIXTURES / "tasks.csv")
        self.assertEqual([t.id for t in tasks], ["refund-1", "capital"])
        refund = tasks[0]
        self.assertIn("damaged, it cost $40", refund.prompt)
        self.assertEqual(refund.answer, "40")
        self.assertEqual(len(refund.shards), 3)
        self.assertIn("damaged, it cost $40", refund.shards[0])
        self.assertEqual(tasks[1].shards, ())
        self.assertEqual(tasks[1].scorer, "contains")
        self.assertEqual(len(skipped), 1)
        self.assertIn("line 4", skipped[0])
        self.assertIn("missing answer", skipped[0])

    def test_regex_preserves_pattern_and_reports_bad_rows(self):
        tasks, skipped = tasks_from_csv(
            'id,prompt,answer,scorer\nbad,Q,[,regex\nok,Q," (a|b) ",regex\n'
        )
        self.assertEqual([(t.scorer, t.answer) for t in tasks], [("regex", " (a|b) ")])
        self.assertEqual(len(skipped), 1)
        self.assertIn("line 2", skipped[0])
        self.assertIn("invalid regex", skipped[0])

    def test_minimal_columns_and_case_insensitive_header(self):
        tasks, skipped = tasks_from_csv(
            "ID,Prompt,ANSWER\nq1,Two plus two?,4\n")
        self.assertEqual(skipped, [])
        self.assertEqual((tasks[0].id, tasks[0].answer), ("q1", "4"))

    def test_contains_all_scorer_and_unknown_scorer_reported(self):
        tasks, skipped = tasks_from_csv(
            "id,prompt,answer,scorer\n"
            "a,Name two colours,red | blue,contains-all\n"
            "b,Name a colour,red,fuzzy\n")
        self.assertEqual(tasks[0].scorer, "contains-all")
        self.assertEqual(len(skipped), 1)
        self.assertIn("unknown scorer 'fuzzy'", skipped[0])

    def test_duplicate_id_and_extra_fields_reported(self):
        tasks, skipped = tasks_from_csv(
            "id,prompt,answer\n"
            "a,First?,1\n"
            "a,Again?,2\n"
            "b,Unquoted, comma breaks this,3\n")
        self.assertEqual([t.id for t in tasks], ["a"])
        self.assertEqual(len(skipped), 2)
        self.assertIn("duplicate id 'a'", skipped[0])
        self.assertIn("more fields than the header", skipped[1])

    def test_unknown_column_reported_blank_rows_ignored(self):
        tasks, skipped = tasks_from_csv(
            "id,prompt,answer,notes\n"
            "a,First?,1,keep an eye on this\n"
            "\n")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(len(skipped), 1)
        self.assertIn("column 'notes' ignored", skipped[0])

    def test_missing_required_column_raises(self):
        with self.assertRaises(CsvImportError):
            tasks_from_csv("id,prompt\na,First?\n")

    def test_no_importable_rows_raises_with_reasons(self):
        with self.assertRaises(CsvImportError) as ctx:
            tasks_from_csv("id,prompt,answer\na,First?,\n")
        self.assertIn("missing answer", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
