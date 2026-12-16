"""promptfoo importer: common shape in, unsupported bits reported."""

import importlib.util
import unittest
from pathlib import Path

from shardeval.core import score
from shardeval.promptfoo import (
    PromptfooImportError,
    load_promptfoo,
    tasks_from_promptfoo,
)

FIXTURES = Path(__file__).parent / "fixtures"
HAS_YAML = importlib.util.find_spec("yaml") is not None


class TestPromptfooImport(unittest.TestCase):
    def test_regex_validates_rendered_patterns(self):
        tasks, skipped = tasks_from_promptfoo({
            "prompts": ["Give a code"],
            "tests": [
                {"vars": {"prefix": prefix},
                 "assert": [{"type": "regex", "value": r"{{prefix}}-\d{2}"}]}
                for prefix in ("[", "AB")
            ],
        })
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].scorer, "regex")
        self.assertTrue(score(tasks[0], "Code: ab-12"))
        self.assertFalse(score(tasks[0], "AB-X"))
        self.assertTrue(any("invalid regex" in reason for reason in skipped))

    def test_bad_regex_does_not_hide_next_supported_assert(self):
        tasks, skipped = tasks_from_promptfoo({
            "prompts": ["Give a code"],
            "tests": [{"assert": [{"type": "regex", "value": "("},
                                  {"type": "equals", "value": "ok"}]}],
        })
        self.assertEqual(tasks[0].scorer, "exact")
        self.assertIn("invalid regex", skipped[0])

    def test_json_fixture(self):
        tasks, skipped = load_promptfoo(FIXTURES / "promptfoo.json")
        self.assertEqual(skipped, [])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].id, "greeting")
        self.assertIn("Translate hello to French", tasks[0].prompt)
        self.assertEqual((tasks[0].answer, tasks[0].scorer), ("bonjour", "contains"))

    @unittest.skipUnless(HAS_YAML, "PyYAML not installed (optional extra)")
    def test_yaml_fixture_reports_unsupported(self):
        tasks, skipped = load_promptfoo(FIXTURES / "promptfoo.yaml")
        self.assertEqual([t.id for t in tasks], ["capital", "arithmetic"])
        self.assertEqual(tasks[1].scorer, "exact")
        joined = "\n".join(skipped)
        self.assertIn("llm-rubric", joined)  # extra assert reported
        self.assertIn("rubric-only", joined)  # no supported assert, skipped

    def test_cartesian_prompts_and_default_assert(self):
        config = {
            "prompts": ["{{q}}", "Answer briefly: {{q}}"],
            "defaultTest": {"assert": [{"type": "contains", "value": "Paris"}]},
            "tests": [{"vars": {"q": "Capital of France?"}}],
        }
        tasks, skipped = tasks_from_promptfoo(config)
        self.assertEqual(skipped, [])
        self.assertEqual([t.id for t in tasks], ["promptfoo-0-p0", "promptfoo-0-p1"])
        self.assertTrue(all(t.answer == "Paris" for t in tasks))

    def test_contains_all_assert_maps_and_scores(self):
        config = {
            "prompts": ["{{q}}"],
            "tests": [{
                "description": "both",
                "vars": {"q": "Name the city and country."},
                "assert": [{"type": "icontains-all",
                            "value": ["Paris", "France"]}],
            }, {
                "description": "empty",
                "vars": {"q": "Name both."},
                "assert": [{"type": "contains-all", "value": []}],
            }],
        }
        tasks, skipped = tasks_from_promptfoo(config)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].scorer, "contains-all")
        self.assertTrue(score(tasks[0], "paris, FRANCE"))
        self.assertFalse(score(tasks[0], "Paris"))
        self.assertIn("non-empty list", "\n".join(skipped))

    def test_contains_any_assert_maps_and_scores(self):
        config = {
            "prompts": ["{{q}}"],
            "tests": [{
                "description": "either",
                "vars": {"q": "Name the capital."},
                "assert": [{"type": "icontains-any",
                            "value": ["Paris", "City of Light"]}],
            }, {
                "description": "empty",
                "vars": {"q": "Name it."},
                "assert": [{"type": "contains-any", "value": []}],
            }],
        }
        tasks, skipped = tasks_from_promptfoo(config)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].scorer, "contains-any")
        self.assertTrue(score(tasks[0], "the CITY OF LIGHT"))
        self.assertFalse(score(tasks[0], "Lyon"))
        self.assertIn("non-empty list", "\n".join(skipped))

    def test_missing_var_and_nunjucks_skipped_with_report(self):
        config = {
            "prompts": ["{% if x %}{{q}}{% endif %}"],
            "tests": [
                {"vars": {"q": "hi"}, "assert": [{"type": "equals", "value": "hi"}]}
            ],
        }
        with self.assertRaises(PromptfooImportError):
            tasks_from_promptfoo(config)

    def test_tests_only_file_uses_question_var(self):
        tasks, skipped = tasks_from_promptfoo(
            [
                {
                    "vars": {"question": "What is 2 + 2?"},
                    "assert": [{"type": "contains", "value": "4"}],
                }
            ]
        )
        self.assertEqual(skipped, [])
        self.assertEqual(tasks[0].prompt, "What is 2 + 2?")


if __name__ == "__main__":
    unittest.main()
