import json
import tempfile
import unittest
from pathlib import Path

from shardeval.core import (
    LLMSharder,
    load_tasks,
    RuleSharder,
    Task,
    rule_shard,
    run_eval,
    score,
)
from shardeval.models import demo_model

TASK = Task(
    id="t1",
    prompt="A crate holds 12 boxes. There are 7 crates. How many boxes?",
    answer="84",
)


class TestSharding(unittest.TestCase):
    def test_rule_shard_one_sentence_each(self):
        self.assertEqual(len(rule_shard(TASK.prompt)), 3)

    def test_rule_shard_single_sentence(self):
        self.assertEqual(rule_shard("Just one?"), ["Just one?"])

    def test_presharded_wins(self):
        t = Task("t", "p", "a", shards=("x", "y"))
        self.assertEqual(RuleSharder().shard(t), ["x", "y"])

    def test_llm_sharder_parses_json(self):
        s = LLMSharder(lambda m: '["first fact", "the question?"]')
        self.assertEqual(s.shard(TASK), ["first fact", "the question?"])

    def test_llm_sharder_falls_back_on_garbage(self):
        s = LLMSharder(lambda m: "no json here")
        self.assertEqual(s.shard(TASK), rule_shard(TASK.prompt))


class TestScoring(unittest.TestCase):
    def test_contains(self):
        self.assertTrue(score(TASK, "The answer is 84 boxes."))

    def test_exact_normalizes(self):
        t = Task("t", "p", "84", scorer="exact")
        self.assertTrue(score(t, " 84. "))
        self.assertFalse(score(t, "84 boxes"))

    def test_contains_all_pass_and_partial_fail(self):
        t = Task("t", "p", "Paris | France", scorer="contains-all")
        self.assertTrue(score(t, "paris is in FRANCE."))
        self.assertFalse(score(t, "Paris is a city."))

    def test_contains_all_list_answer_via_jsonl(self):
        row = {"id": "m", "prompt": "Name both.", "scorer": "contains-all",
               "answer": ["alpha", "beta"]}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tasks.jsonl"
            path.write_text(json.dumps(row) + "\n")
            (task,) = load_tasks(path)
        self.assertTrue(score(task, "Beta and ALPHA"))
        report = run_eval([task], lambda m: "alpha only")
        self.assertEqual(report.rate("FULL"), 0.0)

    def test_contains_all_empty_fragments_rejected(self):
        with self.assertRaises(ValueError):
            Task("t", "p", " | ", scorer="contains-all")
        with self.assertRaises(ValueError):
            Task.from_dict({"id": "t", "prompt": "p", "answer": [],
                            "scorer": "contains-all"})

    def test_contains_any_pass_on_one_and_fail_on_none(self):
        t = Task("t", "p", "Paris | City of Light", scorer="contains-any")
        self.assertTrue(score(t, "It is the city of light."))
        self.assertTrue(score(t, "PARIS."))
        self.assertFalse(score(t, "It is Lyon."))

    def test_contains_any_list_answer_and_empty_rejected(self):
        task = Task.from_dict({"id": "m", "prompt": "Name it.",
                               "scorer": "contains-any",
                               "answer": ["alpha", "beta"]})
        self.assertTrue(score(task, "beta only"))
        with self.assertRaises(ValueError):
            Task("t", "p", " | ", scorer="contains-any")
        with self.assertRaises(ValueError):
            Task.from_dict({"id": "t", "prompt": "p", "answer": [],
                            "scorer": "contains-any"})

    def test_regex_search_preserves_reply_format(self):
        task = Task("t", "p", r"(red|blue)  \d+\.", scorer="regex")
        self.assertTrue(score(task, "Result: BLUE  42."))
        self.assertFalse(score(task, "Result: blue 42."))
        self.assertFalse(score(task, "Result: red  42"))

    def test_regex_jsonl_validates_before_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            row = dict(id="code", prompt="Code?", answer=r"OK-\d+", scorer="regex")
            path.write_text(json.dumps(row))
            self.assertTrue(score(load_tasks(path)[0], "Found ok-123"))
            for bad in ("[", "", ["a", "b"], None):
                path.write_text(json.dumps(dict(row, answer=bad)))
                with self.assertRaisesRegex(ValueError, "code.*regex"):
                    load_tasks(path)

    def test_unknown_scorer_rejected(self):
        with self.assertRaises(ValueError):
            Task("t", "p", "a", scorer="unknown")


class TestRun(unittest.TestCase):
    def test_regex_detects_early_answer(self):
        task = Task("t", "p", r"OK-\d+", shards=("first", "last"), scorer="regex")
        report = run_eval([task], lambda messages: "Code: ok-42")
        self.assertEqual(report.premature_rate, 1.0)

    def test_paired_conditions_and_drop(self):
        report = run_eval([TASK], demo_model())
        self.assertEqual(report.rate("FULL"), 1.0)
        self.assertEqual(report.rate("SHARDED"), 0.0)
        self.assertEqual(report.drop, 1.0)
        self.assertEqual(report.premature_rate, 1.0)
        d = report.to_dict()
        self.assertEqual(d["n_tasks"], 1)
        self.assertIn("Relative drop", report.to_markdown())

    def test_perfect_model_no_drop(self):
        report = run_eval([TASK], lambda m: "84")
        self.assertEqual(report.drop, 0.0)
        self.assertEqual(report.unreliability, 0.0)


if __name__ == "__main__":
    unittest.main()
