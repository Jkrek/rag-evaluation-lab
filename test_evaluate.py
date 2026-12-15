import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from evaluate import Index, ingest, grade, run, regressions, UNKNOWN


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.index = Index(ingest("manual.md"))
        self.cases = json.loads(Path("cases.json").read_text())

    def test_synonyms(self):
        self.assertEqual(self.index.search("Photo retention duration?", False), [])
        self.assertEqual(self.index.search("Photo retention duration?")[0], "archive")

    def test_reference_scores(self):
        hybrid = run(self.index, self.cases)
        self.assertEqual(hybrid["recall_at_2"], 1)
        self.assertGreater(hybrid["recall_at_2"], run(self.index, self.cases, False)["recall_at_2"])
        self.assertGreaterEqual(hybrid["exact"], 15 / 16)
        self.assertEqual(hybrid["unsupported"], 0)
        self.assertEqual(hybrid["rows"][-1]["answer"], UNKNOWN)

    def test_wrong_number(self):
        correct, flags = grade("Keep for 300 days.", ["Keep for 30 days."], ["Keep for 30 days."])
        self.assertFalse(correct)
        self.assertEqual(flags, ["Keep for 300 days."])

    def test_grounded_but_incomplete(self):
        self.assertEqual(grade("A", ["A", "B"], ["A", "B"]), (False, []))

    @patch("evaluate.local_chat")
    def test_model_and_usage(self, chat):
        chat.return_value = ("fabricated", {"prompt_tokens": 100, "completion_tokens": 20})
        report = run(self.index, self.cases[:1], model="stub", rates=[1, 2])
        self.assertAlmostEqual(report["usd"], .00014)
        self.assertEqual(report["unsupported"], 1)
        chat.return_value = (UNKNOWN, {})
        self.assertIsNone(run(self.index, self.cases[:1], model="stub")["usd"])

    def test_regression(self):
        base = run(self.index, self.cases)
        candidate = copy.deepcopy(base)
        candidate["rows"][0]["correct"] = False
        self.assertEqual(regressions(base, candidate), [self.cases[0][0]])
