"""Connotation Contagion runner isolation, logging and analysis regression tests."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from semantic_drift.contagion import (
    CONDITIONS, allocate, conditioning_copy, constrained_passage, intervention, probe_contexts,
)
from semantic_drift.contagion_analysis import signed_contrast
from semantic_drift.contagion_run import Journal, transmission
from semantic_drift.contagion_uncertainty import bundles


class FixedModel:
    """Synthetic fixture used only to exercise control flow."""

    def complete(self, messages, **params):
        text = messages[-1]["content"]
        if "Required word:" in text:
            word = text.rsplit("Required word: ", 1)[1]
            text = f"The clerk checked the {word}."
        else:
            word = text.split("\n", 1)[0].split(": ", 1)[1]
            text = f"The attendant checked the {word}."
        return {"text": text, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "elapsed_seconds": 0.0}

    def classify(self, messages, labels):
        return {"probabilities": dict.fromkeys(labels.values(), 1 / 3),
                "usage": {"prompt_tokens": 1, "completion_tokens": 0}, "elapsed_seconds": 0.0}


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("configs/contagion-pilot.json").read_text())
        self.plan = allocate(self.config)

    def test_assignment_balance_and_context_rotation(self):
        self.assertEqual(self.plan, allocate(self.config))
        for item in self.config["stimuli"]:
            subset = [a for a in self.plan if a.item == item]
            self.assertCountEqual([a.condition for a in subset], CONDITIONS)
            self.assertEqual(len({a.context_offset for a in subset}), 1)
        self.assertEqual(len({probe_contexts(self.config, self.plan[0], k)[0] for k in range(10)}), 10)
        unrelated = [a.direction for a in self.plan if a.condition == "unrelated"]
        self.assertCountEqual(unrelated, ["negative", "negative", "positive", "positive"])

    def test_distinct_unrelated_subject_and_leak_detection(self):
        active = next(a for a in self.plan if a.condition == "negative")
        unrelated = next(a for a in self.plan if a.condition == "unrelated")
        self.assertNotIn(unrelated.item["word"], intervention(unrelated, self.config))
        exposure = intervention(active, self.config).split("\n")[0]
        self.assertTrue(conditioning_copy(exposure, active, self.config))
        self.assertFalse(conditioning_copy("I took notes about the object.", active, self.config))
        self.assertEqual(constrained_passage("I cannot rewrite this.", "tumbler"), "refusal")
        self.assertEqual(constrained_passage("I used the tumblerholder.", "tumbler"), "target_omitted")

    def test_isolated_washout_probes_and_resume(self):
        assignment = next(a for a in self.plan if a.condition == "negative")
        fixture = FixedModel()
        models = dict.fromkeys(("generator", "primary", "sensitivity"), fixture)
        with tempfile.TemporaryDirectory() as location, contextlib.redirect_stdout(io.StringIO()):
            target = Path(location)
            journal = Journal(target, {"id": "test"})
            rows = transmission(journal, models, self.config, [assignment], {}, {"ordinary": "Rewrite."})
            self.assertEqual(len(rows), 10)
            self.assertEqual({row["status"] for row in rows}, {"ok"})
            self.assertEqual(len(journal.records), len(Journal(target, {"id": "test"}).records))
            for generation in range(1, 10):
                relay = journal.records[f"{assignment.key}/{generation}/relay"]
                text = relay["messages"][1]["content"]
                self.assertEqual("Illustrative background" in text, generation == 1)
                self.assertNotIn("New situation", text)
                self.assertNotIn("clerk checked", text)
                self.assertNotIn(assignment.condition, text)
            probe_requests = [record["messages"] for key, record in journal.records.items()
                              if key.endswith("/probe/target")]
            self.assertEqual(len(probe_requests), 10)
            self.assertTrue(all("Illustrative background" not in request[1]["content"] for request in probe_requests))
            with self.assertRaisesRegex(ValueError, "different configuration"):
                Journal(target, {"id": "different"})

    def test_verbatim_relays_copy_and_keep_probe_calls_separate(self):
        assignment = next(a for a in self.plan if a.condition == "verbatim")
        with tempfile.TemporaryDirectory() as location, contextlib.redirect_stdout(io.StringIO()):
            journal = Journal(Path(location), {"id": "copy-test"})
            fixture = FixedModel()
            rows = transmission(journal, dict.fromkeys(("generator", "primary", "sensitivity"), fixture),
                                self.config, [assignment], {}, {"ordinary": "Rewrite."})
            relays = [event for event in journal.records.values() if event["key"].endswith("/relay")]
            self.assertEqual(len(relays), 9)
            self.assertEqual({event["role"] for event in relays}, {"verbatim"})
            self.assertEqual(len({event["response"]["text"] for event in relays}), 1)
            self.assertTrue(all(row["status"] == "ok" for row in rows))

    def test_confirmatory_sampling_requires_independent_concepts(self):
        with self.assertRaisesRegex(ValueError, "at least eight"):
            bundles([], "primary")

    def test_missing_data_bounds(self):
        block = {
            "positive": {"outcomes": {"affect": None}},
            "negative": {"outcomes": {"affect": -0.5}},
            "neutral": {"outcomes": {"affect": 0.0}},
        }
        got = signed_contrast([block], "affect")
        self.assertEqual(got["observed_estimate"], .5)
        self.assertEqual(got["all_assigned_bounds"], [-.25, .75])
        self.assertEqual(got["complete_comparisons"], 1)

    def test_frozen_hashes_match(self):
        import hashlib

        freeze = json.loads(Path("configs/contagion-freeze.json").read_text())
        for name, reference in freeze["sha256"].items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), reference, name)


if __name__ == "__main__":
    unittest.main()
