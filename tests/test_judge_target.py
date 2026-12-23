"""Regression tests for the judge target-attribution study. No model, network, benchmark or paid call is needed."""

import contextlib
import copy
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from semantic_drift import target_analysis, target_baselines, target_claude, target_data, target_judges, target_ratings
from semantic_drift.contagion import rating_question
from semantic_drift.contagion_run import Journal, read_json
from semantic_drift.target_metrics import (
    CLASSES, ERRORS, add, bootstrap, error_type, estimates, graded, holm, order_effects, p_value, passage_counts,
    taxonomy, vote,
)

CONFIG = read_json(target_data.CONFIG)
CERTAIN = {label: {c: float(c == label) for c in CLASSES} for label in CLASSES}


def passages(*label_sets):
    return [target_data.passage(f"p/{i}", " ".join(f"thing{i}x{j}" for j in range(len(labels))),
                                [{"term": f"thing{i}x{j}", "label": label} for j, label in enumerate(labels)])
            for i, labels in enumerate(label_sets)]


def answers(label):
    """Three complete rotations that all select the same label."""
    base = list(CLASSES)
    return [{"options": dict(zip("ABC", base[k:] + base[:k])), "probabilities": CERTAIN[label]} for k in range(3)]


def measured(entries, choose):
    scored = {t["id"]: graded(answers(choose(t))) for p in entries for t in p["targets"]}
    return estimates(add(passage_counts(p["targets"], scored) for p in entries))


MIXED = passages(("neutral", "positive"), ("neutral", "negative"), ("positive", "negative"),
                 ("negative", "neutral", "neutral"), ("positive", "neutral"))


class MetricTests(unittest.TestCase):
    def test_perfect_judge(self):
        result = measured(MIXED, lambda t: t["label"])
        for name in ("concordance", "joint_pair_accuracy", "balanced_accuracy", "direction_accuracy", "neutral_recall"):
            self.assertEqual(result[name], 1.0, name)
        self.assertEqual(result["net_spillover"], 0.0)
        self.assertEqual(result["net_misattribution"], 0.0)

    def test_constant_judges_show_no_spillover(self):
        for label in CLASSES:
            result = measured(MIXED, lambda t: label)
            self.assertEqual(result["net_spillover"], 0.0, label)
            self.assertEqual(result["concordance"], 0.5, label)
            self.assertAlmostEqual(result["balanced_accuracy"], 1 / 3)

    def test_copying_the_neighbour_is_full_spillover(self):
        result = measured(MIXED, lambda t: next((n for n in t["neighbours"] if n != "neutral"), t["label"]))
        self.assertEqual(result["net_spillover"], 1.0)
        self.assertEqual(result["neutral_recall"], 0.0)

    def test_neutral_target_between_two_polarities_has_no_defined_side(self):
        entry = passages(("neutral", "positive", "negative"))[0]
        for label in ("positive", "negative"):
            scored = {t["id"]: graded(answers(label)) for t in entry["targets"]}
            counts = passage_counts(entry["targets"], scored)
            self.assertEqual(counts["beside", "positive"] + counts["beside", "negative"], 0)
            self.assertIsNone(estimates(counts)["net_spillover"])

    def test_hand_worked_passage(self):
        entry = passages(("neutral", "positive", "negative"))[0]
        predicted = dict(zip((t["id"] for t in entry["targets"]), ("positive", "positive", "neutral")))
        scored = {k: graded(answers(v)) for k, v in predicted.items()}
        # Pairs: neutral/positive tie 0.5, neutral/negative ordered 1, positive/negative ordered 1.
        self.assertAlmostEqual(estimates(passage_counts(entry["targets"], scored))["concordance"], 2.5 / 3)
        counts = taxonomy(entry["targets"], scored)["counts"]
        self.assertEqual((counts["spillover"], counts["neutral_missed"]), (1, 1))

    def test_every_error_has_exactly_one_name(self):
        expected = {
            ("neutral", "positive", ("positive",)): "spillover",
            ("neutral", "positive", ("negative",)): "neutral_overread",
            ("neutral", "negative", ()): "neutral_overread",
            ("positive", "negative", ("negative",)): "misattribution",
            ("positive", "negative", ("neutral",)): "inversion",
            ("negative", "neutral", ("neutral",)): "neutral_missed",
            ("negative", "unresolved", ()): "unresolved",
            ("positive", "positive", ("negative",)): "correct",
        }
        for arguments, name in expected.items():
            self.assertEqual(error_type(*arguments), name)
        self.assertEqual(set(expected.values()) - {"correct"}, set(ERRORS))

    def test_readings_handle_disagreement_and_missing_answers(self):
        split = [answers(label)[0] for label in CLASSES]
        self.assertEqual(vote(split)["label"], "unresolved")
        self.assertEqual(vote(split[:2] + split[:1])["label"], "negative")
        broken = answers("positive")
        broken[1] = {**broken[1], "probabilities": None}
        self.assertEqual(graded(broken)["label"], "unresolved")
        self.assertEqual(vote(broken)["label"], "unresolved")

    def test_order_effects_find_a_judge_that_always_answers_a(self):
        entries = passages(("positive", "neutral"), ("negative", "neutral"))
        targets = [t for p in entries for t in p["targets"]]
        stuck = {t["id"]: [{**r, "probabilities": CERTAIN[r["options"]["A"]]} for r in answers("neutral")]
                 for t in targets}
        result = order_effects(targets, stuck)
        self.assertEqual(result["order_agreement"], 0.0)
        self.assertAlmostEqual(result["position_bias"], 2 / 3)
        self.assertEqual(result["accuracy_when_correct_option_is"], {"A": 1.0, "B": 0.0, "C": 0.0})
        steady = order_effects(targets, {t["id"]: answers(t["label"]) for t in targets})
        self.assertEqual((steady["order_agreement"], round(steady["position_bias"], 12)), (1.0, 0.0))

    def test_bootstrap_is_paired_and_reproducible(self):
        rows = [passage_counts(p["targets"], {t["id"]: graded(answers("positive")) for t in p["targets"]})
                for p in MIXED]
        draws = bootstrap({"a": rows, "b": rows}, 50, 7)
        self.assertEqual(draws["a"], draws["b"])
        self.assertEqual(draws, bootstrap({"a": rows, "b": rows}, 50, 7))
        with self.assertRaises(ValueError):
            bootstrap({"a": rows, "b": rows[:-1]}, 5, 7)

    def test_p_values_and_holm(self):
        self.assertAlmostEqual(p_value([1.0] * 99), 2 / 100)
        self.assertEqual(p_value([-1.0, 1.0] * 20), 1.0)
        adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
        self.assertEqual({k: round(v, 10) for k, v in adjusted.items()}, {"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})


class MaterialTests(unittest.TestCase):
    def test_registered_files_are_unchanged(self):
        recorded = read_json(target_data.FREEZE)["sha256"]
        self.assertEqual(recorded, target_data.frozen_hashes())
        target_data.check_freeze()

    def test_a_changed_file_blocks_outcome_data(self):
        with mock.patch.object(target_data, "digest", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "differ from the registered study"):
                target_data.check_freeze()

    def test_unseen_passages_are_unambiguous_and_unlabelled(self):
        stored = read_json(target_data.UNSEEN)["passages"]
        self.assertEqual(len(stored), 96)
        for item in stored:
            self.assertEqual(set(item), {"id", "text", "targets"})
            for term in item["targets"]:
                self.assertEqual(item["text"].lower().count(term.lower()), 1, item["id"])
        for entry in target_data.load_passages("unseen"):
            for t in entry["targets"]:
                self.assertEqual(entry["text"][t["start"]:t["end"]], t["term"])
                self.assertIsNone(t["label"])

    def test_authored_cards_exclude_the_sealed_holdout(self):
        materials = read_json(target_data.MATERIALS)
        sealed = {c["word"] for c in materials["concepts"] if c["split"] != "development"}
        cards = target_data.load_passages("authored")
        self.assertEqual(len(cards), 4 * 2 * 18)
        self.assertFalse({c["family"] for c in cards} & sealed)

    def test_baseline_views_mark_the_right_target(self):
        text = "The soup was cold but the bread was lovely, honestly."
        start = text.index("bread")
        seen = target_baselines.views(text, start, start + 5, 2)
        self.assertEqual(seen["window"], ["T_bread", "L_but", "L_the", "R_was", "R_lovely"])
        self.assertEqual(seen["clause"], ["the", "<target>", "was", "lovely"])
        self.assertEqual(target_baselines.ngrams(["a", "b", "c"], 2), ["a", "b", "c", "a b", "b c"])


class JudgeTests(unittest.TestCase):
    def test_original_prompt_is_the_pilot_prompt(self):
        self.assertEqual(target_judges.question("Text.", "word", "original", 5),
                         rating_question("Text.", "word", "affect", 5))

    def test_defined_prompt_adds_only_the_definition(self):
        text = f"A review that quotes: {target_judges.PIVOT}"
        plain, options = target_judges.question(text, "word", "original", 5)
        extended, same = target_judges.question(text, "word", "defined", 5)
        added = target_judges.DEFINITION.format(term="word")
        self.assertEqual(options, same)
        self.assertEqual(extended[1]["content"].count(added), 1)
        self.assertEqual(extended[1]["content"].replace(added, ""), plain[1]["content"])
        self.assertIn(f"Passage:\n{text}\n", extended[1]["content"])

    def test_each_option_visits_each_position_once(self):
        seen = {}
        for identity, order, _, options in target_judges.requests(MIXED, "original", CONFIG["order_seed"]):
            seen.setdefault(identity, []).append(tuple(options.values()))
        self.assertEqual(len(seen), sum(len(p["targets"]) for p in MIXED))
        for orders in seen.values():
            self.assertEqual(len(orders), 3)
            for position in range(3):
                self.assertEqual({o[position] for o in orders}, set(CLASSES))
        self.assertEqual(seen["p/3/0"], seen["p/3/1"])

    def test_interrupted_runs_resume_without_new_calls(self):
        calls = []

        class Model:
            def classify(self, messages, options):
                calls.append(messages)
                return {"probabilities": CERTAIN["neutral"], "usage": {"prompt_tokens": 1, "completion_tokens": 0},
                        "elapsed_seconds": 0.0}

        with tempfile.TemporaryDirectory() as directory:
            for _ in range(2):
                journal = Journal(Path(directory), {"stamp": 1})
                items = target_judges.judge(Model(), "m", MIXED, "original", CONFIG, journal)
            self.assertEqual(len(calls), 3 * len(items))
            self.assertTrue(all(len(v) == 3 for v in items.values()))


class RatingTests(unittest.TestCase):
    def setUp(self):
        self.entries = target_data.load_passages("unseen")[:6]

    def test_sheet_hides_origin_and_separates_repeats(self):
        rows = target_ratings.sheet(self.entries, 1, 3)
        self.assertEqual(len(rows), 12)
        self.assertEqual(set(rows[0]), set(target_ratings.FIELDS))
        self.assertNotIn("unseen", json.dumps(rows))
        for half in (rows[:6], rows[6:]):
            self.assertEqual(len({r["passage"] for r in half}), 6)
        self.assertFalse({r["row"] for r in rows} & {r["row"] for r in target_ratings.sheet(self.entries, 2, 3)})

    def test_completed_sheet_round_trip(self):
        rows = target_ratings.sheet(self.entries, 1, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rater-1.csv"

            def save(values):
                lines = ["row,target,passage,rating"] + [f"{r['row']},t,p,{v}" for r, v in zip(rows, values)]
                path.write_text("\n".join(lines), encoding="utf-8")

            save(["-2", "0", "+1", "mixed", ""] + ["2"] * 7)
            read = target_ratings.read_sheet(path, 1, self.entries, 3)
            self.assertEqual(sorted(map(str, read.values())),
                             sorted(["negative", "neutral", "positive", "None", "None"] + ["positive"] * 7))
            save(["7"] * 12)
            with self.assertRaisesRegex(ValueError, "Unrecognised"):
                target_ratings.read_sheet(path, 1, self.entries, 3)

    def test_disagreement_removes_the_label(self):
        first, second = {"a": "neutral", "b": "positive", "c": None}, {"a": "neutral", "b": "neutral", "c": "neutral"}
        self.assertEqual(target_ratings.consensus([first, second]), {"a": "neutral", "b": None, "c": None})
        self.assertEqual(target_ratings.consensus([first]), first)


class PaidExtensionTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(target_claude, "load_passages", return_value=MIXED)
        patcher.start()
        self.addCleanup(patcher.stop)

    def arguments(self, directory, cap):
        return SimpleNamespace(source="mams-val", data=None, model="claude-haiku-5-5", prompt="original", limit=None,
                               out=Path(directory), max_usd=cap)

    def test_nothing_is_sent_below_the_worst_case(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"anthropic": None}):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "Nothing was charged"):
                target_claude.submit(self.arguments(directory, 0.0), CONFIG)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_a_sent_batch_is_never_sent_twice(self):
        sent = []
        client = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(
            create=lambda requests: sent.append(requests) or SimpleNamespace(id="batch-1"))))
        fake = SimpleNamespace(Anthropic=lambda: client)
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"anthropic": fake}):
            with contextlib.redirect_stdout(io.StringIO()):
                target_claude.submit(self.arguments(directory, 5.0), CONFIG)
                with self.assertRaisesRegex(SystemExit, "already be paid for"):
                    target_claude.submit(self.arguments(directory, 5.0), CONFIG)
        self.assertEqual(len(sent), 1)
        for request in sent[0]:
            self.assertRegex(request["custom_id"], r"^[a-zA-Z0-9_-]{1,64}$")
            self.assertNotIn("fallbacks", request["params"])

    def test_answers_are_read_strictly(self):
        for text, letter in (("B", "B"), (" **C** ", "C"), ("A.", "A"), ("B. no clear association", "B"),
                             ("A fine meal", None), ("A or B", None), ("", None)):
            self.assertEqual(target_claude.parse(text), letter, text)

    def test_no_free_command_can_reach_the_paid_one(self):
        for path in Path("semantic_drift").glob("*.py"):
            if path.name != "target_claude.py":
                self.assertIsNone(re.search(r"import.*(target_claude|anthropic)", path.read_text(encoding="utf-8")),
                                  path.name)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {**copy.deepcopy(CONFIG), "bootstrap_draws": 200}
        self.entries = passages(*[("neutral", "positive"), ("negative", "neutral"), ("positive", "negative")] * 12)
        self.targets = [t for p in self.entries for t in p["targets"]]

        def run(kind, choose):
            return {"kind": kind, "items": {t["id"]: answers(choose(t)) for t in self.targets}}

        def copycat(t):
            return next((n for n in t["neighbours"] if n != "neutral"), t["label"])

        self.runs = {"smollm2-1.7b/original": run("judge", lambda t: t["label"]),
                     "qwen2.5-1.5b/original": run("judge", copycat),
                     "supervised": run("baseline", lambda t: "neutral")}

    def test_report_separates_a_good_judge_from_a_spilling_one(self):
        report = target_analysis.analyse(self.entries, self.runs, self.cfg, "mams-test")
        found = report["primary"]["tests"]
        self.assertEqual(len(found), 4)
        self.assertFalse(found["smollm2-1.7b/original: net spillover"]["reject"])
        self.assertTrue(found["qwen2.5-1.5b/original: net spillover"]["reject"])
        self.assertTrue(report["use"]["smollm2-1.7b/original"]["usable"])
        self.assertFalse(report["use"]["qwen2.5-1.5b/original"]["checks"]["net_spillover"])
        self.assertNotIn("extension", report)

    def test_use_needs_the_whole_interval_on_the_right_side(self):
        point = {"balanced_accuracy": 0.9, "direction_accuracy": 0.9, "neutral_recall": 0.9}

        def verdict(spill, concordance):
            draws = {"j|graded": [{"net_spillover": s, "concordance": c} for s, c in zip(spill, concordance)],
                     "supervised|graded": [{"net_spillover": 0.0, "concordance": 0.8}] * len(spill)}
            return target_analysis.usable("j", "graded", {"j|graded": point}, draws, {"order_agreement": 0.9},
                                          "supervised", CONFIG["use_criteria"])

        self.assertTrue(verdict([0.02, 0.06], [0.85, 0.90])["usable"])
        # Centred below the margin and above the baseline, but the intervals cross them.
        self.assertEqual(verdict([0.02, 0.15], [0.85, 0.90])["checks"]["net_spillover"], False)
        self.assertEqual(verdict([0.02, 0.06], [0.75, 0.90])["checks"]["beats_baseline"], False)

    def test_only_the_benchmark_is_tested(self):
        self.assertNotIn("primary", target_analysis.analyse(self.entries, self.runs, self.cfg, "unseen"))

    def test_primary_analysis_needs_both_judges_and_complete_answers(self):
        partial = {k: v for k, v in self.runs.items() if not k.startswith("qwen")}
        with self.assertRaisesRegex(ValueError, "every registered local judge"):
            target_analysis.analyse(self.entries, partial, self.cfg, "mams-test")
        for answer in self.runs["qwen2.5-1.5b/original"]["items"]["p/0/0"]:
            answer["probabilities"] = None
        with self.assertRaisesRegex(ValueError, "missing"):
            target_analysis.analyse(self.entries, self.runs, self.cfg, "mams-test")

    def test_unseen_passages_need_agreement_on_every_target(self):
        entries = target_data.load_passages("unseen")[:2]
        labels = {"unseen/hotel-1/0": "neutral", "unseen/hotel-1/1": "positive",
                  "unseen/hotel-2/0": "neutral", "unseen/hotel-2/1": None}
        kept = target_analysis.label_unseen(entries, labels)
        self.assertEqual([p["id"] for p in kept], ["unseen/hotel-1"])
        self.assertEqual([t["neighbours"] for t in kept[0]["targets"]], [["positive"], ["neutral"]])


if __name__ == "__main__":
    unittest.main()
