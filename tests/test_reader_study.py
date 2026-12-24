"""Checks for the draft reader study. Allocation needs only the standard library; the analysis needs numpy and scipy."""

from collections import Counter
from importlib.util import find_spec
from itertools import product
from pathlib import Path
import re
import unittest

from semantic_drift.reader_study import SPREAD, allocate_raters, allocate_readers, estimate, load_config, simulate

CONFIG = load_config()
WORDS = [w["word"] for w in CONFIG["words"]]
ROOT = Path(__file__).resolve().parents[1]
NUMERIC = all(find_spec(name) for name in ("numpy", "scipy"))


class DesignTests(unittest.TestCase):
    def test_words_are_new_to_this_repository(self):
        self.assertEqual(len(WORDS), 16)
        self.assertEqual(len(set(WORDS)), 16)
        used = " ".join(p.read_text(encoding="utf-8").lower() for folder in ("norming", "configs", "semantic_drift")
                        for p in (ROOT / folder).iterdir()
                        if p.suffix in (".csv", ".json", ".py") and p.name != "reader-study.json")
        for item in CONFIG["words"]:
            self.assertRegex(item["word"], r"^[a-z]{4,16}$")
            self.assertIsNone(re.search(rf"\b{item['word']}\b", used), item["word"])
            self.assertNotIn(item["word"], item["definition"])

    def test_reader_allocation_is_balanced(self):
        rows = allocate_readers(CONFIG["stage_2"]["readers"], WORDS, 1)
        cells = Counter((r["person"], r["tone"], r["version"]) for r in rows)
        self.assertEqual(set(cells.values()), {4})
        self.assertEqual(set(Counter((r["person"], r["word"]) for r in rows).values()), {1})
        versions = Counter((r["word"], r["tone"], r["source"], r["version"]) for r in rows)
        self.assertEqual(set(versions), set(product(WORDS, ("cold", "warm"), (1, 2), ("human", "ai"))))
        self.assertEqual(set(versions.values()), {CONFIG["stage_2"]["readers"] // 8})

    def test_raters_never_see_two_versions_of_one_packet(self):
        rows = allocate_raters(CONFIG["stage_1"]["raters"], WORDS, 1)
        self.assertEqual(set(Counter((r["person"], r["word"], r["tone"]) for r in rows).values()), {1})
        versions = Counter((r["word"], r["tone"], r["source"], r["version"]) for r in rows)
        self.assertEqual(len(versions), 16 * 2 * 2 * 3)
        self.assertEqual(set(versions.values()), {CONFIG["stage_1"]["raters"] // 6})

    def test_allocation_is_repeatable_and_rejects_uneven_sizes(self):
        self.assertEqual(allocate_readers(8, WORDS, 5), allocate_readers(8, WORDS, 5))
        self.assertNotEqual(allocate_readers(8, WORDS, 5), allocate_readers(8, WORDS, 6))
        for call in (lambda: allocate_readers(10, WORDS, 1), lambda: allocate_raters(16, WORDS, 1)):
            self.assertRaises(ValueError, call)


@unittest.skipUnless(NUMERIC, "numpy and scipy are not installed")
class AnalysisTests(unittest.TestCase):
    def ratings(self, gap, share, noise=0.01, returning=1.0, readers=80):
        import numpy as np
        quiet = {name: 0 for name in SPREAD} | {"person": 8, "word": 8, "packet": 5, "noise": noise}
        return simulate(allocate_readers(readers, WORDS, 2), gap, share, quiet, np.random.default_rng(3), returning)

    def test_recovers_a_known_flattening_even_with_dropout(self):
        for returning in (1.0, 0.7):
            found = estimate(**self.ratings(14, 0.0, returning=returning))
            self.assertAlmostEqual(found["flattening"]["estimate"], 0, delta=0.05)
            self.assertAlmostEqual(found["shift"]["estimate"], 0, delta=0.05)
        ratings = self.ratings(14, 0.0)
        muted = (ratings["version"] == "ai") * ((ratings["tone"] == "warm") - 0.5) * 7
        found = estimate(**{**ratings, "rating": ratings["rating"] - muted})
        self.assertAlmostEqual(found["flattening"]["estimate"], 7, delta=0.05)
        self.assertAlmostEqual(found["shift"]["estimate"], 0, delta=0.05)

    def test_a_uniform_lift_is_shift_and_not_flattening(self):
        ratings = self.ratings(14, 0.0)
        found = estimate(**{**ratings, "rating": ratings["rating"] + 3 * (ratings["version"] == "ai")})
        self.assertAlmostEqual(found["shift"]["estimate"], 3, delta=0.05)
        self.assertAlmostEqual(found["flattening"]["estimate"], 0, delta=0.05)

    def test_original_versions_do_not_enter_the_comparison(self):
        import numpy as np
        rows = allocate_raters(24, WORDS, 2)
        ratings = simulate(rows, 40, 0.0, SPREAD, np.random.default_rng(4))
        changed = {**ratings, "rating": ratings["rating"] + 30 * (ratings["version"] == "original")}
        self.assertEqual(estimate(**ratings), estimate(**changed))


if __name__ == "__main__":
    unittest.main()
