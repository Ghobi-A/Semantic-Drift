"""Method regression checks independent of dataset downloads."""

import unittest

import numpy as np
import pandas as pd

from .context import context_distances, within_usage
from .metrics import decompose_affect, fit_rotation
from .run import frequency_matched
from .sources import TARGET, mask_target


class HistoricalMethodTests(unittest.TestCase):
    def test_procrustes_recovers_known_rotation(self):
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        rotation = np.array([[0., -1.], [1., 0.]])
        late = vectors @ rotation
        np.testing.assert_allclose(vectors @ fit_rotation(vectors, late), late)

    def test_dispersion_adjustment_for_identical_period_distributions(self):
        both = np.tile(np.eye(2), (4, 1))
        groups = np.repeat([1, 2], 4)
        apd, contrast = context_distances(both @ both.T, groups)
        self.assertAlmostEqual(apd, 0.5)
        # Cross-period copies can match exactly. The unbiased within-period
        # average excludes each vector's comparison to itself.
        self.assertAlmostEqual(contrast, -1 / 6)

    def test_period_contrast_with_a_depleted_group_is_undefined(self):
        gram = np.eye(3)
        apd, contrast = context_distances(gram, np.array([1, 2, 2]))
        self.assertEqual(apd, 1)
        self.assertTrue(np.isnan(contrast))
        self.assertTrue(all(np.isnan(value) for value in context_distances(gram, np.array([2] * 3))))

    def test_sense_standardization_removes_pure_composition_change(self):
        groups = np.repeat([1, 2], 15)
        clusters = np.repeat([0, 1, 0, 1], [10, 5, 5, 10])
        affect = np.where(clusters == 1, 8., 2.)
        within, overall, coverage = decompose_affect(affect, groups, clusters)
        self.assertAlmostEqual(within, 0)
        self.assertAlmostEqual(overall, 2)
        self.assertAlmostEqual(coverage, 1)

    def test_frequency_match_is_same_pos_and_no_reuse(self):
        frame = pd.DataFrame({
            "changed": [1, 1, 0, 0, 0],
            "pos": ["nn", "nn", "nn", "vb", "nn"],
            "log_frequency": [-5.0, -5.1, -5.12, -5.0, -6.0],
        }, index=list("abcde"))
        pairs = frequency_matched(frame)
        self.assertEqual([(a, b) for a, b, _ in pairs], [("b", "c")])

    def test_target_mask_does_not_keep_the_target_form(self):
        self.assertEqual(mask_target("a red bird", 2, 5).split(), ["a", TARGET, "bird"])
        with self.assertRaises(ValueError):
            mask_target("a red bird", -1, 5)

    def test_within_usage_uses_ties_at_half_credit(self):
        frame = pd.DataFrame({
            "word": ["sample"] * 3,
            "usage": ["context"] * 3,
            "definition": ["first", "first", "second"],
            "human": [4., 3., 1.],
            "score": [0.25, 0.75, 0.5],
        })
        result = within_usage(frame, np.random.default_rng(0), 5)
        self.assertEqual(result["estimate"], 0.5)
        self.assertEqual(result["definition_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
