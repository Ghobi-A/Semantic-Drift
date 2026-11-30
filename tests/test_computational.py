import unittest
from semantic_drift.computational import run_chain, signed_drift

class ComputationalTests(unittest.TestCase):
    def test_copy(self):
        records = run_chain("A mavren occurred.", "mavren", "verbatim")
        self.assertEqual(len(records), 4)
        self.assertTrue(all(r.source == r.output for r in records))

    def test_previous_only(self):
        records = run_chain("A mavren occurred.", "mavren", "rewrite",
                            lambda text, nonce, condition: text + " Again.")
        self.assertEqual(records[1].source, records[0].output)
        self.assertEqual(records[-1].output.count("Again."), 4)

    def test_missing_nonce(self):
        with self.assertRaises(ValueError):
            run_chain("A mavren occurred.", "mavren", "rewrite",
                      lambda *args: "invalid")

    def test_drift(self):
        self.assertEqual(signed_drift(50, 35), -15)
        with self.assertRaises(ValueError):
            signed_drift(50, 101)
