import unittest

from src.ber.policy_diagnose import choose


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            ("S2-a", .91, 2, False),
            ("S3-b", .90, 3, True),
            ("S3-c", .79, 3, False),
        ]

    def test_global_source_and_numeric(self):
        self.assertEqual(choose(self.pairs, .80), ["S2-a", "S3-b"])
        self.assertEqual(choose(self.pairs, .80, (.95, .80)), ["S3-b"])
        self.assertEqual(choose(self.pairs, .80, reject_numeric=True), ["S2-a"])

    def test_cap_and_ambiguity(self):
        self.assertEqual(choose(self.pairs, .70, cap=1), ["S2-a"])
        self.assertEqual(choose(self.pairs, .80, margin_requirement=.02, ambiguous_extra=.12), [])


if __name__ == "__main__":
    unittest.main()
