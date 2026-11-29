import unittest

from src.ber.pair_features import FEATURE_NAMES
from src.ber.residual import RESIDUAL_FEATURE_NAMES, residual_features, union, weak_reasons


def item(eid="S2-1", name="Acme Store", address="12 Main Street"):
    return {"entity_id": eid, "name": name, "address": address, "country": "US",
            "source": 2, "channels": {"exact_name": {"rank": 1, "score": 1.0}}}


class ResidualTest(unittest.TestCase):
    def test_high_confidence_multiple_matches_do_not_force_weak(self):
        query = ("Acme Store", "12 Main Street", "US")
        candidates = [item(), item("S2-2")]
        self.assertNotIn("low_best_second_margin", weak_reasons(query, candidates, [.99, .98]))

    def test_non_latin_and_missing_field_route(self):
        query = ("दुकान", "", "India")
        reasons = weak_reasons(query, [], [])
        self.assertIn("non_latin_script", reasons)
        self.assertIn("missing_field", reasons)
        self.assertIn("no_selected_matches", reasons)

    def test_features_and_deduplication(self):
        query = ("Acme Store", "12 Main Street", "US")
        base = item()
        added = item("S2-2", "Acme", "12 Main St")
        added["channels"] = {"address_ngrams": {"rank": 1, "score": 1.0}}
        result = union([base], [base, added])
        self.assertEqual([x["entity_id"] for x in result], ["S2-1", "S2-2"])
        self.assertEqual(len(residual_features(query, added)), len(FEATURE_NAMES) + len(RESIDUAL_FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
