import argparse
import json
import tempfile
import unittest
from pathlib import Path

from src.ber.core import sha256
from src.ber.delta_stream_validate import validate
from src.ber.e02_delta_output import run


class DeltaOutputTest(unittest.TestCase):
    def test_unseen_country_threshold_and_stream_consistency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "test_source1.tsv").write_text(
                "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
                "S1-1\tAcme\t1 Main St\tUS\n"
                "S1-2\tBistro\t2 Rue A\tFrance\n", encoding="utf-8")
            matching = root / "original_matching.tsv"
            candidate = root / "original_candidate.tsv"
            scored = root / "original_scored.tsv"
            matching.write_text("source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\nS1-2\tS3-2\n", encoding="utf-8")
            candidate.write_text("source1_entity_id\tcandidate_entity_ids\nS1-1\tS2-1\nS1-2\tS3-2\n", encoding="utf-8")
            scored.write_text("source1_entity_id\tcandidate_entity_id\tscore\nS1-1\tS2-1\t0.92\nS1-2\tS3-2\t0.92\n", encoding="utf-8")
            identity = root / "identity.json"
            identity.write_text(json.dumps({"files": {k: {"sha256": sha256(v)} for k, v in
                                              (("matching", matching), ("candidate", candidate), ("scored", scored))}}), encoding="utf-8")
            out = root / "new"
            args = argparse.Namespace(test_dir=data, e02_matching=matching, e02_candidates=candidate,
                e02_scores=scored, e02_identity=identity, test_index=root, out=out,
                threshold=.90, source2_threshold=None, source3_threshold=None,
                reject_numeric=False, cap=None, margin_requirement=0.0, ambiguous_extra=0.0,
                unseen_threshold=.95, known_countries=["US", "India"])
            result = run(args)
            self.assertEqual(result["selected_matches"], 1)
            self.assertIn("S1-2\t\n", (out / "matching_results.tsv").read_text(encoding="utf-8"))
            check = validate(data, out / "matching_results.tsv", out / "candidate_pairs.tsv",
                scored, out / "e02_delta_config.json", root, root / "check.json")
            self.assertTrue(check["passed"])


if __name__ == "__main__":
    unittest.main()
