import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ber.core import Config, detected_script, f05, norm, read_tsv, transliterate, views
from ber.folds import make_folds
from ber.retrieval import build_index, candidates_for, prune, write_candidates
from ber.evaluate import evaluate, sweep
from ber.manifest_validate import validate_manifest
from ber.target_segments import evaluate_target_segments
from ber.target_folds import materialize, unlinked_target_role
from ber.parallel import run_sharded
from ber.core import sha256
from ber.replay import replay
from ber.bootstrap import bootstrap
from ber.subset import nonlockbox
from ber.baselines import measure_all_empty
from ber.fast_blocks import build as build_blocks, open_index as open_blocks, retrieve as retrieve_blocks
from ber.pair_features import FEATURE_NAMES, features
from ber.baseline_model import score_report


def write(path, text):
    path.write_text(text, encoding="utf-8")


class FoundationTest(unittest.TestCase):
    def test_parser_empty_and_metric(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.tsv"
            write(p, "entity_id\tbusiness_name\tbusiness_address\tcountry\nS1-1\tA\t\tUS\n")
            self.assertEqual(list(read_tsv(p, ("entity_id", "business_name", "business_address", "country")))[0][2], "")
            write(p, "entity_id\tbusiness_name\tbusiness_address\tcountry\nS1-1\tA\tB\tUS\textra\n")
            with self.assertRaises(ValueError):
                list(read_tsv(p, ("entity_id", "business_name", "business_address", "country")))
            write(p, "source1_entity_id\tmatched_entity_ids\nS1-1\t\nS1-2\tS2-1\n")
            self.assertEqual(measure_all_empty(p, Path(t) / "baseline.json")["macro_f05"], .5)
        self.assertEqual(f05(set(), set()), 1)
        self.assertEqual(f05({"a"}, set()), 0)
        self.assertAlmostEqual(f05({"a"}, {"a", "b"}), 1.25/1.5)
        self.assertAlmostEqual(f05({"a", "b", "c"}, {"a", "c"}), 5/7)

    def test_views(self):
        self.assertEqual(norm("CAFÉ—Inc."), "café inc")
        self.assertEqual(views("Acme Private Limited", "12 Main St")["suffix_name"], "acme")
        self.assertIn("ram", transliterate("राम"))
        self.assertEqual(detected_script("தமிழ்"), "Tamil")

    def test_baseline_entity_decision_includes_empty(self):
        rows = {
            "S1-1": {"query": ("", "", "US"), "truth": set(), "candidates": []},
            "S1-2": {"query": ("Acme", "1 Main", "US"), "truth": {"S2-1"},
                     "candidates": [{"entity_id": "S2-1"}]},
        }
        result = score_report(rows, {"S1-1": [], "S1-2": [.9]}, .5)
        self.assertEqual(result["macro_f05"], 1.0)
        self.assertEqual(result["singleton_accuracy"], 1.0)

    def test_folds_and_candidates(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            data = root / "data"
            data.mkdir()
            header = "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
            write(data/"train_source1.tsv", header + "S1-1\tAcme LLC\t12 Main St\tUS\nS1-2\tAcme LLC\t12 Main St\tUS\nS1-3\tCafe X\t4 Rue\tFrance\n")
            write(data/"train_source2.tsv", header + "S2-1\tAcme Inc\t12 Main Street\tUS\nS2-2\tCafe X\t4 Rue\tFrance\n")
            write(data/"train_source3.tsv", header + "S3-1\tAcme LLC\t12 Main St\tUS\n")
            write(data/"train_ground_truth.tsv", "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1,S3-1\nS1-2\tS2-1\nS1-3\tS2-2\n")
            c = Config(query_count=3, gallery_fraction=1.0, total_cap_per_source=8)
            folds = make_folds(data, root/"folds", c)
            self.assertEqual(folds["components"], 2)
            rows = (root/"folds"/"folds_seed17.tsv").read_text().splitlines()
            self.assertEqual(rows[1].split("\t")[2], rows[2].split("\t")[2])
            self.assertEqual(materialize(root/"folds", data/"train_ground_truth.tsv")["linked_target_rows_per_seed"], 4)
            with self.assertRaises(ValueError):
                unlinked_target_role("S1-1", c, 17)
            out = root/"run"
            build_index(data, out, c, {"S2-1", "S2-2", "S3-1"})
            self.assertEqual(build_index(data, out, c, {"S2-1", "S2-2", "S3-1"})["gallery"]["2"]["indexed"], 2)
            block_dir = root / "blocks"
            self.assertEqual(build_blocks(out / "gallery.sqlite", block_dir, True)["source_rows"]["2"], 2)
            block_con = open_blocks(block_dir)
            block_hits = retrieve_blocks(block_con, "Cafe X", "4 Rue", "France")
            block_con.close()
            self.assertIn("S2-2", {x["entity_id"] for x in block_hits})
            self.assertEqual(len(features(("Cafe X", "4 Rue", "France"), block_hits[0])), len(FEATURE_NAMES))
            con = sqlite3.connect(out/"gallery.sqlite")
            raw, _ = candidates_for(con, "Acme LLC", "12 Main St", "US", c)
            rescue, _ = candidates_for(con, "Cafe X", "", "Unknown country", c)
            con.close()
            self.assertIn("S3-1", raw)
            self.assertIn("S2-1", prune(raw, c)[0])
            self.assertIn("S2-2", rescue)
            queries = {"S1-1": ("Acme LLC", "12 Main St", "US"), "S1-2": ("Acme LLC", "12 Main St", "US"), "S1-3": ("Cafe X", "4 Rue", "France")}
            truth = {"S1-1": {"S2-1", "S3-1"}, "S1-2": {"S2-1"}, "S1-3": {"S2-2"}}
            write_candidates(out, data, c, queries, truth)
            report = evaluate(out, c)
            self.assertEqual(report["overall"]["edge_recall"], 1)
            self.assertEqual(len(sweep(out, c)), 6)
            self.assertEqual(validate_manifest(out)["pairs"], report["overall"]["candidate_pairs"])
            self.assertEqual(evaluate_target_segments(out)["missing_truth_targets_from_gallery"], 0)
            parallel_out = root/"parallel"
            first = run_sharded(data, out, parallel_out, c, 2)
            second = run_sharded(data, out, parallel_out, c, 2)
            self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
            self.assertEqual(first["manifest_sha256"], sha256(out/"candidate_manifest.tsv"))
            identical = replay(parallel_out, root/"identical", c, 1.0, 8)
            self.assertEqual(identical["candidate_manifest_sha256"], first["manifest_sha256"])
            selected = replay(parallel_out, root/"selected", c, 1.0, 4)
            self.assertEqual(selected["queries"], 3)
            self.assertEqual(selected["evaluation"]["edge_recall"], 1)
            self.assertEqual(bootstrap(root/"selected", replicates=20)["edge_recall_ci95"], [1.0, 1.0])
            manual_folds = root/"manual_folds.tsv"
            write(manual_folds, "source1_entity_id\tcomponent_id\trole\tcountry\ttruth_cardinality\nS1-1\tS1-1\tlockbox\tUS\t2\nS1-2\tS1-2\tfold0\tUS\t1\nS1-3\tS1-3\tfold0\tFrance\t1\n")
            partition = nonlockbox(parallel_out, manual_folds, root/"tuning", c)
            self.assertEqual(partition["tuning_queries"], 2)
            self.assertEqual(partition["excluded_lockbox_queries"], 1)

    def test_pruning_preserves_channel_heads_and_records_spill(self):
        raw = {
            "S2-1": {"source": 2, "channels": {"name": {"rank": 1, "score": 2.0}}},
            "S2-2": {"source": 2, "channels": {"address": {"rank": 1, "score": 2.0}}},
            "S2-3": {"source": 2, "channels": {"name": {"rank": 4, "score": 1.0}}},
        }
        chosen, reasons = prune(raw, Config(total_cap_per_source=1, preserve_top=1))
        self.assertEqual(set(chosen), {"S2-1", "S2-2"})
        self.assertEqual(reasons["S2:mandatory_spill"], 1)
        self.assertEqual(reasons["S2:cap_pruned"], 1)


if __name__ == "__main__":
    unittest.main()
