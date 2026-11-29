import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from src.ber.core import SOURCE_HEADER
from src.ber.e03_delta_assemble import run as assemble
from src.ber.e03_delta_validate import run as validate

class HybridOutputTest(unittest.TestCase):
    def test_disjoint_overlay_preserves_ordinary_and_unseen_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/"base";test=root/"test";out=root/"out"
            base.mkdir();test.mkdir()
            def write(path,header,rows):
                with path.open("w",encoding="utf-8",newline="") as f:
                    w=csv.writer(f,delimiter="\t",lineterminator="\n");w.writerow(header);w.writerows(rows)
            write(test/"test_source1.tsv",SOURCE_HEADER,[("S1-A","Acme","12 Main Road","France"),("S1-B","Bravo","20 Main Road","France"),("S1-C","Charlie","30 Main Road","India")])
            write(base/"matching_results.tsv",("source1_entity_id","matched_entity_ids"),[("S1-A",""),("S1-B","S2-B"),("S1-C","")])
            write(base/"candidate_pairs.tsv",("source1_entity_id","candidate_entity_ids"),[("S1-A","S2-A"),("S1-B","S2-B"),("S1-C","S2-C")])
            old_scores=root/"old_scores.tsv"
            write(old_scores,("source1_entity_id","candidate_entity_id","score"),[("S1-A","S2-A","0.2"),("S1-B","S2-B","0.95"),("S1-C","S2-C","0.2")])
            delta_header=("query_id","country","candidate_ids","scores","matched_ids","threshold")
            delta=[root/"delta0.tsv",root/"delta1.tsv"]
            write(delta[0],delta_header,[("S1-A","France","S2-A,S3-A","[0.965,0.99]","S3-A","0.97")])
            write(delta[1],delta_header,[("S1-C","India","S2-C,S3-C","[0.965,0.2]","S2-C","0.96")])
            args=SimpleNamespace(base=base,base_scores=old_scores,test_dir=test,delta=delta,out=out,scores=root/"new_scores.tsv",expected_queries=3)
            assemble(args)
            args.weak_gate=False;args.route_country="all";args.best_max=.70;args.expected_routed=2
            validate(args)
            with (out/"matching_results.tsv").open(encoding="utf-8") as f:
                rows=list(csv.reader(f,delimiter="\t"))[1:]
            self.assertEqual(rows,[["S1-A","S3-A"],["S1-B","S2-B"],["S1-C","S2-C"]])
            with (out/"matching_results.tsv").open("a",encoding="utf-8") as f:f.write("S1-X\t\n")
            with self.assertRaises(ValueError):validate(args)

if __name__=="__main__":unittest.main()
