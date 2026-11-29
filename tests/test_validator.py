import subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class TestValidator(unittest.TestCase):
    def test_valid_and_provenance_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for source in [1,2,3]:
                (p/f'test_source{source}.tsv').write_text(f'entity_id\tbusiness_name\tbusiness_address\tcountry\nS{source}-1\tExample\t1 Example Road\tUnseenCountry\n',encoding='utf-8')
            (p/'matching.tsv').write_text('source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\n',encoding='utf-8')
            (p/'candidate.tsv').write_text('source1_entity_id\tcandidate_entity_ids\nS1-1\tS2-1,S3-1\n',encoding='utf-8')
            (p/'scored.tsv').write_text('source1_entity_id\tcandidate_entity_id\nS1-1\tS2-1\nS1-1\tS3-1\n',encoding='utf-8')
            cmd=[sys.executable,str(ROOT/'src/strict_validate.py'),'--matching',str(p/'matching.tsv'),'--candidate',str(p/'candidate.tsv'),'--test-dir',str(p),'--official',str(ROOT/'student_resource/utils/validate_submission.py'),'--scored-pairs',str(p/'scored.tsv')]
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            (p/'scored.tsv').write_text('source1_entity_id\tcandidate_entity_id\nS1-1\tS2-1\n',encoding='utf-8')
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
    def test_official_warning_becomes_failure(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for source in [1,2,3]:
                (p/f'test_source{source}.tsv').write_text(f'entity_id\tbusiness_name\tbusiness_address\tcountry\nS{source}-1\tExample\tExample\tFrance\n')
            (p/'matching.tsv').write_text('source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\n')
            (p/'candidate.tsv').write_text('source1_entity_id\tcandidate_entity_ids\nS1-1\t\n')
            cmd=[sys.executable,str(ROOT/'src/strict_validate.py'),'--matching',str(p/'matching.tsv'),'--candidate',str(p/'candidate.tsv'),'--test-dir',str(p),'--official',str(ROOT/'student_resource/utils/validate_submission.py')]
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('not present',result.stderr)
if __name__=='__main__': unittest.main()
