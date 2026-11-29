"""Supplement (never modify) the bundled official validator.
Requires candidate file, exact headers, ID checks, and no warnings.
Optional long-form scored-pair manifest must equal candidate sets exactly.
Uses official in-memory validator: full candidate files may need substantial RAM.
"""
import argparse,csv,importlib.util
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--matching',type=Path,required=True); p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--test-dir',type=Path,required=True); p.add_argument('--official',type=Path,default=Path('student_resource/utils/validate_submission.py')); p.add_argument('--scored-pairs',type=Path)
    a=p.parse_args(); errors=[]
    for path,col in [(a.matching,'matched_entity_ids'),(a.candidate,'candidate_entity_ids')]:
        if not path.is_file(): errors.append(f'Missing {path}'); continue
        with path.open(encoding='utf-8',newline='') as f:
            if f.readline().rstrip('\r\n')!='source1_entity_id\t'+col: errors.append(f'Noncanonical header in {path}')
    if errors: raise SystemExit('\n'.join(errors))
    spec=importlib.util.spec_from_file_location('official_validator',a.official); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    e,w=module.validate(str(a.matching),str(a.candidate),str(a.test_dir),check_ids=True); errors.extend(e); errors.extend(w)
    if a.scored_pairs:
        scored={}
        with a.scored_pairs.open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                ids=scored.setdefault(r['source1_entity_id'],set())
                if r['candidate_entity_id'] in ids: errors.append('Duplicate scored pair')
                ids.add(r['candidate_entity_id'])
        with a.candidate.open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                exported=set(filter(None,r['candidate_entity_ids'].split(',')))
                if exported!=scored.pop(r['source1_entity_id'],set()): errors.append('Candidate/scored manifest mismatch for '+r['source1_entity_id'])
        if scored: errors.append('Scored queries missing from candidate export')
    if errors: raise SystemExit('STRICT FAIL\n'+'\n'.join(errors[:30]))
    print('STRICT PASS'+(' including exact scored-pair manifest' if a.scored_pairs else '; scorer-manifest provenance not supplied'))
if __name__=='__main__': main()
