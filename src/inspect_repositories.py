"""Export code cells only for review; never execute third-party notebooks."""
import json
from pathlib import Path
root=Path('evidence/foursquare'); out=Path('evidence/code_review'); out.mkdir(exist_ok=True)
names=['exp037_stage1_fold_0_1','exp061_stage1_fold_0_1','exp087_3rd_stage_catboost','exp113[ensemble_pp]','fe035_near100_feature','fe029_foursquare_bert-base-multilingual-uncased']
for p in root.rglob('*.ipynb'):
    if p.stem in names:
        nb=json.loads(p.read_text(encoding='utf-8'))
        (out/(p.stem+'.py')).write_text('\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'),encoding='utf-8')
