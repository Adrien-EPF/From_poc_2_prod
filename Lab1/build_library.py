"""Pick the questions of the page's "random question" button: 500 posts of the v2 test set.

Run:  python build_library.py   (from Lab1/, after build_dataset.py)
"""
import json

import pandas as pd

df = pd.read_parquet('data/test.parquet')
kept = set(json.load(open('data/tags.json', encoding='utf-8')))
# upvoted questions, readable on a small screen, with only tags the model can suggest
ok = (df.score >= 1) & df.title.str.len().between(20, 110) & (df.body.str.len() >= 80) \
    & df.tags.map(lambda ts: all(t in kept for t in ts))
lib = df[ok].sample(500, random_state=42)
rows = [{'post_id': int(r.post_id), 'title': r.title, 'body': r.body.strip(), 'tags': list(r.tags)}
        for r in lib.itertuples()]
with open('question_library.json', 'w', encoding='utf-8', newline='\n') as f:
    json.dump(rows, f, ensure_ascii=False, indent=0)
print(ok.sum(), 'candidates,', len(rows), 'kept')
