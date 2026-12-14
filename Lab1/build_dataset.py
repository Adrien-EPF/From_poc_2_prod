"""Build the v2 dataset: Stack Overflow questions from 2008 to 2022, title + body + tags.

Run:  python build_dataset.py   (from Lab1/, writes data/, about 2.5 GB read over HTTP)

Source: mikex86/stackoverflow-posts on the Hugging Face Hub (CC BY-SA), pinned to a
revision. Its files are ordered by date, so reading one row group in every third file
covers all years without downloading the 34 GB. Recent years weigh up to 3 times more.
The output is deterministic: Colab and a local run get the same splits.
"""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = 'datasets/mikex86/stackoverflow-posts@9e791fe8997879cf127e2a0b006bad3484bbda32'
N_FILES, STEP = 59, 3
N_TAGS = 200
BODY_CHARS = 1000  # the model reads 128 tokens: more text would be cut anyway
SEED = 42
COLS = ['Id', 'Title', 'Body', 'Tags', 'CreationDate', 'Score']


def read_file(k, n, seed):
    """n random questions from the first row group of file k."""
    from huggingface_hub import HfFileSystem
    path = '%s/stackoverflow-posts-%05d-of-00058.parquet' % (REPO, k)
    with HfFileSystem(token=False).open(path, block_size=2 ** 23) as f:
        t = pq.ParquetFile(f).read_row_group(0, columns=COLS)
    t = t.filter(pc.and_(pc.is_valid(t['Title']), pc.is_valid(t['Tags'])))
    keep = np.sort(np.random.RandomState(seed).permutation(len(t))[:n])
    df = t.take(keep).to_pandas()
    df['Body'] = df.Body.fillna('').str.slice(0, BODY_CHARS)
    df['Tags'] = df.Tags.map(list)
    print('file %02d: %s, %d questions' % (k, str(df.CreationDate.iloc[0])[:7], len(df)), flush=True)
    return df


def build(out='data', n_train=200_000, n_val=5_000, n_test=10_000, old_csv='stackoverflow_posts.csv'):
    files = list(range(0, N_FILES, STEP))
    w = np.linspace(1, 3, len(files))
    # 30 % margin: posts without any of the kept tags are dropped below
    quota = np.ceil(1.3 * (n_train + n_val + n_test) * w / w.sum()).astype(int)
    with ThreadPoolExecutor(4) as ex:
        df = pd.concat(ex.map(read_file, files, quota, [SEED + k for k in files]), ignore_index=True)
    df.columns = ['post_id', 'title', 'body', 'tags', 'date', 'score']

    # posts of the v1 dataset stay out, so that the 2010 test set is unseen by v2
    df = df[~df.post_id.isin(set(pd.read_csv(old_csv).post_id))]
    df = df[~df.title.str.lower().str.strip().duplicated()]

    tags = [t for t, _ in sorted(Counter(t for ts in df.tags for t in ts).items(),
                                 key=lambda x: (-x[1], x[0]))[:N_TAGS]]
    total, kept = df.tags.str.len().sum(), set(tags)
    df['tags_kept'] = df.tags.map(lambda ts: [t for t in ts if t in kept])
    print('%d posts, %d tags cover %.1f %% of tag uses, %.1f %% of posts have none of them' % (
        len(df), N_TAGS, 100 * df.tags_kept.str.len().sum() / total, 100 * (df.tags_kept.str.len() == 0).mean()))
    df = df[df.tags_kept.str.len() > 0].sample(frac=1, random_state=SEED).reset_index(drop=True)
    need = n_train + n_val + n_test
    assert len(df) >= need, 'only %d posts for %d requested' % (len(df), need)

    os.makedirs(out, exist_ok=True)
    cuts = {'test': (0, n_test), 'val': (n_test, n_test + n_val), 'train': (n_test + n_val, need)}
    for name, (a, b) in cuts.items():
        df.iloc[a:b].to_parquet(os.path.join(out, name + '.parquet'), index=False)
    with open(os.path.join(out, 'tags.json'), 'w', encoding='utf-8') as f:
        json.dump(tags, f)
    print({k: b - a for k, (a, b) in cuts.items()}, '| top tags:', tags[:15])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data')
    ap.add_argument('--n-train', type=int, default=200_000)
    a = ap.parse_args()
    build(a.out, a.n_train)
