"""Metrics, and the comparison of the v1 and v2 models on the same posts."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


def label_matrix(tag_lists, tags):
    pos = {t: j for j, t in enumerate(tags)}
    Y = np.zeros((len(tag_lists), len(tags)), dtype=np.int8)
    for i, ts in enumerate(tag_lists):
        for t in ts:
            if t in pos:
                Y[i, pos[t]] = 1
    return Y


def best_threshold(S, Y, grid=np.linspace(0.05, 0.9, 18)):
    """Threshold with the best F1 micro. To be called on the validation set, never on a test set."""
    return float(grid[int(np.argmax([f1_score(Y, S >= t, average='micro', zero_division=0) for t in grid]))])


def metrics(S, Y, threshold, k=3):
    P = (S >= threshold).astype(np.int8)
    top = np.argsort(-S, 1)[:, :k]
    hits = np.take_along_axis(Y, top, 1).sum(1)
    return {'f1_micro': f1_score(Y, P, average='micro', zero_division=0),
            'f1_macro': f1_score(Y, P, average='macro', zero_division=0),
            'p_at_3': float(np.mean(hits / k)),
            'r_at_3': float(np.mean(hits / np.maximum(Y.sum(1), 1)))}


def split_2010(csv='stackoverflow_posts.csv', seed=42, n_tags=50):
    """The test set of POC.ipynb: same filter, same split, same seed. Returns titles and tag lists."""
    df = pd.read_csv(csv)
    top = set(df.tag_name.value_counts().head(n_tags).index)
    posts = df.groupby('post_id').agg(title=('title', 'first'), tags=('tag_name', list)).reset_index()
    posts = posts[posts.tags.map(lambda ts: any(t in top for t in ts))].reset_index(drop=True)
    _, tmp = train_test_split(np.arange(len(posts)), test_size=0.30, random_state=seed)
    _, te = train_test_split(tmp, test_size=0.50, random_state=seed)
    return posts.title.values[te].tolist(), posts.tags.values[te].tolist()


def on_common_tags(S, tags, threshold, tag_lists, common):
    """Metrics restricted to the tags known by both models, on the posts that have at least one."""
    Y = label_matrix(tag_lists, common)
    rows = Y.sum(1) > 0
    cols = [tags.index(t) for t in common]
    return {'n_posts': int(rows.sum()), 'n_tags': len(common), **metrics(S[rows][:, cols], Y[rows], threshold)}
