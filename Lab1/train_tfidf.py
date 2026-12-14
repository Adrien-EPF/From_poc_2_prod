"""ML model of v2: TF-IDF + logistic regression, trained on the same posts as DistilBERT v2.

Run:  python train_tfidf.py   (from Lab1/, after build_dataset.py, CPU only)
Like DistilBERT, it sees half of the training posts without their body.
Writes the metrics on the v2 test set to tfidf_v2_results.json.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

import evaluation as ev


def text(df, with_body):
    return [t + ' ' + b if w else t for t, b, w in zip(df.title, df.body, with_body)]


def fit_one(X, y):
    # logistic regression fitted by SGD: liblinear, used in the POC, takes minutes per tag here
    m = SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=20, tol=1e-4, random_state=42).fit(X, y)
    return m.coef_[0].astype(np.float32), m.intercept_[0]


if __name__ == '__main__':
    t0 = time.time()
    tags = json.load(open('data/tags.json', encoding='utf-8'))
    train, val, test = (pd.read_parquet('data/%s.parquet' % s) for s in ('train', 'val', 'test'))
    Ytr, Yva, Yte = (ev.label_matrix(d.tags, tags) for d in (train, val, test))
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True,
                          token_pattern=r'(?u)[\w#+.\-]+', dtype=np.float32)
    X = vec.fit_transform(text(train, np.random.RandomState(42).rand(len(train)) < 0.5))
    print('features', X.shape, '%.0fs' % (time.time() - t0), flush=True)
    fits = Parallel(n_jobs=4, verbose=1)(delayed(fit_one)(X, Ytr[:, j]) for j in range(len(tags)))
    W, b = np.stack([f[0] for f in fits], 1), np.array([f[1] for f in fits])
    scores = lambda texts: 1 / (1 + np.exp(-(vec.transform(texts) @ W + b)))

    thr = ev.best_threshold(scores(text(val, np.arange(len(val)) % 2 == 1)), Yva)  # same mix as DistilBERT
    res = {'threshold': thr}
    for name, w in (('title', False), ('title_body', True)):
        res[name] = ev.metrics(scores(text(test, [w] * len(test))), Yte, thr)
    json.dump(res, open('tfidf_v2_results.json', 'w', encoding='utf-8'), indent=2)
    print(json.dumps(res, indent=2), '%.0fs' % (time.time() - t0))
