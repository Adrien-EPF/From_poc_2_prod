"""API tests with a stub predictor: no model needed."""
from fastapi.testclient import TestClient

import api


class StubPredictor:
    tags, threshold, uses_body = ['python', 'json'], 0.4, True

    def predict(self, titles, bodies=None, top_k=10):
        bodies = bodies or [''] * len(titles)
        return [{'tags': ['python'] if 'python' in (t + b).lower() else [],
                 'top': [{'tag': 'python', 'score': 0.9}]} for t, b in zip(titles, bodies)]

    def explain(self, title, body='', tags=()):
        words = title.split()
        return {'words': words, 'tags': [{'tag': t, 'score': 0.9, 'weights': [0.1] * len(words)} for t in tags]}


api.app.dependency_overrides[api.get_predictor] = StubPredictor
client = TestClient(api.app)  # outside a `with` block: the lifespan does not load the real model


def test_health():
    assert client.get('/health').json() == {'status': 'ok'}


def test_single():
    r = client.post('/predict', json={'title': 'Parse JSON in Python'})
    assert r.status_code == 200
    assert r.json() == {'title': 'Parse JSON in Python', 'tags': ['python'],
                        'top': [{'tag': 'python', 'score': 0.9}]}


def test_batch_keeps_order():
    titles = ['Parse JSON in Python', 'LINQ group by']
    r = client.post('/predict/batch', json={'titles': titles})
    assert r.status_code == 200
    preds = r.json()['predictions']
    assert [p['title'] for p in preds] == titles
    assert [p['tags'] for p in preds] == [['python'], []]


def test_rejects_empty_title():
    assert client.post('/predict', json={'title': ''}).status_code == 422
    assert client.post('/predict/batch', json={'titles': ['ok', '']}).status_code == 422


def test_rejects_empty_or_oversized_batch():
    assert client.post('/predict/batch', json={'titles': []}).status_code == 422
    too_many = ['t'] * (api.MAX_BATCH + 1)
    assert client.post('/predict/batch', json={'titles': too_many}).status_code == 422


def test_body_is_optional_and_used():
    r = client.post('/predict', json={'title': 'Parse a file', 'body': 'I use Python 3'})
    assert r.json()['tags'] == ['python']


def test_info():
    assert client.get('/info').json() == {'threshold': 0.4, 'uses_body': True, 'tags': ['python', 'json']}


def test_explain_one_weight_per_word():
    r = client.post('/explain', json={'title': 'Parse JSON in Python', 'tags': ['python', 'json']})
    assert r.status_code == 200
    e = r.json()
    assert e['words'] == ['Parse', 'JSON', 'in', 'Python']
    assert [t['tag'] for t in e['tags']] == ['python', 'json']
    assert all(len(t['weights']) == 4 for t in e['tags'])


def test_explain_rejects_unknown_tag_and_long_title():
    assert client.post('/explain', json={'title': 'x', 'tags': ['cobol']}).status_code == 422
    long = ' '.join(['w'] * (api.MAX_WORDS + 1))
    assert client.post('/explain', json={'title': long, 'tags': ['python']}).status_code == 422
