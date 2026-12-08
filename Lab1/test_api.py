"""API tests with a stub predictor: no model needed."""
from fastapi.testclient import TestClient

import api


class StubPredictor:
    def predict(self, titles, top_k=3):
        return [{'tags': ['python'] if 'python' in t.lower() else [],
                 'top': [{'tag': 'python', 'score': 0.9}]} for t in titles]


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
