"""Streamlit page tests with a fake API: no server and no model needed."""
from unittest import mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

import streamlit_app

APP = 'streamlit_app.py'


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


def fake_pred(title):
    tags = ['python'] if 'python' in title.lower() else []
    return {'title': title, 'tags': tags,
            'top': [{'tag': 'python', 'score': 0.9}, {'tag': 'json', 'score': 0.4},
                    {'tag': 'java', 'score': 0.1}]}


def fake_post(url, json, timeout):
    if url.endswith('/predict/batch'):
        assert 1 <= len(json['titles']) <= streamlit_app.MAX_BATCH
        return FakeResponse(200, {'predictions': [fake_pred(t) for t in json['titles']]})
    return FakeResponse(200, fake_pred(json['title']))


@pytest.fixture
def api_up():
    with mock.patch('requests.get', return_value=FakeResponse(200, {'status': 'ok'})), \
         mock.patch('requests.post', side_effect=fake_post) as post:
        yield post


@pytest.fixture
def api_down():
    err = requests.ConnectionError('refused')
    with mock.patch('requests.get', side_effect=err), mock.patch('requests.post', side_effect=err):
        yield


def run():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def test_status_online(api_up):
    at = run()
    assert at.sidebar.success[0].value == 'En ligne'


def test_status_offline(api_down):
    at = run()
    assert 'Hors ligne' in at.sidebar.error[0].value


def test_single_question(api_up):
    at = run()
    at.text_input[0].input('Parse JSON in Python').run()
    at.button[0].click().run()
    assert any(m.value == '`python`' for m in at.main.markdown)
    assert len(at.get('progress')) == 3


def test_single_question_without_tag(api_up):
    at = run()
    at.text_input[0].input('zzz').run()
    at.button[0].click().run()
    assert 'Aucun tag' in at.info[0].value


def test_single_question_api_down(api_down):
    at = run()
    at.text_input[0].input('Parse JSON in Python').run()
    at.button[0].click().run()
    assert 'injoignable' in at.main.error[0].value


def test_batch_keeps_order(api_up):
    at = run()
    at.text_area[0].input('Parse JSON in Python\n\n  LINQ group by  \n').run()
    at.button[1].click().run()
    df = at.dataframe[0].value
    assert list(df['titre']) == ['Parse JSON in Python', 'LINQ group by']
    assert list(df['tags']) == ['python', '']


def test_batch_empty(api_up):
    at = run()
    at.button[1].click().run()
    assert 'Aucun titre' in at.warning[0].value


def test_large_batch_is_split(api_up):
    titles = ['t%d' % i for i in range(streamlit_app.MAX_BATCH + 10)]
    with mock.patch.object(streamlit_app.requests, 'post', side_effect=fake_post) as post:
        preds = streamlit_app.predict_many(titles)
    assert post.call_count == 2
    assert [p['title'] for p in preds] == titles


def test_titles_from_csv():
    assert streamlit_app.titles_from_csv(b'id,title\n1,A\n2,\n3, B \n') == ['A', 'B']
    assert streamlit_app.titles_from_csv(b'question\nX\n') == ['X']
