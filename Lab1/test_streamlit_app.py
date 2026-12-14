"""Streamlit page tests with a fake API: no server and no model needed."""
from unittest import mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

import ink
import streamlit_app

APP = 'streamlit_app.py'


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


INFO = {'threshold': 0.4, 'uses_body': True, 'tags': ['python', 'json', 'java']}


def fake_pred(title):
    py = 0.9 if 'python' in title.lower() else 0.05
    return {'title': title, 'tags': ['python'] if py > 0.4 else [],
            'top': [{'tag': 'python', 'score': py}, {'tag': 'json', 'score': 0.3},
                    {'tag': 'java', 'score': 0.02}]}


def fake_post(url, json, timeout):
    if url.endswith('/predict/batch'):
        assert 1 <= len(json['titles']) <= streamlit_app.CHUNK
        return FakeResponse(200, {'predictions': [fake_pred(t) for t in json['titles']]})
    if url.endswith('/explain'):
        words = json['title'].split()
        return FakeResponse(200, {'words': words, 'tags': [
            {'tag': t, 'score': 0.9, 'weights': [0.8 if w.lower() == t else 0.0 for w in words]}
            for t in json['tags']]})
    return FakeResponse(200, fake_pred(json['title']))


@pytest.fixture
def api_up():
    with mock.patch('requests.get', return_value=FakeResponse(200, INFO)), \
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


def ask(at, title):
    at.text_input(key='title').input(title).run()
    at.button(key='suggest').click().run()
    assert not at.exception
    return at


def page_html(at):
    return '\n'.join(m.value for m in at.main.markdown)


def test_status_online(api_up):
    at = run()
    assert not at.exception
    assert at.sidebar.success[0].value == 'API en ligne'
    assert at.slider[0].value == 40  # starts at the model threshold


def test_status_offline(api_down):
    at = run()
    assert not at.exception
    assert 'hors ligne' in at.sidebar.error[0].value


def test_tags_below_the_threshold_are_hidden(api_up):
    at = ask(run(), 'Parse JSON in Python')
    assert '>python</span>' in page_html(at)
    assert '>json</span>' not in page_html(at)
    calls = api_up.call_count
    at.slider[0].set_value(30).run()  # json scores exactly 30 %
    assert '>json</span>' in page_html(at)
    at.slider[0].set_value(95).run()
    assert 'class="sticker"' not in page_html(at)
    assert 'Aucun tag au-dessus de 95 %' in at.info[0].value
    assert api_up.call_count == calls  # moving the slider never calls the model


def test_single_question_without_tag(api_up):
    at = ask(run(), 'zzz')
    assert 'Aucun tag' in at.info[0].value


def test_single_question_api_down(api_down):
    at = ask(run(), 'Parse JSON in Python')
    assert 'injoignable' in at.main.error[0].value


def test_random_question_shows_true_tags(api_up):
    at = run()
    at.button(key='random').click().run()
    q = next(q for q in streamlit_app.load_library() if q['title'] == at.text_input(key='title').value)
    assert 'sticker true' not in page_html(at)  # no spoiler before the prediction
    at.button(key='suggest').click().run()
    assert not at.exception
    assert page_html(at).count('class="sticker true"') == len(q['tags'])
    # once edited, it is no longer the library question
    ask(at, q['title'] + ' edited')
    assert 'class="sticker true"' not in page_html(at)


def test_explain(api_up):
    at = ask(run(), 'Parse JSON in Python')
    at.button(key='explain').click().run()
    assert not at.exception
    assert '+80 points' in page_html(at)


def test_history_reopens_a_question(api_up):
    at = ask(run(), 'Parse JSON in Python')
    at = ask(at, 'zzz')
    assert [at.button(key='history_%d' % k).label for k in (0, 1)] == ['zzz', 'Parse JSON in Python']
    calls = api_up.call_count
    at.button(key='history_1').click().run()
    assert not at.exception
    assert at.text_input(key='title').value == 'Parse JSON in Python'
    assert '>python</span>' in page_html(at)
    assert api_up.call_count == calls


def test_batch_keeps_order_and_shows_stats(api_up):
    at = run()
    at.text_area(key='titles').input('Parse JSON in Python\n\n  LINQ group by  \n').run()
    at.button(key='suggest_batch').click().run()
    assert not at.exception
    df = at.dataframe[0].value
    assert list(df['titre']) == ['Parse JSON in Python', 'LINQ group by']
    assert list(df['tags']) == ['python', '']
    assert [m.value for m in at.metric] == ['2', '0,5', '1']
    at.slider[0].set_value(30).run()
    assert list(at.dataframe[0].value['tags']) == ['python, json', 'json']


def test_batch_empty(api_up):
    at = run()
    at.button(key='suggest_batch').click().run()
    assert 'Aucun titre' in at.warning[0].value


def test_match_result():
    assert 'Victoire' in ink.match_result(2, 2) and 'lost' not in ink.match_result(2, 2)
    assert 'Match serré' in ink.match_result(1, 3) and '33 %' in ink.match_result(1, 3)
    assert 'Défaite' in ink.match_result(0, 1) and 'won' not in ink.match_result(0, 1)


def test_titles_are_escaped():
    assert '<script>' not in ink.highlighted(['<script>'], [0.5], '#EAFF3D')


def test_large_batch_is_split(api_up):
    titles = ['t%d' % i for i in range(2 * streamlit_app.CHUNK + 10)]
    with mock.patch.object(streamlit_app.requests, 'post', side_effect=fake_post) as post:
        preds = streamlit_app.predict_many(titles)
    assert post.call_count == 3
    assert [p['title'] for p in preds] == titles


def test_titles_from_csv():
    assert streamlit_app.titles_from_csv(b'id,title\n1,A\n2,\n3, B \n') == ['A', 'B']
    assert streamlit_app.titles_from_csv(b'question\nX\n') == ['X']
