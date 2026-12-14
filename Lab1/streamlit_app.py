"""Streamlit front end for the tag suggestion API.

The page only talks to the API over HTTP: the model is loaded by the API, not here.
Run (from Lab1/, with the API already up):  streamlit run streamlit_app.py
API address: $API_URL, default http://127.0.0.1:8000 (not localhost: on Windows it tries IPv6
first, and uvicorn only listens on IPv4, which adds 2 s to every call).
"""
import io
import json
import os
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import ink

API_URL = os.environ.get('API_URL', 'http://127.0.0.1:8000').rstrip('/')
# Lots are sent in chunks of CHUNK titles (the API accepts up to 256). On a free Render
# instance, 32 titles take about 30 s: small chunks stay under the timeout and let the
# page show progress.
CHUNK = 32
TIMEOUT = 120
EXPLAIN_TIMEOUT = 300  # one prediction per title word: over a minute on Render with a long title and a body
MAX_HISTORY = 15
LIBRARY = Path(__file__).parent / 'question_library.json'

EXAMPLES = ['How to parse JSON in Python?', 'LINQ group by in C#', 'How to center a div with CSS?']


class ApiError(Exception):
    pass


def _post(path, payload, timeout=TIMEOUT):
    try:
        r = requests.post(API_URL + path, json=payload, timeout=timeout)
    except requests.RequestException as e:
        raise ApiError("L'API est injoignable à %s (%s)." % (API_URL, type(e).__name__))
    if r.status_code == 422:
        raise ApiError('Requête refusée par l\'API : titre vide, ou texte trop long.')
    if r.status_code != 200:
        raise ApiError('Erreur de l\'API (HTTP %d).' % r.status_code)
    return r.json()


def api_info():
    """Model description (threshold, uses_body, tags), or None if the API is unreachable."""
    try:
        r = requests.get(API_URL + '/info', timeout=5)
        return r.json() if r.status_code == 200 else None
    except requests.RequestException:
        return None


def predict_one(title, body=''):
    return _post('/predict', {'title': title, 'body': body})


def explain(title, body, tags):
    return _post('/explain', {'title': title, 'body': body, 'tags': tags}, timeout=EXPLAIN_TIMEOUT)


def predict_many(titles, on_progress=lambda done, total: None):
    preds = []
    for i in range(0, len(titles), CHUNK):
        preds += _post('/predict/batch', {'titles': titles[i:i + CHUNK]})['predictions']
        on_progress(len(preds), len(titles))
    return preds


def above(pred, threshold):
    """The (tag, score) pairs the page may show: score at or above the display threshold."""
    return [(t['tag'], t['score']) for t in pred['top'] if t['score'] >= threshold]


def results_table(preds, threshold):
    return pd.DataFrame([{'titre': p['title'],
                          'tags': ', '.join(t for t, _ in above(p, threshold)),
                          'scores': ', '.join('%.0f %%' % (100 * s) for _, s in above(p, threshold))}
                         for p in preds])


@st.cache_data
def load_library():
    return json.loads(LIBRARY.read_text(encoding='utf-8'))


def titles_from_csv(data):
    df = pd.read_csv(io.BytesIO(data))
    col = 'title' if 'title' in df.columns else df.columns[0]
    return [str(t).strip() for t in df[col].dropna() if str(t).strip()]


# ---------------------------------------------------------------- page

st.set_page_config(page_title='Tags Stack Overflow', page_icon='🏷️')
state = st.session_state
if 'team' not in state:
    state.team = random.randrange(len(ink.TEAMS))
    state.history = []    # latest first: {'title', 'body', 'pred', 'source'}
    state.result = None   # the history entry on screen
    state.batch = None
    state.source = None   # library question the fields were filled with
team_name, ink_a, ink_b = ink.TEAMS[state.team]


def show(html):
    st.markdown(html, unsafe_allow_html=True)


def draw_question():
    q = random.choice(load_library())
    state.title, state.body, state.source, state.result = q['title'], q['body'], q, None


def reopen(entry):
    state.title, state.body = entry['title'], entry['body']
    state.source, state.result = entry['source'], entry


show(ink.css(ink_a, ink_b, seed=10 * state.team))
info = api_info()
uses_body = bool(info and info['uses_body'])

with st.sidebar:
    if info:
        st.success('API en ligne')
        st.caption('Le modèle connaît %d tags.' % len(info['tags']))
    else:
        st.error('API hors ligne. En local : lancer `uvicorn api:app --port 8000` depuis Lab1/. '
                 'Sur Render (plan gratuit), l\'API s\'endort après 15 min sans requête : '
                 'son réveil prend environ une minute, recharger ensuite la page.')
    history_box = st.container()  # filled at the end, once this run's prediction is known
    st.caption('Encres de la session : %s' % team_name)

show(ink.hero(ink_a, ink_b, 'Suggestion de tags', 'Une question Stack Overflow en anglais, '
              'et le modèle l\'éclabousse de ses tags.', seed=10 * state.team))

# The model is already loaded when the slider is first drawn, or the API is down
default = round(100 * info['threshold']) if info else 40
threshold = st.slider('Seuil d\'affichage', 10, 95, min(max(default, 10), 95), format='%d %%',
                      help='Les tags dont le score est inférieur à ce seuil sont masqués. '
                           'Au départ : le seuil choisi pour le modèle.') / 100
NO_TAG = 'Aucun tag au-dessus de %.0f %%.' % (100 * threshold)

one_tab, batch_tab = st.tabs(['Une question', 'Lot de titres'])

with one_tab:
    st.button('Question au hasard', on_click=draw_question, key='random')
    title = st.text_input('Titre de la question', placeholder=EXAMPLES[0], max_chars=500, key='title')
    body = st.text_area('Corps de la question (facultatif)', height=140, max_chars=20_000, key='body',
                        help='Le modèle lit surtout le début du texte.') if uses_body else ''
    if st.button('Suggérer les tags', type='primary', disabled=not title.strip(), key='suggest'):
        try:
            with st.spinner('Prédiction…'):
                pred = predict_one(title.strip(), body.strip())
        except ApiError as e:
            state.result = None
            st.error(str(e))
        else:
            src = state.source
            # the true tags only hold for the library question as it was drawn
            if src and (src['title'].strip() != title.strip() or (uses_body and src['body'].strip() != body.strip())):
                src = None
            state.result = {'title': title.strip(), 'body': body.strip(), 'pred': pred, 'source': src}
            state.history = ([state.result] + state.history)[:MAX_HISTORY]

    res = state.result
    if res:
        kept = above(res['pred'], threshold)
        show(ink.heading('Tags suggérés'))
        if res['title'] != title.strip() or (uses_body and res['body'] != body.strip()):
            st.caption('Résultat pour : %s' % res['title'])
        if kept:
            show(ink.stickers([t for t, _ in kept]))
            show(ink.gauges([(t, s, '%.0f %%' % (100 * s)) for t, s in kept]))
        else:
            st.info(NO_TAG)
        if res['source']:
            truth = res['source']['tags']
            show(ink.match_result(len(set(truth) & {t for t, _ in kept}), len(truth)))
            show(ink.heading('Vrais tags'))
            show(ink.stickers(res['source']['tags'], true=True))
            st.caption('[Question d\'origine sur Stack Overflow](https://stackoverflow.com/q/%d), '
                       'sous licence CC BY-SA. Tags choisis par son auteur.' % res['source']['post_id'])
        if kept:
            if st.button('Expliquer ces tags', key='explain'):
                try:
                    with st.spinner('Le modèle relit la question en retirant chaque mot du titre, jusqu\'à une minute ou plus…'):
                        res['why'] = explain(res['title'], res['body'], [t for t, _ in kept])
                except ApiError as e:
                    st.error(str(e))
            why = res.get('why')
            if why:
                shown = {t for t, _ in kept}
                st.caption('Plus un mot est encré, plus le score du tag baisse quand on le retire du titre.')
                for t in why['tags']:
                    if t['tag'] in shown:
                        st.markdown('**%s**' % t['tag'])
                        show(ink.highlighted(why['words'], t['weights'], ink_a))
                        if max(t['weights']) < 0.01:
                            st.caption('Aucun mot du titre n\'est décisif à lui seul.')

with batch_tab:
    st.write('Un titre par ligne, ou un fichier CSV avec une colonne `title` (sinon la première colonne).')
    text = st.text_area('Titres', placeholder='\n'.join(EXAMPLES), height=150, key='titles')
    upload = st.file_uploader('Fichier CSV', type='csv')
    if st.button('Suggérer pour le lot', type='primary', key='suggest_batch'):
        state.batch = None
        titles = [t.strip() for t in text.splitlines() if t.strip()]
        if upload is not None:
            try:
                titles += titles_from_csv(upload.getvalue())
            except Exception as e:  # malformed CSV: report it instead of crashing the page
                st.error('CSV illisible : %s' % e)
                titles = []
        if not titles:
            st.warning('Aucun titre à traiter.')
        else:
            try:
                bar = st.progress(0.0, text='Prédiction de %d titre(s)…' % len(titles))
                state.batch = predict_many(titles, lambda done, total: bar.progress(
                    done / total, text='%d / %d titres traités' % (done, total)))
                bar.empty()
            except ApiError as e:
                st.error(str(e))

    if state.batch:
        df = results_table(state.batch, threshold)
        counts = Counter(t for p in state.batch for t, _ in above(p, threshold))
        c1, c2, c3 = st.columns(3)
        c1.metric('Titres', len(df))
        c2.metric('Tags par titre', ('%.1f' % (sum(counts.values()) / len(df))).replace('.', ','))
        c3.metric('Titres sans tag', int((df.tags == '').sum()))
        if counts:
            top = counts.most_common(10)
            show(ink.heading('Tags les plus fréquents du lot'))
            show(ink.gauges([(t, n / top[0][1], str(n)) for t, n in top]))
            if len(counts) > len(top):
                st.caption('%d autres tags dans le tableau.' % (len(counts) - len(top)))
        else:
            st.info(NO_TAG)
        st.dataframe(df, hide_index=True)
        st.download_button('Télécharger le CSV', df.to_csv(index=False).encode('utf-8'),
                           file_name='tags_suggeres.csv', mime='text/csv')

with history_box:
    if state.history:
        st.subheader('Historique')
        for k, entry in enumerate(state.history):
            st.button(entry['title'] if len(entry['title']) < 60 else entry['title'][:57] + '…',
                      key='history_%d' % k, on_click=reopen, args=(entry,), width='stretch',
                      help=', '.join(t for t, _ in above(entry['pred'], threshold)) or NO_TAG)
