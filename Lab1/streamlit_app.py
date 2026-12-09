"""Streamlit front end for the tag suggestion API.

The page only talks to the API over HTTP: the model is loaded by the API, not here.
Run (from Lab1/, with the API already up):  streamlit run streamlit_app.py
API address: $API_URL, default http://127.0.0.1:8000 (not localhost: on Windows it tries IPv6
first, and uvicorn only listens on IPv4, which adds 2 s to every call).
"""
import io
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get('API_URL', 'http://127.0.0.1:8000').rstrip('/')
# Lots are sent in chunks of CHUNK titles (the API accepts up to 256). On a free Render
# instance, 32 titles take about 30 s: small chunks stay under the timeout and let the
# page show progress.
CHUNK = 32
TIMEOUT = 120

EXAMPLES = ['How to parse JSON in Python?', 'LINQ group by in C#', 'How to center a div with CSS?']


class ApiError(Exception):
    pass


def _post(path, payload):
    try:
        r = requests.post(API_URL + path, json=payload, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise ApiError("L'API est injoignable à %s (%s)." % (API_URL, type(e).__name__))
    if r.status_code == 422:
        raise ApiError('Requête refusée par l\'API : titre vide ou trop long (500 caractères maximum).')
    if r.status_code != 200:
        raise ApiError('Erreur de l\'API (HTTP %d).' % r.status_code)
    return r.json()


def api_ok():
    try:
        return requests.get(API_URL + '/health', timeout=5).status_code == 200
    except requests.RequestException:
        return False


def predict_one(title):
    return _post('/predict', {'title': title})


def predict_many(titles, on_progress=lambda done, total: None):
    preds = []
    for i in range(0, len(titles), CHUNK):
        preds += _post('/predict/batch', {'titles': titles[i:i + CHUNK]})['predictions']
        on_progress(len(preds), len(titles))
    return preds


def results_table(preds):
    rows = []
    for p in preds:
        row = {'titre': p['title'], 'tags': ', '.join(p['tags'])}
        for k, t in enumerate(p['top'], 1):
            row['top%d' % k] = t['tag']
            row['score%d' % k] = t['score']
        rows.append(row)
    return pd.DataFrame(rows)


def titles_from_csv(data):
    df = pd.read_csv(io.BytesIO(data))
    col = 'title' if 'title' in df.columns else df.columns[0]
    return [str(t).strip() for t in df[col].dropna() if str(t).strip()]


# ---------------------------------------------------------------- page

st.set_page_config(page_title='Tags Stack Overflow', page_icon='🏷️')

with st.sidebar:
    st.header('API')
    st.caption(API_URL)
    if api_ok():
        st.success('En ligne')
    else:
        st.error('Hors ligne. En local : lancer `uvicorn api:app --port 8000` depuis Lab1/. '
                 'Sur Render (plan gratuit), l\'API s\'endort après 15 min sans requête : '
                 'son réveil prend environ une minute, recharger ensuite la page.')
    st.caption('Modèle : DistilBERT fine-tuné sur les 50 tags les plus fréquents. '
               'Seuls les titres sont utilisés.')

st.title('Suggestion de tags Stack Overflow')

one_tab, batch_tab = st.tabs(['Une question', 'Lot de titres'])

with one_tab:
    title = st.text_input('Titre de la question', placeholder=EXAMPLES[0], max_chars=500)
    if st.button('Suggérer les tags', type='primary', disabled=not title.strip()):
        try:
            p = predict_one(title.strip())
        except ApiError as e:
            st.error(str(e))
        else:
            st.subheader('Tags suggérés')
            if p['tags']:
                st.markdown(' '.join('`%s`' % t for t in p['tags']))
            else:
                st.info('Aucun tag ne dépasse le seuil de décision. Voici les plus probables :')
            st.subheader('Top 3')
            for t in p['top']:
                st.progress(t['score'], text='%s : %.1f %%' % (t['tag'], 100 * t['score']))

with batch_tab:
    st.write('Un titre par ligne, ou un fichier CSV avec une colonne `title` (sinon la première colonne).')
    text = st.text_area('Titres', placeholder='\n'.join(EXAMPLES), height=150)
    upload = st.file_uploader('Fichier CSV', type='csv')
    if st.button('Suggérer pour le lot', type='primary'):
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
                preds = predict_many(titles, lambda done, total: bar.progress(
                    done / total, text='%d / %d titres traités' % (done, total)))
                bar.empty()
            except ApiError as e:
                st.error(str(e))
            else:
                df = results_table(preds)
                st.dataframe(df, hide_index=True, column_config={
                    'score%d' % k: st.column_config.ProgressColumn(
                        'score%d' % k, min_value=0.0, max_value=1.0, format='%.2f')
                    for k in (1, 2, 3)})
                st.download_button('Télécharger le CSV', df.to_csv(index=False).encode('utf-8'),
                                   file_name='tags_suggeres.csv', mime='text/csv')
