"""Tag suggestion API, served by the fine-tuned DistilBERT.

Run:  uvicorn api:app --port 8000   (from Lab1/)
Model directory: $MODEL_DIR, default models/distilbert_tags (written by the notebook).
"""
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from tag_model import TagPredictor

MODEL_DIR = os.environ.get('MODEL_DIR', str(Path(__file__).parent / 'models' / 'distilbert_tags'))
MAX_BATCH = 256
MAX_WORDS = 40  # /explain runs the model once per title word

Title = Annotated[str, Field(min_length=1, max_length=500)]
Body = Annotated[str, Field(max_length=20_000)]


class Question(BaseModel):
    title: Title
    body: Body = ''


class ExplainRequest(Question):
    tags: list[str] = Field(min_length=1, max_length=10)


class Batch(BaseModel):
    titles: list[Title] = Field(min_length=1, max_length=MAX_BATCH)


class ScoredTag(BaseModel):
    tag: str
    score: float


class Prediction(BaseModel):
    title: str
    tags: list[str]
    top: list[ScoredTag]


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class TagWeights(BaseModel):
    tag: str
    score: float
    weights: list[float]  # one per word: score drop when the word is removed


class Explanation(BaseModel):
    words: list[str]
    tags: list[TagWeights]


class ModelInfo(BaseModel):
    threshold: float
    uses_body: bool
    tags: list[str]


@lru_cache
def get_predictor() -> TagPredictor:
    return TagPredictor(MODEL_DIR)


@asynccontextmanager
async def lifespan(app):
    get_predictor()  # load the model at startup, not on the first request
    yield


app = FastAPI(title='Stack Overflow tag suggestion', lifespan=lifespan)


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/info', response_model=ModelInfo)
def info(predictor: TagPredictor = Depends(get_predictor)):
    return {'threshold': predictor.threshold, 'uses_body': predictor.uses_body, 'tags': predictor.tags}


@app.post('/predict', response_model=Prediction)
def predict_one(q: Question, predictor: TagPredictor = Depends(get_predictor)):
    return {'title': q.title, **predictor.predict([q.title], [q.body])[0]}


@app.post('/predict/batch', response_model=BatchPrediction)
def predict_batch(b: Batch, predictor: TagPredictor = Depends(get_predictor)):
    preds = predictor.predict(b.titles)
    return {'predictions': [{'title': t, **p} for t, p in zip(b.titles, preds)]}


@app.post('/explain', response_model=Explanation)
def explain(q: ExplainRequest, predictor: TagPredictor = Depends(get_predictor)):
    unknown = [t for t in q.tags if t not in predictor.tags]
    if unknown:
        raise HTTPException(422, 'unknown tags: %s' % ', '.join(unknown))
    if len(q.title.split()) > MAX_WORDS:
        raise HTTPException(422, 'title longer than %d words' % MAX_WORDS)
    return predictor.explain(q.title, q.body, q.tags)
