"""DistilBERT multi-label tagger: model, training with checkpoints, export, inference.

Shared by the notebook (training) and the API (inference), so both use the same
architecture and the same saved weights.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

NAME = 'distilbert-base-uncased'
MAX_LEN = 32


class TagModel(nn.Module):
    """DistilBERT encoder plus a linear head on the [CLS] token, one logit per tag."""

    def __init__(self, n_tags, config=None):
        super().__init__()
        # config given: architecture only, the weights come from a saved model
        self.b = AutoModel.from_pretrained(NAME) if config is None else AutoModel.from_config(config)
        self.h = nn.Linear(self.b.config.dim, n_tags)

    def forward(self, i, a):
        return self.h(self.b(input_ids=i, attention_mask=a).last_hidden_state[:, 0])


def encode(tok, titles, max_len=MAX_LEN):
    e = tok(list(titles), padding='max_length', truncation=True, max_length=max_len, return_tensors='pt')
    return e['input_ids'], e['attention_mask']


def predict(model, I, A, dev, bs=128):
    """Probabilities (n_posts, n_tags), as float32 whatever the model dtype."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(I), bs):
            out.append(torch.sigmoid(model(I[i:i + bs].to(dev), A[i:i + bs].to(dev))).float().cpu().numpy())
    return np.vstack(out)


def _atomic_save(obj, path):
    # write then rename: an interrupted save (Colab disconnect) never corrupts the previous checkpoint
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(model, Itr, Atr, Ytr, Iva, Ava, val_score, ckpt_dir, dev,
          epochs=6, bs=32, lrs=(5e-5, 1e-3), pos_weight=None, resume=True):
    """Fine-tune `model`, saving checkpoints in `ckpt_dir` after every epoch.

    - last.pt: model, optimizer, scheduler, RNG state, epoch, history. With
      resume=True an interrupted run restarts from the next epoch.
    - best.pt: weights of the epoch with the best `val_score(probas_val)`.
    At the end, the model holds the best weights. Returns the history per epoch.
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    last_p, best_p = os.path.join(ckpt_dir, 'last.pt'), os.path.join(ckpt_dir, 'best.pt')
    opt = torch.optim.AdamW([{'params': model.b.parameters(), 'lr': lrs[0]},
                             {'params': model.h.parameters(), 'lr': lrs[1]}], weight_decay=0.01)
    steps = int(np.ceil(len(Itr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=list(lrs), total_steps=epochs * steps)
    pw = None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32).to(dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Yt = torch.tensor(Ytr, dtype=torch.float32)

    start, best_f, history = 0, -1.0, []
    if resume and os.path.exists(last_p):
        ck = torch.load(last_p, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        torch.set_rng_state(ck['rng'])
        start, best_f, history = ck['epoch'], ck['best_f1'], ck['history']
        print('reprise depuis %s : époque %d/%d, meilleur F1 val %.4f' % (last_p, start + 1, epochs, best_f))

    for ep in range(start, epochs):
        model.train()
        perm = torch.randperm(len(Itr))
        tl, t0 = 0.0, time.time()
        for i in range(0, len(Itr), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            l = lossf(model(Itr[b].to(dev), Atr[b].to(dev)), Yt[b].to(dev))
            l.backward()
            opt.step()
            sched.step()
            tl += l.item() * len(b)
        f = val_score(predict(model, Iva, Ava, dev))
        history.append({'epoch': ep + 1, 'loss': tl / len(Itr), 'val_f1_micro': f})
        print('epoch %d loss %.4f val F1micro %.4f (%.0fs)' % (ep + 1, tl / len(Itr), f, time.time() - t0))
        if f > best_f:
            best_f = f
            _atomic_save(model.state_dict(), best_p)
        _atomic_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                      'rng': torch.get_rng_state(), 'epoch': ep + 1, 'best_f1': best_f,
                      'history': history}, last_p)

    model.load_state_dict(torch.load(best_p, map_location=dev, weights_only=True))
    return history


def export(model, tok, tags, threshold, out_dir, dtype=torch.bfloat16):
    """Write a self-contained model directory, loadable offline by TagPredictor.

    Weights are stored in bfloat16 by default: half the size and memory of float32,
    with the same test scores (F1 micro 0.574 vs 0.572). That lets the API fit in
    the 512 MB of a free Render instance. int8 quantization was tried and dropped:
    F1 macro fell from 0.49 to 0.40.
    """
    os.makedirs(out_dir, exist_ok=True)
    torch.save({k: v.to(dtype) if v.is_floating_point() else v for k, v in model.state_dict().items()},
               os.path.join(out_dir, 'weights.pt'))
    model.b.config.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({'tags': list(tags), 'threshold': float(threshold), 'max_length': MAX_LEN}, f, indent=2)


class TagPredictor:
    """Loads an exported model directory and suggests tags for titles."""

    def __init__(self, model_dir, device='cpu'):
        with open(os.path.join(model_dir, 'metadata.json'), encoding='utf-8') as f:
            meta = json.load(f)
        self.tags, self.threshold, self.max_len = meta['tags'], meta['threshold'], meta['max_length']
        self.dev = device
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        # built on the meta device (no memory), then the saved tensors are used as is:
        # no float32 copy at startup, and the model keeps the dtype of the saved weights
        with torch.device('meta'):
            self.model = TagModel(len(self.tags), config=AutoConfig.from_pretrained(model_dir))
        self.model.load_state_dict(torch.load(os.path.join(model_dir, 'weights.pt'),
                                              map_location='cpu', weights_only=True), assign=True)
        # position_ids is not in the state dict (non-persistent buffer): rebuild it
        emb = self.model.b.embeddings
        emb.register_buffer('position_ids', torch.arange(emb.position_ids.shape[1]).expand((1, -1)),
                            persistent=False)
        left = [n for n, t in [*self.model.named_parameters(), *self.model.named_buffers()] if t.is_meta]
        assert not left, 'not loaded from weights.pt: %s' % left
        self.model.to(device).eval()

    def predict(self, titles, top_k=3):
        """One dict per title: tags above the threshold, and the top_k tags with their scores."""
        I, A = encode(self.tok, titles, self.max_len)
        S = predict(self.model, I, A, self.dev, bs=32)  # small chunks bound the memory peak
        out = []
        for s in S:
            order = np.argsort(-s)
            out.append({
                'tags': [self.tags[j] for j in order if s[j] >= self.threshold],
                'top': [{'tag': self.tags[j], 'score': round(float(s[j]), 4)} for j in order[:top_k]],
            })
        return out
