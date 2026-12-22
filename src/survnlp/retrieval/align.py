"""Learned query-caption alignment (our extension).

Operator queries are written in human annotation language, while the index
holds model-generated captions with a far smaller vocabulary (248 vs 1,699 word
types on the UCA test split). We learn an asymmetric dual linear projection
on top of frozen sentence features:

    q = normalize(Wq x_query),  d = normalize(Wd x_caption),  s(q, d) = q . d

trained with a symmetric InfoNCE loss on *training-split* pairs (human sentence,
generated captions of the same event window), with in-batch negatives. Captions
that are textually identical within a batch are treated as positives (multi-
positive InfoNCE) so duplicate generated captions are not pushed apart. Wq and
Wd start at the identity, so epoch 0 equals the unaligned cosine baseline;
early stopping uses MRR on the validation split.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .encoders import Encoder, l2n
from .metrics import ranks_from_scores, summarize


class AlignedEncoder:
    name = "aligned"

    def __init__(self, base: Encoder, dim_out: int | None = None, tau: float = 0.05, lr: float = 1e-3,
                 weight_decay: float = 1e-4, batch_size: int = 256, epochs: int = 40, patience: int = 5,
                 seed: int = 0):
        self.base = base
        self.dim_out, self.tau, self.lr, self.wd = dim_out, tau, lr, weight_decay
        self.bs, self.epochs, self.patience, self.seed = batch_size, epochs, patience, seed
        self.history: list[dict] = []

    def _feat(self, texts):
        X = self.base.encode(texts)
        return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)

    def fit(self, train_q, train_d, val_q, val_d, val_target):
        torch.manual_seed(self.seed)
        Xq, Xd = torch.from_numpy(self._feat(train_q)), torch.from_numpy(self._feat(train_d))
        Vq, Vd = torch.from_numpy(self._feat(val_q)), torch.from_numpy(self._feat(val_d))
        D = Xq.shape[1]
        out = self.dim_out or D
        Wq = torch.nn.Linear(D, out, bias=False)
        Wd = torch.nn.Linear(D, out, bias=False)
        with torch.no_grad():
            for W in (Wq, Wd):
                W.weight.zero_()
                W.weight[:, :].copy_(torch.eye(out, D))
        params = list(Wq.parameters()) + list(Wd.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.wd)
        doc_key = torch.tensor([hash(t) for t in train_d])
        n = len(Xq)

        def val_mrr():
            with torch.no_grad():
                S = (F.normalize(Wq(Vq), dim=1) @ F.normalize(Wd(Vd), dim=1).T).numpy()
            return summarize(ranks_from_scores(S, np.asarray(val_target)))["MRR"]

        best, best_state, bad = val_mrr(), None, 0
        self.history.append({"epoch": 0, "val_MRR": best})
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(1, self.epochs + 1):
            perm = torch.randperm(n, generator=g)
            tot = 0.0
            for i in range(0, n, self.bs):
                idx = perm[i:i + self.bs]
                q = F.normalize(Wq(Xq[idx]), dim=1)
                d = F.normalize(Wd(Xd[idx]), dim=1)
                logits = q @ d.T / self.tau
                pos = (doc_key[idx][:, None] == doc_key[idx][None, :]).float()
                loss_q = -(torch.logsumexp(logits.masked_fill(pos == 0, -1e9), 1) - torch.logsumexp(logits, 1)).mean()
                loss_d = -(torch.logsumexp(logits.T.masked_fill(pos.T == 0, -1e9), 1) - torch.logsumexp(logits.T, 1)).mean()
                loss = (loss_q + loss_d) / 2
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            m = val_mrr()
            self.history.append({"epoch": ep, "train_loss": round(tot / n, 4), "val_MRR": m})
            if m > best:
                best, bad = m, 0
                best_state = (copy.deepcopy(Wq.state_dict()), copy.deepcopy(Wd.state_dict()))
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state:
            Wq.load_state_dict(best_state[0])
            Wd.load_state_dict(best_state[1])
        self.Wq, self.Wd = Wq.eval(), Wd.eval()
        self.best_val_mrr = best
        return self

    def encode_queries(self, texts) -> np.ndarray:
        with torch.no_grad():
            return l2n(self.Wq(torch.from_numpy(self._feat(texts))).numpy())

    def encode_docs(self, texts) -> np.ndarray:
        with torch.no_grad():
            return l2n(self.Wd(torch.from_numpy(self._feat(texts))).numpy())
