"""Walk-forward training of CMAA for one refit block (docs/CMAA_DESIGN.md, "Training").

For a block of forecast days F with training rows T (all dated before the first day of F):
  phase 1  fit preprocessing and the OLS base on the earliest 80% of T, train the adapter on
           the OLS residuals, and score the latest 20% after every epoch; the best epoch
           count (0 allowed: no correction) and the holdout predictions are kept;
  phase 2  refit preprocessing and the base on all of T, retrain the adapter from the same
           initialisation for that many epochs, and forecast F.
Preprocessing (PCA of FinBERT CLS and of the Kronos states) only ever sees the rows it is
fitted on. Forecasts for F read only F's own inputs.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

from kronos_cmaa.cmaa.data import HAR_FEATS, Inputs
from kronos_cmaa.cmaa.model import CMAA


def pca(Z: np.ndarray, k: int):
    """Mean and whitening map (columns: top-k principal directions / sqrt(eigenvalue))."""
    Z = np.asarray(Z, dtype=np.float64)
    mu = Z.mean(0)
    C = np.cov(Z - mu, rowvar=False)
    ev, V = np.linalg.eigh(C)
    idx = np.argsort(ev)[::-1][:k]
    V, ev = V[:, idx], np.maximum(ev[idx], 1e-12)
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])  # fixed sign
    return mu.astype(np.float32), (V / np.sqrt(ev)).astype(np.float32)


@dataclass
class Prep:
    cls_mu: np.ndarray
    cls_W: np.ndarray
    k_mu: list
    k_W: list
    beta: np.ndarray
    s2: float


def fit_prep(inp: Inputs, fit: np.ndarray, cfg: dict) -> Prep:
    hl = np.concatenate([inp.win[p] for p in fit])
    cls_mu, cls_W = pca(inp.cls[hl], cfg["news"]["cls_pca"])
    K = inp.kron[fit]
    half = K.shape[1] // 2
    km, kw = zip(*(pca(K[:, s], cfg["kronos"]["pca"]) for s in (slice(0, half), slice(half, None))))
    A = np.column_stack([np.ones(len(fit)), inp.X[HAR_FEATS].to_numpy(float)[fit]])
    y = inp.X["y"].to_numpy(float)[fit]
    beta, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    s2 = float((y - A @ beta).var(ddof=rank))
    return Prep(cls_mu, cls_W, list(km), list(kw), beta, s2)


def base_mu(inp: Inputs, prep: Prep, pos: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(pos)), inp.X[HAR_FEATS].to_numpy(float)[pos]])
    return A @ prep.beta


def tensors(inp: Inputs, prep: Prep, pos: np.ndarray, src: np.ndarray | None = None):
    """Kronos queries [n, 2, k], headline tokens [n, L, f] and mask for rows `pos`.
    src: positions whose headlines to use instead (shuffled variant); default pos itself."""
    src = pos if src is None else src
    K = inp.kron[pos]
    half = K.shape[1] // 2
    kq = np.stack([(K[:, :half] - prep.k_mu[0]) @ prep.k_W[0], (K[:, half:] - prep.k_mu[1]) @ prep.k_W[1]], 1)
    lens = [len(inp.win[p]) for p in src]
    L = max(1, max(lens))
    f = prep.cls_W.shape[1] + inp.extra.shape[1]
    H = np.zeros((len(pos), L, f), dtype=np.float32)
    M = np.zeros((len(pos), L), dtype=bool)
    for i, p in enumerate(src):
        w = inp.win[p]
        if len(w):
            H[i, :len(w), :prep.cls_W.shape[1]] = (inp.cls[w].astype(np.float32) - prep.cls_mu) @ prep.cls_W
            H[i, :len(w), prep.cls_W.shape[1]:] = inp.extra[w]
            M[i, :len(w)] = True
    return torch.from_numpy(kq.astype(np.float32)), torch.from_numpy(H), torch.from_numpy(M)


def _predict(model, T, device, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(T[0]), bs):
            out.append(model(*(t[i:i + bs].to(device) for t in T)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _epoch(model, opt, T, r, gen, batch, hl_drop, device):
    model.train()
    n = len(r)
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, batch):
        b = perm[i:i + batch]
        kq, h, m = (t[b].to(device) for t in T)
        if hl_drop > 0:
            keep = torch.rand(m.shape, generator=gen) >= hl_drop
            m = m & keep.to(device)
        loss = torch.mean((model(kq, h, m) - r[b].to(device)) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()


def _new(cfg, variant, kdim, fdim, seed, device):
    torch.manual_seed(seed)
    mc = cfg["model"]
    model = CMAA(kdim, fdim, mc["width"], mc["heads"], mc["dropout"], mc["head_hidden"], variant,
                 mc["zero_init_head"]).to(device)
    tc = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    return model, opt, torch.Generator().manual_seed(seed)


def shuffle_src(fit: np.ndarray, other: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffled news: training rows get a permutation of the training rows' windows; other rows
    (holdout or forecast days) get the window of a random training row."""
    rng = np.random.default_rng(10_000 + seed)
    return rng.permutation(fit), rng.choice(fit, size=len(other))


def fit_block(inp: Inputs, train_pos: np.ndarray, fc_pos: np.ndarray, cfg: dict, variants: list[str],
              seeds: list[int], device: str = "cpu", max_epochs: int | None = None) -> dict:
    """Returns base forecasts (log mean, s2) and, per (variant, seed), the forecast log means,
    the holdout log predictions and the chosen epoch count."""
    tc = cfg["train"]
    max_epochs = tc["max_epochs"] if max_epochs is None else max_epochs
    n_ho = max(1, math.ceil(tc["holdout_frac"] * len(train_pos)))
    tr1, ho = train_pos[:-n_ho], train_pos[-n_ho:]
    y = inp.X["y"].to_numpy(float)

    p1, p2 = fit_prep(inp, tr1, cfg), fit_prep(inp, train_pos, cfg)
    b1_tr, b1_ho = base_mu(inp, p1, tr1), base_mu(inp, p1, ho)
    b2_tr, b2_fc = base_mu(inp, p2, train_pos), base_mu(inp, p2, fc_pos)
    out = {"base_fc": b2_fc, "base_s2": p2.s2, "base_ho": b1_ho, "ho_pos": ho, "fc_pos": fc_pos, "runs": {}}
    r1 = torch.tensor(y[tr1] - b1_tr, dtype=torch.float32)
    r2 = torch.tensor(y[train_pos] - b2_tr, dtype=torch.float32)

    cache = {}
    for v in variants:
        for s in seeds:
            if v == "cmaa_shuffled":
                s1, s1o = shuffle_src(tr1, ho, s)
                s2_, s2o = shuffle_src(train_pos, fc_pos, s)
                T1, T1h = tensors(inp, p1, tr1, s1), tensors(inp, p1, ho, s1o)
                T2, T2f = tensors(inp, p2, train_pos, s2_), tensors(inp, p2, fc_pos, s2o)
            else:
                if "plain" not in cache:
                    cache["plain"] = (tensors(inp, p1, tr1), tensors(inp, p1, ho),
                                      tensors(inp, p2, train_pos), tensors(inp, p2, fc_pos))
                T1, T1h, T2, T2f = cache["plain"]
            kdim, fdim = T1[0].shape[2], T1[1].shape[2]
            hl = tc["headline_dropout"]

            # phase 1: choose the number of epochs on the holdout
            model, opt, gen = _new(cfg, v, kdim, fdim, s, device)
            best_loss = np.mean((y[ho] - b1_ho) ** 2)
            best_ep, best_c, since = 0, np.zeros(len(ho)), 0
            for ep in range(1, max_epochs + 1):
                _epoch(model, opt, T1, r1, gen, tc["batch"], hl, device)
                c = _predict(model, T1h, device)
                loss = np.mean((y[ho] - b1_ho - c) ** 2)
                if loss < best_loss:
                    best_loss, best_ep, best_c, since = loss, ep, c, 0
                else:
                    since += 1
                    if since >= tc["patience"]:
                        break
            # phase 2: retrain on everything for best_ep epochs
            model, opt, gen = _new(cfg, v, kdim, fdim, s, device)
            for _ in range(best_ep):
                _epoch(model, opt, T2, r2, gen, tc["batch"], hl, device)
            c_fc = _predict(model, T2f, device) if best_ep > 0 else np.zeros(len(fc_pos))
            out["runs"][(v, s)] = {"fc": b2_fc + c_fc, "ho": b1_ho + best_c, "epochs": best_ep}
    return out


def blocks(dates_pos: np.ndarray, every: int) -> list[np.ndarray]:
    return [dates_pos[i:i + every] for i in range(0, len(dates_pos), every)]


def training_rows(inp: Inputs, before_pos: int, start_pos: int, min_train: int) -> np.ndarray:
    X = inp.X
    ok = X["ok"].to_numpy() & X[HAR_FEATS + ["y"]].notna().all(axis=1).to_numpy() & ~np.isnan(inp.kron).any(axis=1)
    pos = np.arange(start_pos, before_pos)
    pos = pos[ok[start_pos:before_pos]]
    if len(pos) < min_train:
        raise ValueError(f"only {len(pos)} training rows")
    return pos


def level(mu: np.ndarray, y_ho: np.ndarray, pred_ho: np.ndarray) -> np.ndarray:
    """exp(mu + s2/2) with s2 the mean squared holdout residual."""
    return np.exp(mu + np.mean((y_ho - pred_ho) ** 2) / 2)


def copy_cfg(cfg: dict, **train) -> dict:
    c = copy.deepcopy(cfg)
    c["train"].update(train)
    return c
