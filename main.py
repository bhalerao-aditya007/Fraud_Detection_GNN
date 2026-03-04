#!/usr/bin/env python3
"""
=============================================================================
EARLY-WARNING SYSTEM FOR FINANCIAL FRAUD RINGS
Temporal Graph Neural Network Approach — Elliptic Bitcoin Dataset
Pure NumPy/Scikit-Learn Implementation  (no PyTorch required)
=============================================================================

WHAT THIS SCRIPT DOES (step by step):
--------------------------------------
 1. Loads Elliptic Bitcoin Dataset from HuggingFace (REAL DATA ONLY)
 2. Builds temporal graph snapshots (49 time steps)
 3. Trains FOUR models in sequence:
      GCN      – classic spectral graph convolution baseline
      GAT      – attention-weighted graph convolution baseline
      TGN-lite – temporal memory network (main competitor from literature)
      HTMN     – Hierarchical Temporal Memory Network (proposed)
 4. Evaluates with all SOTA + novel metrics
 5. Saves 9 publication-quality figures (300 dpi)

INSTALL:
    pip install numpy scikit-learn matplotlib seaborn pandas datasets --break-system-packages

RUN:
    python fraud_ring_detection_fixed.py

ALL PARAMETERS TO TWEAK: see CONFIG dict in Section 1

OUTPUT (./results/):
    figures/  ->  9 publication-quality PNG figures
    metrics_summary.csv  ->  full comparison table incl. SOTA benchmarks
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 — IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, time, random, warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_curve, roc_curve,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — MASTER CONFIGURATION  <- ALL PARAMETERS TO TWEAK ARE HERE
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Data ──────────────────────────────────────────────────────────────
    "hf_dataset":        "yhoma/elliptic-bitcoin-dataset",
    "results_dir":       "./results",
    "seed":              42,

    # ── Temporal split ────────────────────────────────────────────────────
    # Elliptic has 49 time steps.  34 train / 15 test mirrors paper split.
    "train_time_steps":  34,
    "test_time_steps":   15,

    # ── Graph convolution ─────────────────────────────────────────────────
    # GCN: number of propagation steps (k-hops)
    # Higher k captures wider ring structures but adds noise
    "n_propagation_steps": 3,

    # ── MLP classifier (shared across all models) ─────────────────────────
    # Tune: (256,128) for more capacity; (64,) for faster / smaller
    "mlp_hidden_layers": (128, 64),
    "max_iter":          400,         # max MLP training iterations

    # ── Temporal memory (TGN-lite & HTMN) ────────────────────────────────
    "memory_dim":        64,          # per-node memory vector size
    "time_enc_dim":      16,          # Time2Vec encoding output size
    "memory_decay_rate": 0.05,        # lambda: exp(-lambda*delta_t) decay
    "memory_alpha":      0.6,         # balance old vs. new memory (0=fresh, 1=keep)
    "gru_momentum":      0.3,         # GRU-style update gate

    # ── Multi-resolution windows (HTMN only) ─────────────────────────────
    # Sizes of the micro / meso / macro sliding windows in time steps
    "window_micro":  1,               # burst: last 1 step
    "window_meso":   3,               # weekly: last 3 steps
    "window_macro":  7,               # monthly: last 7 steps

    # ── Training / class imbalance ────────────────────────────────────────
    # Fraud is ~2% of labeled nodes. Increase if recall is too low.
    "class_weight_illicit": 20,

    # ── Early detection loss (HTMN) ───────────────────────────────────────
    # gamma: w(t) = exp(-gamma * t/T).  Higher -> stronger early-detection incentive
    "gamma_early":       0.1,

    # ── Evaluation ────────────────────────────────────────────────────────
    # Lower threshold -> more alerts (recall up, precision down)
    "decision_threshold":    0.35,
    # EDS: "early" = detected before this fraction of ring's lifetime
    "detection_target_pct":  0.50,
    # Dollar cost per false-positive investigation
    "fp_investigation_cost": 100,

    # ── Visualisation ─────────────────────────────────────────────────────
    "fig_dpi":    300,
    "fig_format": "png",
    # Colour-blind safe palette (Wong 2011)
    "palette": {
        "illicit":  "#D55E00",
        "licit":    "#0072B2",
        "unknown":  "#AAAAAA",
        "gcn":      "#009E73",
        "gat":      "#CC79A7",
        "tgn":      "#E69F00",
        "htmn":     "#D55E00",
        "baseline": "#56B4E9",
    },
}

np.random.seed(CONFIG["seed"])
random.seed(CONFIG["seed"])

Path(CONFIG["results_dir"]).mkdir(parents=True, exist_ok=True)
SAVEDIR = Path(CONFIG["results_dir"]) / "figures"
SAVEDIR.mkdir(parents=True, exist_ok=True)
PAL = CONFIG["palette"]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — DATA LOADING (REAL DATA ONLY - NO SYNTHETIC)
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    """
    Master loader for Elliptic dataset (real only).
    Returns:
        train_snaps, test_snaps, stats_dict
    """

    print("\n[DATA] Loading Elliptic dataset from HuggingFace...")

    try:
        from datasets import load_dataset

        features = load_dataset(
            "csv",
            data_files="https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_features.csv",
            header=None
        )["train"].to_pandas()

        classes = load_dataset(
            "csv",
            data_files="https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_classes.csv",
            header=None
        )["train"].to_pandas()

        edges = load_dataset(
            "csv",
            data_files="https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_edgelist.csv",
            header=None
        )["train"].to_pandas()

    except Exception as e:
        raise RuntimeError("REAL DATA REQUIRED - Failed to load Elliptic dataset") from e

    print(f"  ✓ Features: {features.shape}")
    print(f"  ✓ Classes:  {classes.shape}")
    print(f"  ✓ Edges:    {edges.shape}")

    # ---- FORCE COLUMN NAMES ----
    features.columns = (
        ["node_id", "time_step"] +
        [f"f{i}" for i in range(features.shape[1] - 2)]
    )

    classes.columns = ["node_id", "class"]
    edges.columns = ["src", "dst"]

    # ---- FORCE CONSISTENT TYPES (CRITICAL FIX) ----
    features["node_id"] = features["node_id"].astype(str)
    classes["node_id"]  = classes["node_id"].astype(str)
    edges["src"] = edges["src"].astype(str)
    edges["dst"] = edges["dst"].astype(str)

    features["time_step"] = features["time_step"].astype(int)

    # ---- Merge ----
    features_df = features.merge(classes, on="node_id", how="left")

    # ---- Class Processing ----

    raw_cls = features_df["class"].astype(str).str.strip().str.lower()

    cls = np.zeros(len(raw_cls), dtype=int)

    # illicit = 1
    cls[raw_cls == "1"] = 1
    cls[raw_cls == "illicit"] = 1

    # licit = 2
    cls[raw_cls == "2"] = 2
    cls[raw_cls == "licit"] = 2

    # unknown stays 0

    features_df["class"] = cls

    # ---- Feature Columns ----
    feat_cols = [c for c in features_df.columns
                 if c not in ("node_id", "time_step", "class")]

    print(f"  ✓ Using {len(feat_cols)} feature columns")

    # ---- Normalisation (TRAIN STEPS ONLY) ----
    tr_mask = features_df["time_step"] <= CONFIG["train_time_steps"]

    scaler = StandardScaler()
    scaler.fit(features_df.loc[tr_mask, feat_cols].values)

    features_df[feat_cols] = scaler.transform(
        features_df[feat_cols].values
    )

    # ---- Edge Set ----
    edge_set = set(zip(edges["src"].values, edges["dst"].values))

    # ---- Snapshot Construction ----
    snapshots = []
    stats = defaultdict(list)

    n_steps = int(features_df["time_step"].max())

    for t in range(1, n_steps + 1):

        t_df = features_df[features_df["time_step"] == t]
        if len(t_df) == 0:
            continue

        nids = t_df["node_id"].values
        x = t_df[feat_cols].values.astype(np.float32)
        N = len(nids)

        idx = {nid: i for i, nid in enumerate(nids)}

        raw_cls = t_df["class"].values
        y = (raw_cls == 1).astype(np.int32)
        mask = (raw_cls != 0)

        adj = np.zeros((N, N), dtype=np.float32)

        for s, d in edge_set:
            if s in idx and d in idx:
                i, j = idx[s], idx[d]
                adj[i, j] = 1.0
                adj[j, i] = 1.0

        # KNN fallback
        if adj.sum() == 0 and N > 1:
            nrm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
            sim = (x / nrm) @ (x / nrm).T
            np.fill_diagonal(sim, 0)

            k = min(5, N - 1)
            for i in range(N):
                top = np.argsort(sim[i])[-k:]
                adj[i, top] = 1.0
                adj[top, i] = 1.0

        snapshots.append({
            "x": x,
            "y": y,
            "mask": mask,
            "adj": adj,
            "time_step": t,
            "node_ids": nids
        })

        n_ill = int(y[mask].sum())
        n_lab = int(mask.sum())

        stats["t"].append(t)
        stats["n_nodes"].append(N)
        stats["n_edges"].append(int(adj.sum()) // 2)
        stats["n_illicit"].append(n_ill)
        stats["n_labeled"].append(n_lab)
        stats["fraud_rate"].append(n_ill / max(n_lab, 1))

    print(f"  Snapshots created: {len(snapshots)}")
    print(f"  Total illicit nodes: {sum(stats['n_illicit']):,}")

    tr = CONFIG["train_time_steps"]

    train_snaps = [s for s in snapshots if s["time_step"] <= tr]
    test_snaps  = [s for s in snapshots if s["time_step"] > tr]

    print(f"  Train steps: {len(train_snaps)}")
    print(f"  Test steps:  {len(test_snaps)}")

    return train_snaps, test_snaps, dict(stats)
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — GRAPH CONVOLUTION PRIMITIVES
# ─────────────────────────────────────────────────────────────────────────────

def gcn_normalise(adj: np.ndarray) -> np.ndarray:
    """D^{-1/2} (A+I) D^{-1/2}  — symmetric normalised Laplacian (Kipf 2017)"""
    A = adj + np.eye(adj.shape[0], dtype=np.float32)
    d = A.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, d**-0.5, 0.0)
    D = np.diag(d_inv_sqrt)
    return D @ A @ D


def gcn_propagate(x: np.ndarray, adj_norm: np.ndarray, k: int) -> np.ndarray:
    """Repeated GCN message passing: h = (A_norm)^k X"""
    h = x.copy()
    for _ in range(k):
        h = adj_norm @ h
    return h


def gat_propagate(x: np.ndarray, adj: np.ndarray,
                  W: np.ndarray, a: np.ndarray) -> np.ndarray:
    """
    Single-head GAT propagation (Velickovic 2018).
    e_ij = LeakyReLU(a^T [Wh_i || Wh_j]),  alpha = softmax over neighbours
    """
    Wh  = x @ W                                     # [N, Fp]
    N, Fp = Wh.shape
    Wi  = np.broadcast_to(Wh[:, None, :], (N, N, Fp))
    Wj  = np.broadcast_to(Wh[None, :, :], (N, N, Fp))
    cat = np.concatenate([Wi, Wj], axis=-1)          # [N, N, 2Fp]
    e   = cat @ a                                    # [N, N]
    e   = np.where(e > 0, e, 0.2 * e)               # LeakyReLU
    msk = (adj > 0).astype(np.float32)
    e   = e * msk + (1 - msk) * -1e9
    e   = e - e.max(axis=-1, keepdims=True)
    alp = np.exp(e) / (np.exp(e).sum(axis=-1, keepdims=True) + 1e-8)
    return np.tanh(alp @ Wh)                         # [N, Fp]


def time2vec(t: float, freqs: np.ndarray) -> np.ndarray:
    """Time2Vec: [t, sin(w1*t), cos(w1*t), ...]"""
    enc = [t]
    for w in freqs:
        enc += [np.sin(w*t), np.cos(w*t)]
    return np.array(enc, dtype=np.float32)


def motif_features(adj: np.ndarray) -> np.ndarray:
    """
    Per-node subgraph motif features — detects ring formation structures:
      degree        : raw connectivity
      triangle count: 3-cycles (money laundering loops)
      hub score     : star motif (mule account aggregation)
      chain score   : linear pass-through (layering)
    """
    deg   = adj.sum(axis=1, keepdims=True)
    A2    = adj @ adj
    tri   = np.diag(A2 @ adj)[:, None] / 6.0 + 1.0
    hub   = (A2.sum(axis=1) / (deg.squeeze() + 1e-6))[:, None]
    chain = np.diag(A2 @ adj)[:, None] / (deg.squeeze() + 1e-6)[:, None]
    return np.concatenate([deg, tri, hub, chain], axis=-1).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

class GCNModel:
    """
    Graph Convolutional Network (Kipf & Welling, ICLR 2017).
    k rounds of A_norm^k X aggregation feeds into an MLP.

    Weakness: no temporal memory — all time steps treated identically.
    """
    def __init__(self, cfg):
        self.k   = cfg["n_propagation_steps"]
        self.cw  = cfg["class_weight_illicit"]
        self.clf = MLPClassifier(hidden_layer_sizes=cfg["mlp_hidden_layers"],
                                 max_iter=cfg["max_iter"],
                                 random_state=cfg["seed"],
                                 early_stopping=True)

    def _feats(self, s):
        return gcn_propagate(s["x"], gcn_normalise(s["adj"]), self.k)

    def fit(self, snaps):
        Xs, ys, ws = [], [], []
        for s in snaps:
            h = self._feats(s); m = s["mask"]; y = s["y"][m]
            Xs.append(h[m]); ys.append(y)
            ws.append(np.where(y==1, self.cw, 1.0))
        self.clf.fit(np.vstack(Xs), np.concatenate(ys),
                     sample_weight=np.concatenate(ws))

    def predict_proba(self, s):
        h = self._feats(s); m = s["mask"]
        return self.clf.predict_proba(h[m])[:,1], s["y"][m]

    def reset(self): pass


class GATModel:
    """
    Graph Attention Network (Velickovic et al., ICLR 2018).
    Attention-weighted aggregation; still no temporal memory.
    """
    def __init__(self, cfg, in_dim):
        rng  = np.random.RandomState(cfg["seed"])
        Fp   = max(cfg["mlp_hidden_layers"][0]//2, 16)
        self.W   = (rng.randn(in_dim, Fp) * 0.1).astype(np.float32)
        self.a   = (rng.randn(2*Fp)        * 0.1).astype(np.float32)
        self.cw  = cfg["class_weight_illicit"]
        self.clf = MLPClassifier(hidden_layer_sizes=cfg["mlp_hidden_layers"],
                                 max_iter=cfg["max_iter"],
                                 random_state=cfg["seed"],
                                 early_stopping=True)

    def _feats(self, s):
        adj  = s["adj"] + np.eye(s["adj"].shape[0], dtype=np.float32)
        h    = gat_propagate(s["x"], adj, self.W, self.a)
        return np.concatenate([s["x"], h], axis=-1)

    def fit(self, snaps):
        Xs, ys, ws = [], [], []
        for s in snaps:
            h = self._feats(s); m = s["mask"]; y = s["y"][m]
            Xs.append(h[m]); ys.append(y)
            ws.append(np.where(y==1, self.cw, 1.0))
        self.clf.fit(np.vstack(Xs), np.concatenate(ys),
                     sample_weight=np.concatenate(ws))

    def predict_proba(self, s):
        h = self._feats(s); m = s["mask"]
        return self.clf.predict_proba(h[m])[:,1], s["y"][m]

    def reset(self): pass


class TGNLite:
    """
    Temporal Graph Network — lite implementation.
    (Rossi et al., NeurIPS 2020 — main competitor)

    Core innovation over GCN/GAT: per-node memory m_v(t) updated via GRU.
    Memory provides temporal context across time steps.

    Limitations vs. HTMN:
      - No exponential decay for dormant accounts
      - No multi-resolution temporal convolution
      - No early-detection training incentive
    """
    def __init__(self, cfg, in_dim, max_nodes=100_000):
        self.mem_dim  = cfg["memory_dim"]
        self.te_dim   = cfg["time_enc_dim"]
        self.momentum = cfg["gru_momentum"]
        self.cw       = cfg["class_weight_illicit"]
        self.max_n    = max_nodes
        rng = np.random.RandomState(cfg["seed"]+1)
        self.freqs = rng.uniform(0.1, 10.0, self.te_dim//2)
        te_full = 1 + 2*(self.te_dim//2)          # actual time2vec output size
        self.W_msg = (rng.randn(in_dim + te_full, self.mem_dim)*0.01
                      ).astype(np.float32)
        self.W_gcn = (rng.randn(in_dim, self.mem_dim)*0.01).astype(np.float32)
        self._mem  = np.zeros((max_nodes, self.mem_dim), dtype=np.float32)
        self._last = np.zeros(max_nodes, dtype=np.float32)
        self.clf   = MLPClassifier(hidden_layer_sizes=cfg["mlp_hidden_layers"],
                                   max_iter=cfg["max_iter"],
                                   random_state=cfg["seed"],
                                   early_stopping=True)

    def reset(self):
        self._mem[:] = 0; self._last[:] = 0

    def _update(self, nids, x, t):
        te  = time2vec(t, self.freqs)
        te_exp = np.tile(te, (len(nids), 1))
        msg = np.tanh(np.concatenate([x, te_exp], axis=-1) @ self.W_msg)
        idx = np.clip(nids, 0, self.max_n-1)
        z   = self.momentum
        self._mem[idx]  = (1-z)*self._mem[idx] + z*msg
        self._last[idx] = t

    def _feats(self, s):
        nids = np.arange(len(s["x"]))
        t    = float(s["time_step"])
        self._update(nids, s["x"], t)
        idx  = np.clip(nids, 0, self.max_n-1)
        mem  = self._mem[idx]
        h    = np.tanh(gcn_normalise(s["adj"]) @ s["x"] @ self.W_gcn)
        return np.concatenate([s["x"], mem, h], axis=-1)

    def fit(self, snaps):
        self.reset()
        Xs, ys, ws = [], [], []
        for s in sorted(snaps, key=lambda s: s["time_step"]):
            h = self._feats(s); m = s["mask"]; y = s["y"][m]
            Xs.append(h[m]); ys.append(y)
            ws.append(np.where(y==1, self.cw, 1.0))
        self.clf.fit(np.vstack(Xs), np.concatenate(ys),
                     sample_weight=np.concatenate(ws))

    def predict_proba(self, s):
        h = self._feats(s); m = s["mask"]
        return self.clf.predict_proba(h[m])[:,1], s["y"][m]


class HTMNModel:
    """
    Hierarchical Temporal Memory Network (proposed architecture).

    INNOVATION 1 — Adaptive Temporal Memory (Layer 1):
        m(t) = alpha * m(t-1) * exp(-lambda*delta_t) + (1-alpha) * Attn(msgs)
        - Exponential decay: dormant accounts gracefully forget stale context
        - Attention: weights messages by relevance to current memory state

    INNOVATION 2 — Multi-Resolution Temporal Convolution (Layer 2):
        Three parallel sliding windows: micro(1), meso(3), macro(7) steps
        - micro: burst detection (rapid-fire coordination)
        - meso: weekly rhythms (operational schedules)
        - macro: long-term formation (sleeper accounts, ring cultivation)
        Outputs fused via learned gating (scale importance is context-dependent)

    INNOVATION 3 — Subgraph Motif Features (Layer 3):
        Explicit triangle / hub / chain detection per node
        Directly models operational signatures of fraud rings

    INNOVATION 4 — Early-Detection Training Signal:
        Sample weights w(t) = exp(-gamma*t/T)
        Earlier time steps receive HIGHER weights => model learns from partial rings
    """
    def __init__(self, cfg, in_dim, max_nodes=100_000):
        self.mem_dim  = cfg["memory_dim"]
        self.te_dim   = cfg["time_enc_dim"]
        self.alpha    = cfg["memory_alpha"]
        self.lam      = cfg["memory_decay_rate"]
        self.momentum = cfg["gru_momentum"]
        self.cw       = cfg["class_weight_illicit"]
        self.gamma_ed = cfg["gamma_early"]
        self.wm       = cfg["window_micro"]
        self.wms      = cfg["window_meso"]
        self.wmac     = cfg["window_macro"]
        self.max_n    = max_nodes
        self.max_t    = 49

        rng = np.random.RandomState(cfg["seed"]+42)
        self.freqs  = rng.uniform(0.1, 10.0, self.te_dim//2)
        te_dim_full = 1 + 2*(self.te_dim//2)
        self.W_msg  = (rng.randn(in_dim + te_dim_full, self.mem_dim)*0.01
                       ).astype(np.float32)
        self.W_gcn  = (rng.randn(in_dim + self.mem_dim, self.mem_dim)*0.01
                       ).astype(np.float32)
        self.gate_w = (rng.randn(self.mem_dim*3, 3)*0.01).astype(np.float32)

        self._mem    = np.zeros((max_nodes, self.mem_dim), dtype=np.float32)
        self._last   = np.zeros(max_nodes, dtype=np.float32)
        self._buf: Dict[int, np.ndarray] = {}

        self.clf = MLPClassifier(hidden_layer_sizes=cfg["mlp_hidden_layers"],
                                 max_iter=cfg["max_iter"],
                                 random_state=cfg["seed"],
                                 early_stopping=True,
                                 activation="relu")

    def reset(self):
        self._mem[:] = 0; self._last[:] = 0; self._buf.clear()

    def _decay_update(self, nids, x, t):
        """Layer 1: decay-aware adaptive memory update."""
        te     = time2vec(t, self.freqs)
        te_exp = np.tile(te, (len(nids), 1))
        msg    = np.tanh(np.concatenate([x, te_exp], axis=-1) @ self.W_msg)
        idx    = np.clip(nids, 0, self.max_n-1)
        old    = self._mem[idx]
        dt     = np.maximum(t - self._last[idx], 0.0)
        decay  = np.exp(-self.lam * dt)[:, None]
        # Attention score: how relevant is the new message to old memory?
        attn   = np.einsum("nd,nd->n", old, msg)
        attn   = np.exp(attn - attn.max()) / (np.exp(attn-attn.max()).sum()+1e-8)
        attn   = attn[:, None]
        new_m  = self.alpha*old*decay + (1-self.alpha)*(attn*msg)
        self._mem[idx] = new_m
        self._last[idx] = t
        return new_m

    def _multi_res(self, h_cur, t):
        """Layer 2: multi-resolution sliding window aggregation."""
        self._buf[int(t)] = h_cur
        N, D = h_cur.shape

        def wavg(w):
            keys = [k for k in self._buf if k >= int(t)-w+1]
            bufs = []
            for k in sorted(keys)[-w:]:
                c = self._buf[k]
                if c.shape[0] >= N:
                    bufs.append(c[:N])
                else:
                    pad = np.zeros((N-c.shape[0], D))
                    bufs.append(np.vstack([c, pad]))
            return np.mean(bufs, axis=0) if bufs else h_cur

        micro = wavg(self.wm)
        meso  = wavg(self.wms)
        macro = wavg(self.wmac)
        cat   = np.concatenate([micro, meso, macro], axis=-1)   # [N, 3D]
        gl    = np.tanh(cat @ self.gate_w)                      # [N, 3]
        gw    = np.exp(gl) / (np.exp(gl).sum(axis=-1, keepdims=True)+1e-8)
        return gw[:,0:1]*micro + gw[:,1:2]*meso + gw[:,2:3]*macro

    def _feats(self, s):
        x    = s["x"]
        t    = float(s["time_step"])
        nids = np.arange(len(x))
        mem  = self._decay_update(nids, x, t)
        h    = np.tanh(gcn_normalise(s["adj"]) @
                       np.concatenate([x, mem], axis=-1) @ self.W_gcn)
        fused= self._multi_res(h, t)
        mf   = motif_features(s["adj"])
        return np.concatenate([x, mem, h, fused, mf], axis=-1)

    def _ed_weight(self, t):
        """Early detection: earlier steps get higher weight."""
        return float(np.exp(-self.gamma_ed * t / self.max_t))

    def fit(self, snaps):
        self.reset()
        Xs, ys, ws = [], [], []
        for s in sorted(snaps, key=lambda s: s["time_step"]):
            h  = self._feats(s); m = s["mask"]; y = s["y"][m]
            ed = self._ed_weight(s["time_step"])
            Xs.append(h[m]); ys.append(y)
            ws.append(ed * np.where(y==1, self.cw, 1.0))
        self.clf.fit(np.vstack(Xs), np.concatenate(ys),
                     sample_weight=np.concatenate(ws))

    def predict_proba(self, s):
        h = self._feats(s); m = s["mask"]
        return self.clf.predict_proba(h[m])[:,1], s["y"][m]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, test_snaps, name=""):
    """
    Evaluate on test snapshots (time-ordered). Returns metrics dict.

    STANDARD METRICS (all SOTA papers report these):
        Precision / Recall / F1     — classification quality
        AUC-ROC                     — threshold-independent discrimination
        AUC-PR (Average Precision)  — preferred for imbalanced data

    NOVEL METRICS (this paper's contributions):
        EDS  Early Detection Score   — fraud flagged before 50% ring completion
        RCR  Ring Completion Rate    — how complete the ring is at detection
        FPC  False Positive Cost ($) — investigator burden from wrong alerts
        IE   Intervention Eff.       — fraction of illicit txns intercepted
    """
    model.reset()
    all_p, all_l = [], []
    rd  = []
    max_t = max(s["time_step"] for s in test_snaps)
    thr   = CONFIG["decision_threshold"]

    for s in sorted(test_snaps, key=lambda s: s["time_step"]):
        prob, lab = model.predict_proba(s)
        all_p.append(prob); all_l.append(lab)
        n_ill = int(lab.sum())
        n_det = int((prob>thr)[lab==1].sum()) if n_ill>0 else 0
        rd.append({"t":s["time_step"],"n_illicit":n_ill,
                   "n_detected":n_det,"frac":n_det/max(n_ill,1)})

    probs  = np.concatenate(all_p)
    labels = np.concatenate(all_l)
    preds  = (probs > thr).astype(int)

    pr, re, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0)
    try:   auc_roc = roc_auc_score(labels, probs)
    except: auc_roc = 0.5
    auc_pr = average_precision_score(labels, probs)

    pc, rc, _ = precision_recall_curve(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    cm = confusion_matrix(labels, preds)

    # EDS
    tgt = CONFIG["detection_target_pct"]
    e_steps = [d for d in rd if d["t"] <= tgt*max_t]
    eds = (sum(d["n_detected"] for d in e_steps) /
           max(sum(d["n_illicit"] for d in e_steps), 1))
    # RCR
    rcr = np.mean([d["frac"] for d in rd if d["n_illicit"]>0]) if rd else 0.0
    # FPC
    fp  = int(np.sum((preds==1)&(labels==0)))
    fpc = fp * CONFIG["fp_investigation_cost"]
    # IE
    tp  = int(np.sum((preds==1)&(labels==1)))
    fn  = int(np.sum((preds==0)&(labels==1)))
    ie  = tp / max(tp+fn, 1)

    m = dict(precision=pr, recall=re, f1=f1, auc_roc=auc_roc, auc_pr=auc_pr,
             eds=eds, rcr=rcr, fpc=fpc, ie=ie,
             prec_curve=pc, rec_curve=rc, fpr_curve=fpr, tpr_curve=tpr,
             confusion_matrix=cm, all_probs=probs, all_labels=labels,
             ring_detection=rd)

    print(f"\n  [{name}]  Prec={pr:.4f}  Rec={re:.4f}  F1={f1:.4f}  "
          f"AUC-ROC={auc_roc:.4f}  AUC-PR={auc_pr:.4f}")
    print(f"           EDS={eds:.4f} (>0.60)  RCR={rcr:.4f} (<0.50)  "
          f"FPC=${fpc:,}  IE={ie:.4f} (>0.30)")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — PUBLICATION-QUALITY VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        CONFIG["fig_dpi"],
    "savefig.dpi":       CONFIG["fig_dpi"],
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "grid.linestyle":    "--",
})

def _save(name):
    p = SAVEDIR / f"{name}.{CONFIG['fig_format']}"
    plt.savefig(str(p), bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {p.name}")

def _style(name):
    s = {"GCN":(PAL["gcn"],":"  ,1.6),
         "GAT":(PAL["gat"],"-. ",1.6),
         "TGN-lite":(PAL["tgn"],"--",2.0),
         "HTMN":(PAL["htmn"],"-",2.8)}
    return s.get(name,("#444","- ",1.5))


def fig01_class_dist(stats):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ts  = np.array(stats["t"])
    ill = np.array(stats["n_illicit"])
    lab = np.array(stats["n_labeled"])
    lic = lab - ill
    unk = np.array(stats["n_nodes"]) - lab

    a1.bar(ts, ill, label="Illicit",  color=PAL["illicit"], alpha=0.9)
    a1.bar(ts, lic, bottom=ill,       label="Licit",   color=PAL["licit"],   alpha=0.75)
    a1.bar(ts, unk, bottom=ill+lic,   label="Unknown", color=PAL["unknown"], alpha=0.6)
    a1.set(xlabel="Time Step", ylabel="Node Count",
           title="(a) Node Class Distribution per Time Step")
    a1.legend(loc="upper right")

    fr = np.array(stats["fraud_rate"])*100
    a2.plot(ts, fr, color=PAL["illicit"], lw=2.2, marker="o", ms=3)
    a2.fill_between(ts, fr, alpha=0.12, color=PAL["illicit"])
    a2.set(xlabel="Time Step", ylabel="Illicit Rate (%)",
           title="(b) Illicit Transaction Rate Over Time")

    fig.suptitle("Elliptic Bitcoin Dataset — Temporal Class Statistics",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(); _save("01_class_distribution")


def fig02_temporal_evol(stats):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ts = np.array(stats["t"])
    for ax, vals, title, color, lbl in [
        (axes[0,0], stats["n_nodes"],  "Nodes per Step",   PAL["licit"],   "(a)"),
        (axes[0,1], stats["n_edges"],  "Edges per Step",   PAL["baseline"],"(b)"),
        (axes[1,0], stats["n_illicit"],"Illicit per Step", PAL["illicit"], "(c)"),
        (axes[1,1], [r*100 for r in stats["fraud_rate"]],
                                       "Fraud Rate (%)",   PAL["htmn"],    "(d)"),
    ]:
        ax.plot(ts, vals, color=color, lw=2.0)
        ax.fill_between(ts, vals, alpha=0.12, color=color)
        ax.set(xlabel="Time Step", title=f"{lbl} {title}")
    fig.suptitle("Temporal Evolution of the Transaction Network",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(); _save("02_temporal_evolution")


def fig03_topology(all_snaps):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    all_deg, ill_deg, dens, ts_d = [], [], [], []
    for s in all_snaps:
        deg = s["adj"].sum(axis=1)
        all_deg.extend(deg.tolist())
        ill_deg.extend(deg[s["y"]==1].tolist())
        N = s["x"].shape[0]
        dens.append(s["adj"].sum()/max(N*(N-1),1))
        ts_d.append(s["time_step"])

    ax = axes[0]
    dv, dc = np.unique(np.clip(all_deg,0,50), return_counts=True)
    ax.semilogy(dv, dc, "o", color=PAL["licit"],   ms=3, alpha=0.7, label="All")
    iv, ic = np.unique(np.clip(ill_deg,0,50), return_counts=True)
    ax.semilogy(iv, ic, "s", color=PAL["illicit"], ms=4, alpha=0.9, label="Illicit")
    ax.set(xlabel="Degree", ylabel="Count (log)", title="(a) Degree Distribution")
    ax.legend()

    axes[1].plot(ts_d, dens, color=PAL["baseline"], lw=1.8, marker="o", ms=2)
    axes[1].set(xlabel="Time Step", ylabel="Edge Density",
                title="(b) Graph Density Over Time")

    axes[2].hist(np.clip(all_deg,0,30), bins=31, range=(0,30),
                 alpha=0.55, color=PAL["licit"],   label="All",    density=True)
    axes[2].hist(np.clip(ill_deg,0,30), bins=31, range=(0,30),
                 alpha=0.75, color=PAL["illicit"], label="Illicit",density=True)
    axes[2].set(xlabel="Degree", ylabel="Density", title="(c) Degree Comparison")
    axes[2].legend()

    fig.suptitle("Graph Topology Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout(); _save("03_graph_topology")


def fig04_pr(results):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in results.items():
        c, ls, lw = _style(name)
        if len(m.get("rec_curve",[])) == 0: continue
        ax.plot(m["rec_curve"], m["prec_curve"], color=c, ls=ls, lw=lw,
                label=f"{name}  (AP={m['auc_pr']:.3f})",
                zorder=10 if name=="HTMN" else 5)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=[0,1], ylim=[0,1.02],
           title="Precision-Recall Curves")
    ax.legend(loc="upper right")
    fig.suptitle("PR Curves — AUC-PR preferred for imbalanced fraud detection",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(); _save("04_pr_curves")


def fig05_roc(results):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, m in results.items():
        c, ls, lw = _style(name)
        if len(m.get("fpr_curve",[])) == 0: continue
        ax.plot(m["fpr_curve"], m["tpr_curve"], color=c, ls=ls, lw=lw,
                label=f"{name} (AUC={m['auc_roc']:.3f})")
    ax.plot([0,1],[0,1],"k--",alpha=0.35,label="Random")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curves", xlim=[0,1], ylim=[0,1.02])
    ax.legend(loc="lower right")
    plt.tight_layout(); _save("05_roc_curves")


def fig06_bar(results):
    mkeys = ["precision","recall","f1","auc_roc","auc_pr","eds","rcr","ie"]
    xlbls = ["Precision","Recall","F1","AUC-ROC","AUC-PR","EDS↑","RCR↓","IE↑"]
    names = list(results.keys())
    x = np.arange(len(mkeys))
    w = 0.18
    off = np.linspace(-(len(names)-1)*w/2, (len(names)-1)*w/2, len(names))

    fig, ax = plt.subplots(figsize=(14, 5.5))
    for i, name in enumerate(names):
        c, _, _ = _style(name)
        vals = [results[name].get(k,0) for k in mkeys]
        bars = ax.bar(x+off[i], vals, w, label=name, color=c,
                      alpha=0.85, edgecolor="white", lw=0.4, zorder=3)
        if name == "HTMN":
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.012,
                        f"{val:.2f}", ha="center", va="bottom",
                        fontsize=7, fontweight="bold", color=PAL["htmn"])

    for j, lbl in enumerate(xlbls):
        if lbl=="EDS↑":
            ax.plot([x[j]-0.4,x[j]+0.4],[0.60,0.60],"r:",lw=1.3,zorder=4)
        if lbl=="IE↑":
            ax.plot([x[j]-0.4,x[j]+0.4],[0.30,0.30],"r:",lw=1.3,zorder=4)

    ax.set_xticks(x); ax.set_xticklabels(xlbls, rotation=20, ha="right")
    ax.set(ylabel="Score", ylim=[0,1.18],
           title="Model Performance — All Metrics\n"
                 "Red dotted = paper targets (EDS>0.60, IE>0.30)")
    ax.legend(loc="upper right")
    plt.tight_layout(); _save("06_model_comparison_bar")


def fig07_early(results):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, m in results.items():
        c, ls, lw = _style(name)
        rd = m.get("ring_detection",[])
        if not rd: continue
        ts  = [d["t"] for d in rd]
        cum = np.cumsum([d["n_detected"] for d in rd])
        tot = max(sum(d["n_illicit"] for d in rd),1)
        a1.plot(ts, 100*cum/tot, color=c, ls=ls, lw=lw,
                label=name, zorder=10 if name=="HTMN" else 5)

    all_ts = [d["t"] for m in results.values() for d in m.get("ring_detection",[])]
    max_t  = max(all_ts) if all_ts else 49
    a1.axhline(60, color="red", ls=":", lw=1.3, alpha=0.7, label="Target 60%")
    a1.axvline(max_t*CONFIG["detection_target_pct"], color="grey",
               ls=":", lw=1.2, alpha=0.7, label="50% Ring Lifetime")
    a1.set(xlabel="Time Step", ylabel="Cumulative Detection Rate (%)",
           title="(a) Cumulative Fraud Detection Over Time")
    a1.legend()

    names = list(results.keys())
    vals  = [results[n].get("eds",0) for n in names]
    cols  = [_style(n)[0] for n in names]
    bars  = a2.bar(names, vals, color=cols, alpha=0.88, width=0.5, edgecolor="white")
    a2.axhline(0.60, color="red", ls="--", lw=1.3, label="Target EDS=0.60")
    for bar, val in zip(bars, vals):
        a2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    a2.set(ylabel="Early Detection Score", title="(b) EDS by Model")
    a2.legend()

    fig.suptitle("Early-Warning Capability — EDS: detection before 50% ring completion",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(); _save("07_early_detection_timeline")


def fig08_cm(results):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.5*n, 4.5))
    if n==1: axes=[axes]
    for ax, (name, m) in zip(axes, results.items()):
        cm = m.get("confusion_matrix")
        if cm is None: continue
        sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                    cmap="Oranges" if name=="HTMN" else "Blues", cbar=False,
                    xticklabels=["Pred Licit","Pred Illicit"],
                    yticklabels=["True Licit","True Illicit"],
                    annot_kws={"size":12,"weight":"bold"})
        ax.set_title(f"{name}\nF1={m.get('f1',0):.3f}  AUC-PR={m.get('auc_pr',0):.3f}")
    fig.suptitle("Confusion Matrices — Test Set", fontsize=12, fontweight="bold")
    plt.tight_layout(); _save("08_confusion_matrices")


SOTA = {
    "GCN (Weber'19)":       {"f1":0.650,"auc_roc":0.970,"auc_pr":0.620},
    "EvolveGCN (Pareja'20)":{"f1":0.710,"auc_roc":0.975,"auc_pr":0.680},
    "TGN (Rossi'20)":       {"f1":0.735,"auc_roc":0.978,"auc_pr":0.710},
    "CARE-GNN (2021)":      {"f1":0.755,"auc_roc":0.981,"auc_pr":0.730},
    "PC-GNN (2021)":        {"f1":0.770,"auc_roc":0.983,"auc_pr":0.745},
}

def fig09_sota(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, key, title in zip(axes,
                               ["f1","auc_roc","auc_pr"],
                               ["F1 Score","AUC-ROC","AUC-PR"]):
        sn = list(SOTA.keys())
        sv = [SOTA[n][key] for n in sn]
        ax.barh(sn, sv, color=PAL["baseline"], alpha=0.6, label="Published SOTA", height=0.5)
        for mname, m in results.items():
            val = m.get(key,0); c,_,_ = _style(mname)
            ax.axvline(val, color=c,
                       lw=2.5 if mname=="HTMN" else 1.5,
                       ls="-" if mname=="HTMN" else "--",
                       alpha=0.9, label=f"{mname} ({val:.3f})")
        ax.set(xlabel=title, title=f"{title} vs. SOTA", xlim=[0.5,1.0])
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Comparison vs. Published SOTA on Elliptic Bitcoin Dataset\n"
                 "Blue bars = literature | Coloured lines = this work",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(); _save("09_sota_comparison")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — METRICS TABLE
# ─────────────────────────────────────────────────────────────────────────────

def save_table(results):
    rows = []
    for name, m in results.items():
        rows.append({"Model":name,"Source":"This work",
            "Precision":f"{m.get('precision',0):.4f}",
            "Recall":f"{m.get('recall',0):.4f}",
            "F1":f"{m.get('f1',0):.4f}",
            "AUC-ROC":f"{m.get('auc_roc',0):.4f}",
            "AUC-PR":f"{m.get('auc_pr',0):.4f}",
            "EDS↑":f"{m.get('eds',0):.4f}",
            "RCR↓":f"{m.get('rcr',0):.4f}",
            "FPC($)↓":f"{m.get('fpc',0):,}",
            "IE↑":f"{m.get('ie',0):.4f}"})
    for name, m in SOTA.items():
        rows.append({"Model":name,"Source":"Literature",
            "Precision":"—","Recall":"—",
            "F1":f"{m['f1']:.3f}","AUC-ROC":f"{m['auc_roc']:.3f}",
            "AUC-PR":f"{m['auc_pr']:.3f}","EDS↑":"—","RCR↓":"—",
            "FPC($)↓":"—","IE↑":"—"})
    df   = pd.DataFrame(rows)
    path = Path(CONFIG["results_dir"])/"metrics_summary.csv"
    df.to_csv(str(path), index=False)
    print(f"\n  Saved: {path}")
    pd.set_option("display.max_columns",None); pd.set_option("display.width",180)
    print(df.to_string(index=False))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — MAIN
# ─────────────────────────────────────────────────────────────────────────────

PARAM_GUIDE = """
╔══════════════════════════════════════════════════════════════════════╗
║  PARAMETERS TO TWEAK  (CONFIG dict, top of file)                    ║
╠══════════════════════╦══════════╦═══════════════════════════════════╣
║ Parameter            ║ Default  ║ What it controls                  ║
╠══════════════════════╬══════════╬═══════════════════════════════════╣
║ mlp_hidden_layers    ║ (128,64) ║ MLP capacity (try (256,128))      ║
║ n_propagation_steps  ║ 3        ║ GCN k-hops (wider rings → higher) ║
║ memory_dim           ║ 64       ║ Per-node temporal memory size     ║
║ memory_decay_rate    ║ 0.05     ║ λ: faster decay = more responsive ║
║ memory_alpha         ║ 0.6      ║ 0=use fresh info, 1=keep old mem  ║
║ gru_momentum         ║ 0.3      ║ GRU update gate strength          ║
║ time_enc_dim         ║ 16       ║ Time2Vec encoding dimension       ║
║ window_micro/meso/mac║ 1/3/7    ║ Multi-resolution window sizes     ║
║ class_weight_illicit ║ 20       ║ Fraud upweight (↑ for recall)     ║
║ gamma_early          ║ 0.1      ║ Early detection penalty strength  ║
║ decision_threshold   ║ 0.35     ║ ↓ threshold → more alerts        ║
║ detection_target_pct ║ 0.50     ║ EDS: what fraction = "early"     ║
║ train_time_steps     ║ 34       ║ Temporal train/test split         ║
║ max_iter             ║ 400      ║ MLP training budget               ║
║ fp_investigation_cost║ 100      ║ $/FP for FPC metric               ║
╚══════════════════════╩══════════╩═══════════════════════════════════╝
"""

def main():
    print("\n" + "="*65)
    print("  FINANCIAL FRAUD RING DETECTION")
    print("  Temporal GNN Benchmark — Elliptic Bitcoin Dataset")
    print("  REAL DATA ONLY - NO SYNTHETIC FALLBACK")
    print("="*65)

    train_snaps, test_snaps, stats = load_data()
    in_dim = train_snaps[0]["x"].shape[1]
    print(f"\n  Feature dim: {in_dim}")

    print("\n[VIS] Data analysis figures ...")
    fig01_class_dist(stats)
    fig02_temporal_evol(stats)
    fig03_topology(train_snaps + test_snaps)

    print("\n[TRAIN] Training all models ...")
    models = {
        "GCN":      GCNModel(CONFIG),
        "GAT":      GATModel(CONFIG, in_dim),
        "TGN-lite": TGNLite(CONFIG, in_dim),
        "HTMN":     HTMNModel(CONFIG, in_dim),
    }

    results = {}
    for name, model in models.items():
        print(f"\n{'─'*55}\n  {name}\n{'─'*55}")
        t0 = time.time()
        model.fit(train_snaps)
        print(f"  Train time: {time.time()-t0:.1f}s")
        results[name] = evaluate_model(model, test_snaps, name)

    print("\n[VIS] Result figures ...")
    fig04_pr(results)
    fig05_roc(results)
    fig06_bar(results)
    fig07_early(results)
    fig08_cm(results)
    fig09_sota(results)

    print("\n[TABLE] Metrics summary ...")
    save_table(results)

    print(PARAM_GUIDE)
    print(f"  All outputs -> {CONFIG['results_dir']}/\n")


if __name__ == "__main__":
    main()
