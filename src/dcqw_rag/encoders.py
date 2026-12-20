"""Semantic query-edge / query-node scorers and learnable chiral phase encoder."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np


class SemanticScorer(Protocol):
    """Protocol for scoring directional KG triples and node relevance against a query."""

    def score_edges_and_nodes(
        self,
        query: str,
        node_ids: Sequence[str],
        edges: Sequence[Tuple[str, str, str]],
    ) -> Tuple[Dict[str, float], Dict[Tuple[str, str, str], Tuple[float, float]]]:
        """Return (node_align_map, edge_fwd_bwd_map)."""
        ...


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))


class LexicalTFIDFScorer:
    """Zero-GPU BM25/TF-IDF cosine scorer for fast local CPU KGQA benchmarking."""

    def __init__(self) -> None:
        self.idf: Dict[str, float] = {}

    def fit(self, documents: Iterable[str]) -> "LexicalTFIDFScorer":
        df: Counter[str] = Counter()
        n_docs = 0
        for doc in documents:
            n_docs += 1
            df.update(set(_tokenize(doc)))
        self.idf = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
        return self

    def _vec(self, text: str) -> Dict[str, float]:
        toks = _tokenize(text)
        if not toks:
            return {}
        tf = Counter(toks)
        v = {t: (1.0 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(val * val for val in v.values()))
        if norm > 0:
            v = {k: val / norm for k, val in v.items()}
        return v

    @staticmethod
    def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(val * b.get(k, 0.0) for k, val in a.items())

    def score_edges_and_nodes(
        self,
        query: str,
        node_ids: Sequence[str],
        edges: Sequence[Tuple[str, str, str]],
    ) -> Tuple[Dict[str, float], Dict[Tuple[str, str, str], Tuple[float, float]]]:
        q_vec = self._vec(query)
        node_align: Dict[str, float] = {}
        for nid in node_ids:
            sim = self._cos(q_vec, self._vec(nid))
            node_align[nid] = float(np.clip(0.20 + 0.80 * sim, 0.0, 1.0))

        edge_scores: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
        for u, rel, v in edges:
            fwd_sim = self._cos(q_vec, self._vec(f"{u} {rel} {v}"))
            bwd_sim = self._cos(q_vec, self._vec(f"{v} {rel} {u}"))
            rel_sim = self._cos(q_vec, self._vec(rel))
            a_fwd = float(np.clip(0.25 + 0.50 * fwd_sim + 0.25 * rel_sim, 0.0, 1.0))
            a_bwd = float(np.clip(0.10 + 0.45 * bwd_sim, 0.0, 1.0))
            edge_scores[(u, rel, v)] = (a_fwd, a_bwd)
        return node_align, edge_scores


class SentenceTransformerScorer:
    """Batched dense embedding scorer for Kaggle/AWS GPU execution."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: Optional[str] = None,
        cache_embeddings: bool = False,
        batch_size: int = 128,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerScorer requires `sentence-transformers` and `torch`. "
                "Install with: pip install -e .[gpu]"
            ) from exc
        self.model = SentenceTransformer(model_name, device=device)
        self.cache_embeddings = cache_embeddings
        self.batch_size = batch_size
        self._emb_cache: Dict[str, np.ndarray] = {}

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if not self.cache_embeddings:
            return self.model.encode(
                list(texts),
                normalize_embeddings=True,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        missing = list(dict.fromkeys(t for t in texts if t not in self._emb_cache))
        if missing:
            new_embs = self.model.encode(
                missing,
                normalize_embeddings=True,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            for t, vec in zip(missing, new_embs):
                self._emb_cache[t] = vec
        return np.stack([self._emb_cache[t] for t in texts], axis=0)

    def score_edges_and_nodes(
        self,
        query: str,
        node_ids: Sequence[str],
        edges: Sequence[Tuple[str, str, str]],
    ) -> Tuple[Dict[str, float], Dict[Tuple[str, str, str], Tuple[float, float]]]:
        node_texts = [nid.replace("_", " ") for nid in node_ids]
        fwd_texts = [f"{u.replace('_', ' ')} {rel.replace('_', ' ')} {v.replace('_', ' ')}" for u, rel, v in edges]
        bwd_texts = [f"{v.replace('_', ' ')} {rel.replace('_', ' ')} {u.replace('_', ' ')}" for u, rel, v in edges]

        all_texts = [query] + node_texts + fwd_texts + bwd_texts
        embs = self._encode_texts(all_texts)
        q_emb = embs[0]
        n_nodes = len(node_texts)
        n_edges = len(edges)

        node_embs = embs[1 : 1 + n_nodes]
        fwd_embs = embs[1 + n_nodes : 1 + n_nodes + n_edges]
        bwd_embs = embs[1 + n_nodes + n_edges :]

        def _sharpen(sims: np.ndarray, temp: float = 1.8) -> np.ndarray:
            if len(sims) == 0:
                return sims
            std = float(np.std(sims))
            if std < 1e-6:
                return np.clip((sims + 1.0) * 0.5, 0.0, 1.0)
            z = (sims - float(np.mean(sims))) / std
            return 1.0 / (1.0 + np.exp(-temp * z))

        node_sims = _sharpen(node_embs @ q_emb) if n_nodes > 0 else np.array([])
        node_align = {nid: float(s) for nid, s in zip(node_ids, node_sims)}

        if n_edges > 0:
            raw_fwd = fwd_embs @ q_emb
            raw_bwd = bwd_embs @ q_emb
            # Jointly standardize forward & backward similarities to preserve directional asymmetry
            joint = np.concatenate([raw_fwd, raw_bwd])
            j_mean = float(np.mean(joint))
            j_std = float(np.std(joint)) + 1e-6
            fwd_sims = 1.0 / (1.0 + np.exp(-1.8 * (raw_fwd - j_mean) / j_std))
            bwd_sims = 1.0 / (1.0 + np.exp(-1.8 * (raw_bwd - j_mean) / j_std))
        else:
            fwd_sims, bwd_sims = np.array([]), np.array([])

        edge_scores = {
            edge: (float(fs), float(bs))
            for edge, fs, bs in zip(edges, fwd_sims, bwd_sims)
        }
        return node_align, edge_scores


def build_learnable_chiral_encoder(embed_dim: int = 384, hidden_dim: int = 128):
    """Return a PyTorch module predicting (coupling_w, chiral_phase_theta) from (q_emb, rel_emb).

    Enables end-to-end differentiable phase learning via Quantum Resolvent backpropagation
    (inspired by VQIL, arXiv:2610.13689) on GPU.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError("PyTorch is required for build_learnable_chiral_encoder.") from exc

    class LearnableChiralPhaseNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(embed_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 2),
            )

        def forward(self, q_emb: "torch.Tensor", rel_emb: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            x = torch.cat([q_emb, rel_emb], dim=-1)
            out = self.net(x)
            w_uv = torch.nn.functional.softplus(out[..., 0]) + 1e-3
            theta_uv = (math.pi / 2.0) * torch.tanh(out[..., 1])
            return w_uv, theta_uv

    return LearnableChiralPhaseNet()
