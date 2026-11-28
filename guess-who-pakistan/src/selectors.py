"""Question selection policies: Information Gain (Expected Entropy Reduction) vs. Random."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .belief import Belief
from .knowledge_base import KnowledgeBase


def _binary_entropy_term(p: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p, dtype=np.float64)
    mask = p > 0.0
    out[mask] = -p[mask] * np.log2(p[mask])
    return out


def information_gain(probs: np.ndarray, kb: KnowledgeBase) -> np.ndarray:
    """Compute expected Shannon entropy reduction I(C; Q) in bits for all questions."""
    p = np.asarray(probs, dtype=np.float64)
    h0 = float(_binary_entropy_term(p).sum())

    # T has shape (n_characters, n_questions)
    t = kb.table
    p_yes = np.clip(p @ t, 1e-12, 1.0 - 1e-12)
    p_no = 1.0 - p_yes

    # Posterior given Yes and No: shape (n_characters, n_questions)
    p_col = p[:, None]
    py = (p_col * t) / p_yes[None, :]
    pn = (p_col * (1.0 - t)) / p_no[None, :]

    h_yes = _binary_entropy_term(py).sum(axis=0)
    h_no = _binary_entropy_term(pn).sum(axis=0)

    return h0 - (p_yes * h_yes + p_no * h_no)


def allowed_questions(probs: np.ndarray, kb: KnowledgeBase, asked: Sequence[int]) -> List[int]:
    """Filter candidate questions to match active domain mass (>= 5% probability mass)."""
    asked_set = set(asked)
    total = float(np.sum(probs))
    kind_mass: Dict[str, float] = {}
    for i in range(kb.n_characters):
        k = kb.kind(i)
        kind_mass[k] = kind_mass.get(k, 0.0) + float(probs[i])

    active = {k for k, mass in kind_mass.items() if total > 0 and mass >= 0.05 * total}
    unasked = [q for q in range(kb.n_questions) if q not in asked_set]
    cat_indices = set(kb.category_question_indices())
    kind_qs = [q for q in unasked if q in cat_indices]

    if len(active) > 1 and kind_qs:
        return kind_qs

    ok = []
    for q in unasked:
        if "other" in active or any(k in kb.questions[q].applies for k in active):
            ok.append(q)

    if len(active) == 1:
        rest = [q for q in ok if q not in cat_indices]
        if rest:
            ok = rest

    return ok if ok else unasked


class InfoGainSelector:
    """Greedy Information Gain selector with low-probability tail pruning."""

    name = "infogain"
    PRUNE = 0.05

    def __init__(self) -> None:
        self.last_gain: Optional[float] = None
        self.last_split: Optional[Tuple[float, float]] = None

    def select(self, belief: Belief, kb: KnowledgeBase, asked: Sequence[int]) -> Optional[int]:
        raw_p = belief.probs
        max_p = float(raw_p.max()) if raw_p.size else 0.0
        p = np.where(raw_p >= self.PRUNE * max_p, raw_p, 0.0)
        s = float(p.sum())
        if s > 0:
            p = p / s

        gains = information_gain(p, kb)
        allowed = set(allowed_questions(belief.probs, kb, asked))
        asked_set = set(asked)

        best_q: Optional[int] = None
        best_gain = -math.inf
        for q in range(kb.n_questions):
            if q not in allowed or q in asked_set:
                continue
            g = float(gains[q])
            if g > best_gain:
                best_gain = g
                best_q = q

        if best_q is None or not math.isfinite(best_gain):
            self.last_gain = None
            self.last_split = None
            return None

        p_yes_full = float(np.clip(belief.probs @ kb.table[:, best_q], 0.0, 1.0))
        self.last_gain = best_gain
        self.last_split = (p_yes_full, 1.0 - p_yes_full)
        return best_q


class RandomSelector:
    """Uniform random baseline question selector."""

    name = "random"

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()
        self.last_gain: Optional[float] = None

    def select(self, belief: Belief, kb: KnowledgeBase, asked: Sequence[int]) -> Optional[int]:
        asked_set = set(asked)
        unused = [q for q in range(kb.n_questions) if q not in asked_set]
        if not unused:
            return None
        idx = int(self.rng.integers(0, len(unused)))
        return unused[idx]
