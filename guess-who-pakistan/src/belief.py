"""Bayesian posterior probability distribution over candidate entities."""

from __future__ import annotations

from typing import List, Optional, Sequence, Set

import numpy as np

from .knowledge_base import ANSWER_VALUE


class Belief:
    """Maintains and updates P(entity c | answers so far)."""

    def __init__(self, n: int, initial_weights: Optional[Sequence[float]] = None) -> None:
        if initial_weights is None:
            self.probs = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            w = np.asarray(initial_weights, dtype=np.float64)
            total = float(w.sum())
            self.probs = (w / total) if total > 0 else np.full(n, 1.0 / n, dtype=np.float64)
        self.rejected: Set[int] = set()

    def update(self, p_yes_col: np.ndarray, answer: str | float) -> "Belief":
        y = ANSWER_VALUE[answer] if isinstance(answer, str) else float(answer)
        p = np.asarray(p_yes_col, dtype=np.float64)
        like = y * p + (1.0 - y) * (1.0 - p)

        post = self.probs * like
        if self.rejected:
            for idx in self.rejected:
                post[idx] = 0.0

        total = float(post.sum())
        if total > 0:
            self.probs = post / total
        return self

    def constrain(self, keep_mask: Sequence[bool] | np.ndarray, floor: float = 1e-3) -> "Belief":
        mask = np.asarray(keep_mask, dtype=bool)
        weights = np.where(mask, 1.0, floor)
        post = self.probs * weights
        if self.rejected:
            for idx in self.rejected:
                post[idx] = 0.0
        total = float(post.sum())
        if total > 0:
            self.probs = post / total
        return self

    def entropy(self) -> float:
        nz = self.probs[self.probs > 0]
        if nz.size == 0:
            return 0.0
        return float(-np.sum(nz * np.log2(nz)))

    def top_k(self, k: int = 3, allowed_mask: Optional[np.ndarray] = None) -> List[int]:
        candidates = []
        for i in range(self.probs.size):
            if allowed_mask is not None and not allowed_mask[i]:
                continue
            if i in self.rejected and self.probs[i] == 0.0:
                continue
            candidates.append(i)
        candidates.sort(key=lambda idx: (-self.probs[idx], idx))
        return candidates[:k]

    def best(self, allowed_mask: Optional[np.ndarray] = None) -> Optional[int]:
        candidates = []
        for i in range(self.probs.size):
            if i in self.rejected:
                continue
            if allowed_mask is not None and not allowed_mask[i]:
                continue
            if self.probs[i] <= 0.0:
                continue
            candidates.append(i)
        if not candidates:
            return None
        candidates.sort(key=lambda idx: (-self.probs[idx], idx))
        return candidates[0]

    def rule_out(self, c: int, allowed_mask: Optional[np.ndarray] = None) -> "Belief":
        self.rejected.add(c)
        self.probs[c] = 0.0
        total = float(self.probs.sum())
        if total > 0:
            self.probs /= total
        elif allowed_mask is not None:
            self.probs.fill(0.0)
        else:
            alive = [i for i in range(self.probs.size) if i not in self.rejected]
            if alive:
                share = 1.0 / len(alive)
                for i in alive:
                    self.probs[i] = share
        return self
