"""Human and simulated oracle players for interactive play and Monte Carlo evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .knowledge_base import ANSWERS, KnowledgeBase

MIRROR_ANSWER = {
    "yes": "no",
    "no": "yes",
    "probably": "probably_not",
    "probably_not": "probably",
}


def answer_from_probability(p: float) -> str:
    """Map ground-truth P(Yes | c, q) to a 5-point Likert response."""
    if p >= 0.85:
        return "yes"
    if p >= 0.60:
        return "probably"
    if p > 0.40:
        return "dont_know"
    if p > 0.15:
        return "probably_not"
    return "no"


@dataclass
class SimulatedPlayer:
    """Oracle player holding a secret entity with configurable answer-flip noise."""

    kb: KnowledgeBase
    secret_idx: int
    noise: float = 0.0
    rng: Optional[np.random.Generator] = None

    def __post_init__(self) -> None:
        if self.rng is None:
            self.rng = np.random.default_rng()

    def answer(self, q: int) -> str:
        p = self.kb.probability(self.secret_idx, q)
        label = answer_from_probability(p)
        if self.noise > 0.0 and float(self.rng.random()) < self.noise:
            return MIRROR_ANSWER.get(label, "yes" if float(self.rng.random()) < 0.5 else "no")
        return label

    def confirm_guess(self, c: int) -> bool:
        return c == self.secret_idx


class HumanPlayer:
    """Interactive CLI player wrapper."""

    KEY_MAP = {
        "1": "yes",
        "y": "yes",
        "yes": "yes",
        "2": "probably",
        "p": "probably",
        "probably": "probably",
        "3": "dont_know",
        "d": "dont_know",
        "idk": "dont_know",
        "dont_know": "dont_know",
        "4": "probably_not",
        "pn": "probably_not",
        "probably_not": "probably_not",
        "5": "no",
        "n": "no",
        "no": "no",
    }

    def answer(self, question_text: str) -> str:
        print(f"\nGini asks: {question_text}")
        print("  [1] Yes  [2] Probably  [3] Don't know  [4] Probably not  [5] No")
        while True:
            raw = input("Your answer: ").strip().lower()
            if raw in self.KEY_MAP:
                return self.KEY_MAP[raw]
            if raw in ANSWERS:
                return raw
            print("Invalid input. Enter 1-5 or yes/probably/dont_know/probably_not/no.")

    def confirm_guess(self, name: str, category: str, prob: float) -> bool:
        print(f"\nGini guesses ({prob * 100:.0f}% confident): {name} [{category}]")
        while True:
            raw = input("Is that right? (y/n): ").strip().lower()
            if raw in ("y", "yes", "1"):
                return True
            if raw in ("n", "no", "2", "0"):
                return False
            print("Please enter y or n.")
