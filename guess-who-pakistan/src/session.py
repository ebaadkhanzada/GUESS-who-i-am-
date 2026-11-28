"""Game session state machine coordinating belief updates, questioning, and guessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .belief import Belief
from .knowledge_base import CATEGORY_QUESTIONS, KnowledgeBase
from .selectors import allowed_questions


@dataclass(frozen=True)
class Action:
    action: str  # "ask", "guess", or "end"
    arg: Optional[int]


class GameSession:
    """Controls a single 25-question game session of Gini."""

    def __init__(
        self,
        kb: KnowledgeBase,
        selector,
        limit: int = 25,
        guess_threshold: float = 0.60,
        min_gain: float = 0.02,
        max_wrong: int = 15,
        final_guesses: int = 3,
        kind: Optional[str] = None,
        exhaustive_25: bool = False,
    ) -> None:
        self.kb = kb
        self.selector = selector
        self.limit = limit
        self.guess_threshold = guess_threshold
        self.min_gain = min_gain
        self.max_wrong = max_wrong
        self.final_guesses = final_guesses
        self.kind = kind
        self.exhaustive_25 = bool(exhaustive_25)
        self.exhausted = False

        if self.kind is None:
            self.allowed_mask: Optional[np.ndarray] = None
            self.belief = Belief(kb.n_characters)
        else:
            mask = np.array(
                [1 if (kb.kind(i) == self.kind or kb.kind(i) == "other") else 0 for i in range(kb.n_characters)],
                dtype=bool,
            )
            self.allowed_mask = mask
            self.belief = Belief(kb.n_characters, initial_weights=mask.astype(np.float64))

        self.asked: List[int] = []
        self.history: List[Tuple[int, str]] = []
        self.wrong: List[int] = []
        self.guesses: int = 0
        self.post_limit_wrong: int = 0
        self.entropy_trace: List[float] = [self.belief.entropy()]
        self.state: str = "playing"

    @property
    def n_asked(self) -> int:
        return len(self.asked)

    def _candidates_left(self) -> bool:
        wrong_set = set(self.wrong)
        for i in range(self.kb.n_characters):
            k = self.kb.kind(i)
            if (k == self.kind or k == "other") and i not in wrong_set:
                return True
        return False

    def top_guesses(self, k: int = 3) -> List[dict]:
        return [
            {
                "index": i,
                "name": self.kb.names[i],
                "category": self.kb.categories[i],
                "prob": float(self.belief.probs[i]),
            }
            for i in self.belief.top_k(k, self.allowed_mask)
        ]

    def next_action(self) -> Action:
        if self.state != "playing":
            return Action("end", None)

        top = self.belief.best(self.allowed_mask)
        if top is None:
            self.state = "lost"
            return Action("end", None)

        if self.n_asked >= self.limit:
            return Action("guess", top)

        if not self.exhaustive_25 and float(self.belief.probs[top]) >= self.guess_threshold:
            return Action("guess", top)

        q = self.selector.select(self.belief, self.kb, self.asked)
        if q is None:
            return Action("guess", top)

        gain = getattr(self.selector, "last_gain", None)
        if not self.exhaustive_25 and gain is not None and gain < self.min_gain:
            return Action("guess", top)

        return Action("ask", q)

    def ask(self, q: int, answer: str) -> None:
        qid = self.kb.questions[q].id
        cats = CATEGORY_QUESTIONS.get(qid)
        if cats is not None and answer in ("yes", "no"):
            keep = np.zeros(self.kb.n_characters, dtype=bool)
            for i in range(self.kb.n_characters):
                cat = self.kb.categories[i]
                in_cat = cat in cats
                is_other = cat == "other"
                keep[i] = ((in_cat if answer == "yes" else not in_cat) or is_other)
            self.belief.constrain(keep)
        else:
            self.belief.update(self.kb.column(q), answer)

        self.asked.append(q)
        self.history.append((q, answer))
        self.entropy_trace.append(self.belief.entropy())

    def record_guess(self, c: int, correct: bool) -> None:
        self.guesses += 1
        if correct:
            self.state = "won"
            return

        self.wrong.append(c)
        self.belief.rule_out(c, self.allowed_mask)

        if self.kind is not None and not self._candidates_left():
            self.exhausted = True
            self.state = "lost"
            return

        self.entropy_trace.append(self.belief.entropy())

        if self.n_asked >= self.limit:
            self.post_limit_wrong += 1
            if self.post_limit_wrong >= self.final_guesses:
                self.state = "lost"

        if len(self.wrong) >= self.max_wrong or self.belief.best(self.allowed_mask) is None:
            self.state = "lost"

    def available_question_pool(self) -> List[int]:
        return allowed_questions(self.belief.probs, self.kb, self.asked)
