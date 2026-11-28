"""Knowledge base loader, persistence, and online character learning."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

P_MIN: float = 0.02
P_MAX: float = 0.98

CATEGORY_QUESTIONS = {
    "q01": {"person", "cricketer", "scientist"},
    "q02": {"place"},
    "q03": {"dish"},
}

KIND_MAP = {
    "cricketer": "person",
    "scientist": "person",
    "person": "person",
    "place": "place",
    "dish": "dish",
}

ANSWERS: Tuple[str, ...] = ("yes", "probably", "dont_know", "probably_not", "no")

ANSWER_VALUE = {
    "yes": 1.0,
    "probably": 0.75,
    "dont_know": 0.5,
    "probably_not": 0.25,
    "no": 0.0,
}

ANSWER_LABELS = {
    "yes": "Yes",
    "probably": "Probably",
    "dont_know": "Don't know",
    "probably_not": "Probably not",
    "no": "No",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_LEARNED_PATH = PROJECT_ROOT / "data" / "learned_characters.json"


def clip(value: float) -> float:
    """Clip probability into [P_MIN, P_MAX] to avoid zero-likelihood traps."""
    return float(np.clip(float(value), P_MIN, P_MAX))


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    applies_raw: str
    applies: Set[str]


class KnowledgeBase:
    """Stores P(answer = yes | entity c, question q) across entities and questions."""

    def __init__(
        self,
        names: Sequence[str],
        categories: Sequence[str],
        questions: Sequence[Question],
        table: np.ndarray,
        learned_path: Optional[Path] = DEFAULT_LEARNED_PATH,
    ) -> None:
        self.names: List[str] = list(names)
        self.categories: List[str] = list(categories)
        self.questions: List[Question] = list(questions)
        self.table: np.ndarray = np.clip(np.asarray(table, dtype=np.float64), P_MIN, P_MAX)
        self._base_names = {n.lower() for n in self.names}
        self._base_table = self.table.copy()
        self.learned_path = Path(learned_path) if learned_path is not None else None

    @classmethod
    def load(
        cls,
        data_dir: Path | str = DEFAULT_DATA_DIR,
        learned_path: Optional[Path | str] = DEFAULT_LEARNED_PATH,
    ) -> "KnowledgeBase":
        data_path = Path(data_dir)
        questions_file = data_path / "questions.csv"
        table_file = data_path / "knowledge_table.csv"

        questions: List[Question] = []
        with questions_file.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                applies_raw = (row.get("applies") or "person|place|dish").strip()
                questions.append(
                    Question(
                        id=row["id"].strip(),
                        text=row["text"].strip(),
                        applies_raw=applies_raw,
                        applies=set(applies_raw.split("|")),
                    )
                )

        names: List[str] = []
        categories: List[str] = []
        rows: List[List[float]] = []
        q_ids = [q.id for q in questions]

        with table_file.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                categories.append(row["category"].strip())
                names.append(row["name"].strip())
                rows.append([clip(float(row[qid])) for qid in q_ids])

        kb = cls(
            names=names,
            categories=categories,
            questions=questions,
            table=np.array(rows, dtype=np.float64),
            learned_path=Path(learned_path) if learned_path is not None else None,
        )
        kb._load_learned()
        return kb

    def _load_learned(self) -> None:
        if self.learned_path is None or not self.learned_path.exists():
            return
        try:
            payload = json.loads(self.learned_path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                return
            for item in payload:
                name = str(item.get("name", "")).strip()
                probs = item.get("probs")
                cat = str(item.get("category", "other")).strip() or "other"
                if not name or not isinstance(probs, list) or len(probs) != self.n_questions:
                    continue
                clipped_row = np.clip(np.asarray(probs, dtype=np.float64), P_MIN, P_MAX)
                idx = self.index_of(name)
                if idx is not None:
                    self.categories[idx] = cat
                    self.table[idx] = clipped_row
                else:
                    self.names.append(name)
                    self.categories.append(cat)
                    self.table = np.vstack([self.table, clipped_row])
        except Exception:
            pass

    def save_learned(self) -> None:
        if self.learned_path is None:
            return
        custom = []
        n_base = len(self._base_names)
        for i in range(self.n_characters):
            is_extra = i >= n_base
            modified = not is_extra and not np.allclose(self.table[i], self._base_table[i], atol=1e-4)
            if is_extra or modified:
                custom.append(
                    {
                        "name": self.names[i],
                        "category": self.categories[i],
                        "probs": [round(float(v), 3) for v in self.table[i]],
                    }
                )
        self.learned_path.parent.mkdir(parents=True, exist_ok=True)
        self.learned_path.write_text(json.dumps(custom, indent=2), encoding="utf-8")

    def reset_learned(self) -> None:
        if self.learned_path is not None and self.learned_path.exists():
            self.learned_path.unlink()

    @property
    def n_characters(self) -> int:
        return len(self.names)

    @property
    def n_questions(self) -> int:
        return len(self.questions)

    def kind(self, c: int) -> str:
        return KIND_MAP.get(self.categories[c], "other")

    def category_question_indices(self) -> List[int]:
        return [i for i, q in enumerate(self.questions) if q.id in CATEGORY_QUESTIONS]

    def probability(self, c: int, q: int) -> float:
        return float(self.table[c, q])

    def column(self, q: int) -> np.ndarray:
        return self.table[:, q].copy()

    def index_of(self, name: str) -> Optional[int]:
        target = name.strip().lower()
        for i, existing in enumerate(self.names):
            if existing.lower() == target:
                return i
        return None

    def add_character(
        self,
        name: str,
        history_pairs: Iterable[Tuple[int, str]],
        category: str = "other",
    ) -> dict:
        clean = name.strip()
        if not clean:
            raise ValueError("Name must not be empty")

        row = np.full(self.n_questions, 0.5, dtype=np.float64)
        if category != "other":
            matching = [i for i, cat in enumerate(self.categories) if cat == category]
            if matching:
                row = self.table[matching].mean(axis=0)

        answered = set()
        for q, label in history_pairs:
            row[q] = ANSWER_VALUE[label]
            answered.add(q)

        for q, question in enumerate(self.questions):
            cats = CATEGORY_QUESTIONS.get(question.id)
            if cats is not None and q not in answered and category != "other":
                row[q] = P_MAX if category in cats else P_MIN
                answered.add(q)

        row = np.clip(row, P_MIN, P_MAX)
        existing = self.index_of(clean)
        if existing is not None:
            for q in answered:
                self.table[existing, q] = clip(0.5 * self.table[existing, q] + 0.5 * row[q])
            self.save_learned()
            return {"index": existing, "existed": True}

        self.names.append(clean)
        self.categories.append(category)
        self.table = np.vstack([self.table, row])
        self.save_learned()
        return {"index": self.n_characters - 1, "existed": False}
