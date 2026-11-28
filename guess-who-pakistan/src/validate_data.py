"""Dataset integrity validator for questions.csv and knowledge_table.csv."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np

from .knowledge_base import DEFAULT_DATA_DIR, P_MAX, P_MIN, KnowledgeBase


def validate_knowledge_base(data_dir: Path | str = DEFAULT_DATA_DIR) -> List[str]:
    """Validate structural, domain-coverage, and probability-bound invariants."""
    errors: List[str] = []
    kb = KnowledgeBase.load(data_dir=data_dir, learned_path=None)

    if kb.n_questions != 61:
        errors.append(f"Expected 61 questions, found {kb.n_questions}")

    if kb.n_characters < 50:
        errors.append(f"Expected at least 50 base characters, found {kb.n_characters}")

    # Check domain coverage (25 questions per kind: person, place, dish)
    for domain in ("person", "place", "dish"):
        count = sum(1 for q in kb.questions if domain in q.applies)
        if count != 25:
            errors.append(f"Expected 25 questions for domain '{domain}', found {count}")

    # Check duplicate question IDs or entity names
    if len({q.id for q in kb.questions}) != kb.n_questions:
        errors.append("Duplicate question IDs detected in questions.csv")
    if len({n.lower() for n in kb.names}) != kb.n_characters:
        errors.append("Duplicate character names detected in knowledge_table.csv")

    # Check probability matrix bounds and finite values
    if not np.all(np.isfinite(kb.table)):
        errors.append("Non-finite (NaN/Inf) entries found in probability matrix")
    if float(kb.table.min()) < P_MIN - 1e-9 or float(kb.table.max()) > P_MAX + 1e-9:
        errors.append(
            f"Probability bounds violated: [{kb.table.min():.4f}, {kb.table.max():.4f}] outside [{P_MIN}, {P_MAX}]"
        )

    return errors


def main() -> int:
    errors = validate_knowledge_base()
    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1
    kb = KnowledgeBase.load(learned_path=None)
    print(
        f"[OK] Dataset validated: {kb.n_characters} entities x {kb.n_questions} questions "
        f"(bounds [{kb.table.min():.2f}, {kb.table.max():.2f}], 25 Qs/domain)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
