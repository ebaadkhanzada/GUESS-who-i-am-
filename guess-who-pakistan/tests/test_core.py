"""Automated unit tests and mathematical Bayesian invariant checks."""

from __future__ import annotations

import numpy as np

from src.belief import Belief
from src.knowledge_base import P_MAX, P_MIN, KnowledgeBase
from src.players import HumanPlayer, SimulatedPlayer
from src.selectors import InfoGainSelector
from src.session import GameSession
from src.simulate import simulate_single_game
from src.validate_data import validate_knowledge_base


def test_dataset_invariants():
    errors = validate_knowledge_base()
    assert errors == [], f"Dataset validation failed: {errors}"


def test_invariant_1_dont_know_leaves_posterior_unchanged():
    kb = KnowledgeBase.load(learned_path=None)
    belief = Belief(kb.n_characters)
    before = belief.probs.copy()
    belief.update(kb.column(0), "dont_know")
    assert np.max(np.abs(belief.probs - before)) < 1e-12


def test_invariant_2_turn_1_infogain_near_fifty_fifty_split():
    kb = KnowledgeBase.load(learned_path=None)
    selector = InfoGainSelector()
    belief = Belief(kb.n_characters)
    q0 = selector.select(belief, kb, [])
    assert q0 is not None
    assert selector.last_split is not None
    assert selector.last_gain is not None
    p_yes = selector.last_split[0]
    assert abs(p_yes - 0.5) <= 0.15
    assert selector.last_gain >= 0.85


def test_invariant_3_bounds_and_posterior_normalization():
    kb = KnowledgeBase.load(learned_path=None)
    assert float(kb.table.min()) >= P_MIN - 1e-9
    assert float(kb.table.max()) <= P_MAX + 1e-9

    belief = Belief(kb.n_characters)
    belief.update(kb.column(0), "yes")
    belief.update(kb.column(3), "probably_not")
    assert abs(float(belief.probs.sum()) - 1.0) < 1e-12


def test_invariant_4_domain_lock_isolates_other_kinds():
    kb = KnowledgeBase.load(learned_path=None)
    session = GameSession(kb, InfoGainSelector(), kind="dish")
    for i in range(kb.n_characters):
        if kb.kind(i) == "dish":
            session.belief.rule_out(i, session.allowed_mask)

    max_non_dish = max(
        float(session.belief.probs[i])
        for i in range(kb.n_characters)
        if kb.kind(i) != "dish"
    )
    assert max_non_dish == 0.0


def test_end_to_end_simulated_game_and_online_learning(tmp_path):
    learned_file = tmp_path / "learned.json"
    kb = KnowledgeBase.load(learned_path=learned_file)
    rng = np.random.default_rng(7)
    biryani_idx = kb.index_of("Karachi Biryani")
    assert biryani_idx is not None

    res = simulate_single_game(kb, "infogain", biryani_idx, noise=0.0, rng=rng)
    assert res.won is True
    assert res.questions <= 15

    # Test learning a brand-new entity
    added = kb.add_character("Nihari Nalli Special", [(2, "yes"), (14, "yes"), (17, "yes")], category="dish")
    assert added["existed"] is False
    assert kb.index_of("Nihari Nalli Special") is not None

    # Reload from disk to verify persistence
    kb_reloaded = KnowledgeBase.load(learned_path=learned_file)
    assert kb_reloaded.index_of("Nihari Nalli Special") is not None
