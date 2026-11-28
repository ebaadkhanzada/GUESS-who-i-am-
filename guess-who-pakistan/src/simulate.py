"""Monte Carlo evaluation benchmark comparing InfoGainSelector vs. RandomSelector."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

from .knowledge_base import KnowledgeBase
from .players import SimulatedPlayer
from .selectors import InfoGainSelector, RandomSelector
from .session import GameSession

LIMIT = 25


@dataclass
class TrialResult:
    char_idx: int
    won: bool
    questions: int
    guesses: int
    entropy_trace: np.ndarray


def simulate_single_game(
    kb: KnowledgeBase,
    selector_type: str,
    secret_idx: int,
    noise: float,
    rng: np.random.Generator,
    limit: int = LIMIT,
) -> TrialResult:
    selector = InfoGainSelector() if selector_type == "infogain" else RandomSelector(rng=rng)
    session = GameSession(kb, selector, limit=limit)
    player = SimulatedPlayer(kb=kb, secret_idx=secret_idx, noise=noise, rng=rng)

    for _ in range(500):
        step = session.next_action()
        if step.action == "end" or session.state != "playing":
            break
        if step.action == "ask" and step.arg is not None:
            session.ask(step.arg, player.answer(step.arg))
        elif step.action == "guess" and step.arg is not None:
            session.record_guess(step.arg, player.confirm_guess(step.arg))

    trace = list(session.entropy_trace[: limit + 1])
    while len(trace) <= limit:
        trace.append(0.0 if session.state == "won" else trace[-1])

    return TrialResult(
        char_idx=secret_idx,
        won=(session.state == "won"),
        questions=session.n_asked,
        guesses=session.guesses,
        entropy_trace=np.asarray(trace, dtype=np.float64),
    )


def bootstrap_mean_ci(
    values: Sequence[float],
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.sort(arr[idx].mean(axis=1))
    lo = float(means[int(0.025 * (n_boot - 1))])
    hi = float(means[int(0.975 * (n_boot - 1))])
    return (lo, hi)


def paired_wilcoxon_test(
    ig_results: Sequence[TrialResult],
    rnd_results: Sequence[TrialResult],
    n_chars: int,
) -> Dict[str, float | int]:
    ig_by_char = [[] for _ in range(n_chars)]
    rnd_by_char = [[] for _ in range(n_chars)]
    for r in ig_results:
        ig_by_char[r.char_idx].append(r.questions)
    for r in rnd_results:
        rnd_by_char[r.char_idx].append(r.questions)

    diffs = []
    improved = 0
    for c in range(n_chars):
        if not ig_by_char[c] or not rnd_by_char[c]:
            continue
        d = float(np.mean(rnd_by_char[c]) - np.mean(ig_by_char[c]))
        if d > 1e-9:
            improved += 1
        diffs.append(d)

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    if np.all(np.abs(diffs_arr) <= 1e-9):
        return {"p_value": 1.0, "chars_improved": improved, "total_chars": n_chars}

    stat = wilcoxon(diffs_arr, alternative="greater", zero_method="wilcox")
    return {
        "p_value": float(stat.pvalue),
        "chars_improved": improved,
        "total_chars": n_chars,
    }


def summarize_trials(results: Sequence[TrialResult], rng: np.random.Generator, limit: int = LIMIT) -> dict:
    n = len(results)
    wins = sum(1 for r in results if r.won)
    qs = np.array([r.questions for r in results], dtype=np.float64)
    gs = np.array([r.guesses for r in results], dtype=np.float64)
    ci_lo, ci_hi = bootstrap_mean_ci(qs, rng, n_boot=1000)

    hist = np.zeros(limit + 1, dtype=int)
    for q in qs.astype(int):
        hist[min(q, limit)] += 1

    mean_entropy = np.mean([r.entropy_trace for r in results], axis=0)
    return {
        "games": n,
        "success_rate": (wins / n) * 100.0,
        "mean_q": float(qs.mean()),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "median_q": float(np.median(qs)),
        "mean_g": float(gs.mean()),
        "hist": hist,
        "mean_entropy_curve": mean_entropy,
    }


def run_benchmark(
    kb: KnowledgeBase,
    noises: Sequence[float] = (0.0, 0.1, 0.2),
    runs_per_entity: int = 10,
    seed: int = 42,
) -> List[dict]:
    rng = np.random.default_rng(seed)
    output = []
    for noise in noises:
        ig_trials: List[TrialResult] = []
        rnd_trials: List[TrialResult] = []
        for c_idx in range(kb.n_characters):
            for _ in range(runs_per_entity):
                ig_trials.append(simulate_single_game(kb, "infogain", c_idx, noise, rng))
                rnd_trials.append(simulate_single_game(kb, "random", c_idx, noise, rng))

        output.append(
            {
                "noise": noise,
                "ig": summarize_trials(ig_trials, rng),
                "random": summarize_trials(rnd_trials, rng),
                "wilcoxon": paired_wilcoxon_test(ig_trials, rnd_trials, kb.n_characters),
            }
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Monte Carlo benchmark for Gini Bayesian AI.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    parser.add_argument("--runs", type=int, default=10, help="Paired trials per entity (default: 10)")
    parser.add_argument(
        "--noise",
        type=float,
        nargs="+",
        default=[0.0, 0.1, 0.2],
        help="Noise flip rates to evaluate (default: 0.0 0.1 0.2)",
    )
    args = parser.parse_args()

    kb = KnowledgeBase.load(learned_path=None)
    results = run_benchmark(kb, noises=args.noise, runs_per_entity=args.runs, seed=args.seed)

    print(f"=== Gini Monte Carlo Benchmark (seed={args.seed}, runs/entity={args.runs}) ===")
    for row in results:
        ig = row["ig"]
        rnd = row["random"]
        wx = row["wilcoxon"]
        print(f"\nNoise: {row['noise']*100:.0f}% ({ig['games']} paired games)")
        print(
            f"  InfoGain : Win={ig['success_rate']:5.1f}% | Mean Qs={ig['mean_q']:.3f} "
            f"[{ig['ci_lo']:.2f}, {ig['ci_hi']:.2f}] | Median={ig['median_q']:.1f} | Guesses={ig['mean_g']:.3f}"
        )
        print(
            f"  Random   : Win={rnd['success_rate']:5.1f}% | Mean Qs={rnd['mean_q']:.3f} "
            f"[{rnd['ci_lo']:.2f}, {rnd['ci_hi']:.2f}] | Median={rnd['median_q']:.1f} | Guesses={rnd['mean_g']:.3f}"
        )
        print(
            f"  Wilcoxon : p={wx['p_value']:.4e} ({wx['chars_improved']}/{wx['total_chars']} entities improved)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
