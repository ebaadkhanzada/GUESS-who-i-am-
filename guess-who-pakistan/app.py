"""Streamlit web UI & CLI entrypoint for Gini — Guess Who I Am (AI Genie)."""

from __future__ import annotations

import argparse
import io
import csv
import numpy as np

from src.belief import Belief
from src.knowledge_base import ANSWERS, ANSWER_LABELS, P_MAX, P_MIN, KnowledgeBase
from src.players import HumanPlayer
from src.selectors import InfoGainSelector
from src.session import GameSession
from src.simulate import run_benchmark


def run_cli() -> None:
    """Interactive terminal mode when run with `python app.py --cli`."""
    kb = KnowledgeBase.load()
    print("=== Gini — Guess Who I Am (Pakistani Bayesian AI Genie) ===")
    print("Choose domain: [1] Person  [2] Place  [3] Dish  [4] Auto-Detect")
    choice = input("Selection (1-4): ").strip()
    kind_map = {"1": "person", "2": "place", "3": "dish"}
    kind = kind_map.get(choice, None)

    session = GameSession(kb, InfoGainSelector(), kind=kind)
    human = HumanPlayer()

    while session.state == "playing":
        step = session.next_action()
        if step.action == "end" or step.arg is None:
            break
        if step.action == "ask":
            q_text = kb.questions[step.arg].text
            ans = human.answer(q_text)
            session.ask(step.arg, ans)
        elif step.action == "guess":
            c_idx = step.arg
            correct = human.confirm_guess(
                kb.names[c_idx],
                kb.categories[c_idx],
                float(session.belief.probs[c_idx]),
            )
            session.record_guess(c_idx, correct)

    if session.state == "won":
        winner = session.top_guesses(1)[0]
        print(f"\nGini guessed {winner['name']} in {session.n_asked} questions!")
    else:
        print("\nYou outsmarted Gini! Teach Gini who/what you thought of:")
        name = input("Name (or press Enter to skip): ").strip()
        if name:
            cat = input("Category (person/cricketer/scientist/place/dish/other): ").strip() or "other"
            kb.add_character(name, session.history, category=cat)
            print(f"Learned '{name}'! Total entities: {kb.n_characters}.")


def run_streamlit_app() -> None:
    """Full 3-tab Streamlit web application mirroring the HTML prototype."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Gini — Guess Who I Am (AI Genie)", page_icon="🧞", layout="wide")

    if "kb" not in st.session_state:
        st.session_state.kb = KnowledgeBase.load()
    if "session" not in st.session_state:
        st.session_state.session = GameSession(st.session_state.kb, InfoGainSelector())
    if "phase" not in st.session_state:
        st.session_state.phase = "intro"
    if "target_hint" not in st.session_state:
        st.session_state.target_hint = None

    kb: KnowledgeBase = st.session_state.kb
    session: GameSession = st.session_state.session

    def reset_game(kind=None, exhaustive=False, hint=None):
        st.session_state.session = GameSession(
            kb, InfoGainSelector(), kind=kind, exhaustive_25=exhaustive
        )
        st.session_state.phase = "play" if hint or kind is not None else "intro"
        st.session_state.target_hint = hint

    st.title("🧞 Gini — Guess Who I Am (Mind-Reading AI)")
    tab_play, tab_kb, tab_sim = st.tabs(["Play Gini", "Knowledge Matrix", "Lab Stats & Self-Check"])

 
    with tab_play:
        phase = st.session_state.phase
        if phase == "intro":
            st.subheader("Salam! Think of something Pakistani...")
            st.caption("Pick a category to help Gini focus, or let him auto-detect from scratch.")
            exhaustive = st.checkbox("Ask all 25 questions before guessing", value=False)

            c1, c2, c3, c4, c5 = st.columns(5)
            if c1.button("🍛 A Dish", use_container_width=True):
                reset_game(kind="dish", exhaustive=exhaustive)
                st.rerun()
            if c2.button("✨ A Person", use_container_width=True):
                reset_game(kind="person", exhaustive=exhaustive)
                st.rerun()
            if c3.button("🏔️ A Place", use_container_width=True):
                reset_game(kind="place", exhaustive=exhaustive)
                st.rerun()
            if c4.button("🔮 Auto-Detect", type="primary", use_container_width=True):
                st.session_state.session = GameSession(kb, InfoGainSelector(), exhaustive_25=exhaustive)
                st.session_state.phase = "play"
                st.session_state.target_hint = None
                st.rerun()
            if c5.button("🎲 Random Secret", use_container_width=True):
                idx = int(np.random.default_rng().integers(0, kb.n_characters))
                k = kb.kind(idx)
                valid_k = k if k in ("person", "place", "dish") else None
                reset_game(kind=valid_k, exhaustive=exhaustive, hint=kb.names[idx])
                st.rerun()

        elif phase == "play":
            step = session.next_action()
            if step.action == "ask" and step.arg is not None:
                q_idx = step.arg
                q_obj = kb.questions[q_idx]
                st.progress(min((session.n_asked + 1) / 25.0, 1.0), text=f"Question {session.n_asked + 1} of 25")

                if st.session_state.target_hint:
                    hint_idx = kb.index_of(st.session_state.target_hint)
                    p_yes = kb.probability(hint_idx, q_idx) * 100 if hint_idx is not None else 50.0
                    st.info(f"Secret hint: **{st.session_state.target_hint}** • P(Yes) = {p_yes:.0f}%")

                st.markdown(f"### {q_obj.text}")
                cols = st.columns(5)
                for i, ans in enumerate(ANSWERS):
                    if cols[i].button(ANSWER_LABELS[ans], key=f"ans_{session.n_asked}_{ans}", use_container_width=True):
                        session.ask(q_idx, ans)
                        if session.state == "won":
                            st.session_state.phase = "won"
                        elif session.state == "lost":
                            st.session_state.phase = "learn"
                        st.rerun()

            elif step.action == "guess" and step.arg is not None:
                c_idx = step.arg
                prob = session.belief.probs[c_idx] * 100.0
                st.success(f"Aha! Gini is **{prob:.0f}%** confident...")
                st.markdown(f"## {kb.names[c_idx]} `({kb.categories[c_idx]})`")
                g1, g2 = st.columns(2)
                if g1.button("✅ Yes, that's it!", type="primary", use_container_width=True):
                    session.record_guess(c_idx, True)
                    st.session_state.phase = "won"
                    st.rerun()
                if g2.button("❌ Nope, keep going", use_container_width=True):
                    session.record_guess(c_idx, False)
                    if session.state == "lost":
                        st.session_state.phase = "learn"
                    st.rerun()

            with st.expander("Peek inside Gini's Mind (Live Bayesian Telemetry)", expanded=False):
                m1, m2, m3 = st.columns(3)
                init_h = session.entropy_trace[0]
                cur_h = session.entropy_trace[-1]
                eff = (max(init_h - cur_h, 0.0) / session.n_asked) if session.n_asked else 0.0
                m1.metric("Turn", f"{session.n_asked} / 25")
                m2.metric("Uncertainty (Entropy)", f"{cur_h:.2f} bits")
                m3.metric("Avg Info Gain / Q", f"{eff:.2f} bits" if session.n_asked else "—")

                top_df = pd.DataFrame(session.top_guesses(5))
                if not top_df.empty:
                    top_df["Confidence"] = (top_df["prob"] * 100).map(lambda x: f"{x:.1f}%")
                    st.dataframe(top_df[["name", "category", "Confidence"]], hide_index=True, use_container_width=True)

                st.line_chart(pd.DataFrame({"Shannon Entropy (bits)": session.entropy_trace}))

        elif phase == "won":
            winner = session.top_guesses(1)[0]
            st.balloons()
            st.success(f"Gini guessed **{winner['name']}** in just **{session.n_asked}** questions!")
            if st.button("Play Again", type="primary"):
                st.session_state.phase = "intro"
                st.session_state.session = GameSession(kb, InfoGainSelector())
                st.rerun()

        elif phase == "learn":
            st.warning("You outsmarted Gini! Teach Gini who or what you thought of:")
            with st.form("learn_form"):
                new_name = st.text_input("Name", value=st.session_state.target_hint or "")
                new_cat = st.selectbox("Category", ["person", "cricketer", "scientist", "place", "dish", "other"])
                submitted = st.form_submit_button("Teach Gini")
                if submitted and new_name.strip():
                    res = kb.add_character(new_name.strip(), session.history, category=new_cat)
                    st.success(
                        f"{'Updated' if res['existed'] else 'Learned'} **{new_name.strip()}**! "
                        f"Total entities: {kb.n_characters}."
                    )
                    st.session_state.phase = "intro"
                    st.session_state.session = GameSession(kb, InfoGainSelector())
                    st.rerun()
            if st.button("Skip & Play Again"):
                st.session_state.phase = "intro"
                st.session_state.session = GameSession(kb, InfoGainSelector())
                st.rerun()

  
    with tab_kb:
        st.subheader(f"Gini's Memory Matrix ({kb.n_characters} entities × {kb.n_questions} questions)")
        q_buf = io.StringIO()
        qw = csv.writer(q_buf)
        qw.writerow(["id", "text", "applies"])
        for q in kb.questions:
            qw.writerow([q.id, q.text, q.applies_raw])

        kt_buf = io.StringIO()
        kw = csv.writer(kt_buf)
        kw.writerow(["category", "name"] + [q.id for q in kb.questions])
        for i in range(kb.n_characters):
            kw.writerow([kb.categories[i], kb.names[i]] + [f"{v:.3f}" for v in kb.table[i]])

        d1, d2, d3 = st.columns(3)
        d1.download_button("Export questions.csv", q_buf.getvalue(), "questions.csv", "text/csv")
        d2.download_button("Export knowledge_table.csv", kt_buf.getvalue(), "knowledge_table.csv", "text/csv")
        if d3.button("Reset Learned Memory"):
            kb.reset_learned()
            st.session_state.kb = KnowledgeBase.load()
            st.rerun()

        df = pd.DataFrame(kb.table, columns=[q.id for q in kb.questions])
        df.insert(0, "Category", kb.categories)
        df.insert(0, "Entity", kb.names)
        st.dataframe(df, use_container_width=True, height=480)

   
    with tab_sim:
        st.subheader("Monte Carlo Evaluation Benchmark & Bayesian Invariant Check")
        s1, s2, s3 = st.columns(3)
        seed_val = int(s1.number_input("Seed", value=42, step=1))
        runs_val = int(s2.selectbox("Runs per Entity", [5, 10, 20], index=1))
        if s3.button("Run Benchmark", type="primary", use_container_width=True):
            with st.spinner("Running paired Monte Carlo trials..."):
                bench = run_benchmark(kb, noises=(0.0, 0.1, 0.2), runs_per_entity=runs_val, seed=seed_val)
                rows = []
                for group in bench:
                    for key, label in [("ig", "Information Gain"), ("random", "Random Baseline")]:
                        st_obj = group[key]
                        rows.append(
                            {
                                "Selector": label,
                                "Noise": f"{group['noise']*100:.0f}%",
                                "Games": st_obj["games"],
                                "Win Rate": f"{st_obj['success_rate']:.1f}%",
                                "Mean Qs (95% CI)": f"{st_obj['mean_q']:.2f} ({st_obj['ci_lo']:.2f}–{st_obj['ci_hi']:.2f})",
                                "Median Qs": st_obj["median_q"],
                                "Wilcoxon p-val": f"{group['wilcoxon']['p_value']:.2e}" if key == "ig" else "—",
                            }
                        )
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        st.divider()
        if st.button("Run AI Mathematical Self-Check"):
            b1 = Belief(kb.n_characters)
            before = b1.probs.copy()
            b1.update(kb.column(0), "dont_know")
            inv1 = float(np.max(np.abs(b1.probs - before))) < 1e-12

            sel2 = InfoGainSelector()
            q0 = sel2.select(Belief(kb.n_characters), kb, [])
            inv2 = q0 is not None and sel2.last_split is not None and abs(sel2.last_split[0] - 0.5) <= 0.15

            inv3 = float(kb.table.min()) >= P_MIN - 1e-9 and float(kb.table.max()) <= P_MAX + 1e-9

            st.write(f"- **Invariant 1 (`Don't know` leaves posterior unchanged):** {'✅ PASS' if inv1 else '❌ FAIL'}")
            st.write(f"- **Invariant 2 (Turn-1 InfoGain near-50/50 split):** {'✅ PASS' if inv2 else '❌ FAIL'}")
            st.write(f"- **Invariant 3 (KB bounded in [0.02, 0.98]):** {'✅ PASS' if inv3 else '❌ FAIL'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Gini in CLI or Streamlit mode.")
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal mode")
    args, _ = parser.parse_known_args()
    if args.cli:
        run_cli()
    else:
        run_streamlit_app()
