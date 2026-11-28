# Gini — Guess Who I Am (Bayesian AI Genie)

A Python implementation of **Gini**, an Akinator-style Bayesian inference and expected information-gain agent trained on **50 Pakistani personalities, places, and dishes** across **61 domain-tagged attributes**.

## Project Structure

```text
guess-who-pakistan/
├── data/
│   └── raw/
│       ├── knowledge_table.csv
│       └── questions.csv
├── src/
│   ├── __init__.py
│   ├── knowledge_base.py
│   ├── belief.py
│   ├── selectors.py
│   ├── players.py
│   ├── session.py
│   ├── validate_data.py
│   └── simulate.py
├── tests/
│   └── test_core.py
├── app.py
├── requirements.txt
└── README.md
```

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Validate the knowledge base:**
   ```bash
   python -m src.validate_data
   ```

3. **Run automated unit & Bayesian invariant tests:**
   ```bash
   pytest -v
   ```

4. **Launch the Web UI (Streamlit):**
   ```bash
   streamlit run app.py
   ```

5. **Or play directly in your terminal (CLI):**
   ```bash
   python app.py --cli
   ```

6. **Run the Monte Carlo evaluation benchmark (InfoGain vs. Random):**
   ```bash
   python -m src.simulate --seed 42 --runs 10
   ```
