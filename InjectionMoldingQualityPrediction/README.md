# Factory Defect Intelligence for Injection Molding

A multimodal, explainable, prescriptive anomaly-detection system for plastic
injection molding cycle data. Three contributions stacked end-to-end:

1. **Multimodal anomaly fusion** — Isolation Forest on scalar cycle features
   *and* a 1D CNN autoencoder on high-resolution pressure waveforms,
   combined with rank-based fusion.
2. **Counterfactual prescriptions** — minimum process-parameter changes
   (in physical units) needed to bring a flagged cycle back to normal.
3. **Grounded Turkish operator diagnosis** — local Ollama LLM
   (`llama3.2`) rephrases the deterministic explanation tuple as a
   shop-floor paragraph, with a template fallback that never fails.

A Streamlit dashboard wraps all three for per-cycle drill-down.

## Demo dataset

`sc4t1m/scatimdata` (Bogedale et al., *Polymers* 2023, 15, 978).
[github.com/sc4t1m/scatimdata](https://github.com/sc4t1m/scatimdata)

1174 cycles, 18 scalar process signals + 2048-point pressure waveforms +
2 measured quality outputs (`part_weight`, `dimension_distance_a`). The
quality columns are held out — never used in training — so we can
evaluate anomaly scores against real measured deviations.

## Results

| Model | ROC-AUC vs held-out quality | P@5 | P@10 |
|---|---|---|---|
| Scalar (Isolation Forest) | 0.859 | 0.60 | 0.60 |
| Waveform (1D CNN autoencoder) | 0.811 | 0.20 | 0.10 |
| Fused (z-score) | 0.833 | 0.20 | 0.10 |
| **Fused (rank, w=0.5)** | **0.864** | 0.60 | 0.40 |
| Counterfactual success rate | **97.9%** (92/94 flagged cycles) | | |
| LLM faithfulness rate | **100%** (20/20 audited cycles) | | |

All numbers regenerate from `python -m scripts.run_evaluation`,
`scripts.evaluate_counterfactuals`, and `scripts.run_llm_faithfulness_check`.

## Architecture

```
                  ┌──────────────────────┐
   Scalar CSV  ──▶│  Isolation Forest    │──┐
                  └──────────────────────┘  │
                                            ├──▶ ┌──────────────────┐
   Pressure     ┌──────────────────────┐    │    │ Fused risk score │
   waveform   ─▶│  1D CNN Autoencoder  │────┘    │ (rank-based)     │
                └──────────────────────┘         └────────┬─────────┘
                                                          │
                                                          ▼
                                          ┌─────────────────────────┐
                                          │ Counterfactual engine   │
                                          │ (gradient-free          │──┐
                                          │  coordinate descent)    │  │
                                          └─────────────────────────┘  │
                                                                       ▼
                                                          ┌────────────────────────┐
                                                          │ Local LLM (Ollama)     │
                                                          │ Turkish operator       │
                                                          │ diagnosis              │
                                                          └────────────┬───────────┘
                                                                       ▼
                                                          ┌────────────────────────┐
                                                          │ Streamlit dashboard    │
                                                          └────────────────────────┘
```

## Repository layout

```
InjectionMoldingQualityPrediction/
├── app/streamlit_app.py            # Dashboard entry point
├── data/external/scatimdata/...    # Raw dataset
├── models/                         # Trained artifacts (waveform_ae.pt, etc.)
├── notebooks/                      # CRISP-DM exploration (legacy)
├── reports/
│   ├── REPORT.md                   # Full Turkish academic report
│   ├── figures/                    # ROC, ablation, sensitivity, waveform reconstruction
│   ├── figures/screenshots/        # Dashboard screenshots
│   ├── results.json                # Single source of truth for every number
│   └── llm_faithfulness_check.md   # 20-cycle LLM audit
├── scripts/
│   ├── train_waveform_ae.py        # Trains the 1D CNN AE
│   ├── run_evaluation.py           # Computes precision@k + ROC-AUC + ablation
│   ├── evaluate_counterfactuals.py # Measures CF success rate on real flagged cycles
│   ├── run_llm_faithfulness_check.py  # Audits LLM grounding
│   └── capture_screenshots.py      # Playwright capture of the running app
├── src/
│   ├── factory_mode.py             # Scalar IF + rule-based hypotheses
│   ├── waveform/                   # Loader, autoencoder, fusion
│   ├── explain/                    # Counterfactual + LLM diagnosis
│   └── evaluation/                 # Precision@k, ROC-AUC, ablation
├── tests/                          # 25 tests
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For the LLM diagnosis layer, install [Ollama](https://ollama.com) and pull
the small Turkish-capable model:

```bash
ollama pull llama3.2
```

If Ollama is not running, the dashboard automatically falls back to a
grammatically-correct Turkish template diagnoser.

## Train and evaluate

```bash
# Train the waveform autoencoder (~50s CPU)
python -m scripts.train_waveform_ae

# Run the full held-out evaluation
python -m scripts.run_evaluation

# Measure counterfactual success rate on real flagged cycles
python -m scripts.evaluate_counterfactuals

# Audit LLM grounding on 20 cycles
python -m scripts.run_llm_faithfulness_check
```

All scripts write to `reports/results.json` and `reports/figures/`.

## Run the dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open <http://localhost:8501>.

## Tests

```bash
python -m unittest discover tests
```

25 tests cover the loader, autoencoder shape and discrimination, fusion
robustness to heavy tails, counterfactual feature-targeting, LLM
fallback behavior, and cache hit-or-miss behavior.

## Documentation

- [reports/REPORT.md](reports/REPORT.md) — full academic report (Turkish).
- [reports/llm_faithfulness_check.md](reports/llm_faithfulness_check.md) — 20-cycle LLM audit.
- [../CLAUDE.md](../CLAUDE.md) — project entry point for any contributor.
- [../docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) — module-by-module design.
- [../docs/PLAN.md](../docs/PLAN.md) — 5-day execution plan.
- [../docs/DEFENSE.md](../docs/DEFENSE.md) — oral-exam Q&A preparation.

## Dashboard screenshots

| Section | Image |
|---|---|
| Full dashboard | `reports/figures/screenshots/01_full_dashboard.png` |
| Risk summary  | `reports/figures/screenshots/02_risk_summary.png` |
| Cycles to inspect | `reports/figures/screenshots/03_cycles_to_inspect.png` |
| Per-cycle drill-down | `reports/figures/screenshots/04_drilldown.png` |
| Turkish LLM diagnosis | `reports/figures/screenshots/05_llm_diagnosis.png` |
