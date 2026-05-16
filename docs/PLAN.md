# Execution Plan

Five working days. Each day has a single clear deliverable that can be demoed and tested independently. No day depends on a later day being "almost done."

## Day 1 — Waveform pipeline + 1D CNN autoencoder

**Goal:** turn the unused pressure CSV into a usable second anomaly signal.

**Deliverables**
- `src/waveform/loader.py` with a `load_pressure_waveforms(path)` function returning `(waveforms, cycle_ids)`.
- `src/waveform/autoencoder.py` with:
  - `WaveformAutoencoder` PyTorch module.
  - `train_autoencoder(waveforms, ...) -> trained_model`.
  - `score_waveforms(model, waveforms) -> per_cycle_mse`.
- `tests/test_waveform.py` with at least:
  - Loader returns expected shape on the real dataset.
  - AE forward pass produces output shape == input shape.
  - Synthetic perturbed signals get higher MSE than normal ones.
- Saved artifact: `models/waveform_ae.pt`.
- Saved figure: `reports/figures/waveform_reconstruction_examples.png` — 3 normal + 3 abnormal cycles with their reconstructions overlaid.

**Definition of done**
- Tests pass.
- Reconstruction figure visually shows clear deviation on abnormal cycles.
- Per-cycle MSE distribution has a recognisable right tail.

## Day 2 — Score fusion + held-out evaluation

**Goal:** prove multimodality actually adds value. This is the day the project becomes scientific.

**Deliverables**
- `src/waveform/fusion.py` with `fuse_scores(scalar_scores, waveform_scores) -> fused_df`.
- `src/evaluation/benchmark.py` computing:
  - Precision@k for k ∈ {5, 10, 20, 50}.
  - ROC-AUC vs `quality_deviation_flag`.
  - Ablation: scalar-only / waveform-only / fused.
- `reports/results.json` with all metrics.
- `reports/figures/`:
  - `score_distribution.png` — histograms of each score.
  - `roc_curves.png` — ROC overlay of three models.
  - `ablation_bars.png` — bar chart of precision@k for each model.

**Definition of done**
- Fused model beats either single-modality model on at least precision@10 and ROC-AUC.
- Numbers in `results.json` regenerate from `python -m src.evaluation.benchmark`.

## Day 3 — Counterfactual engine

**Goal:** prescription, not just detection.

**Deliverables**
- `src/explain/counterfactual.py` with `find_counterfactual(cycle, fused_model, target_risk=0.5, budget=50)`.
- Algorithm: gradient-free coordinate descent over IQR-fractions toward each feature's median.
- `tests/test_counterfactual.py`:
  - Synthetic cycle with one known abnormal feature → CF finds that feature.
  - CF respects the evaluation budget.
- Eval metric added to `results.json`: counterfactual success rate.

**Definition of done**
- For at least 70% of high-risk cycles, the CF reduces fused risk below 0.5 within 50 evaluations.
- Suggested changes are expressed in original physical units, not normalized scores.

## Day 4 — Local LLM Turkish operator diagnosis

**Goal:** the wow factor. Bridge ML output to shop-floor language.

**Deliverables**
- `src/explain/llm_diagnosis.py` with:
  - `OllamaDiagnoser(model="llama3.2", host="http://localhost:11434")`.
  - `diagnose(cycle_explanation) -> str` — returns a 2–3 sentence Turkish paragraph.
  - SHA-256 caching of `(prompt, model)` → response on disk under `reports/llm_cache/`.
  - `TemplateDiagnoser` fallback class with identical interface, used when Ollama is unreachable.
- Prompt template explicitly constrains the model to the listed signals and forbids inventing values.
- Manual faithfulness check on 20 cycles documented in `reports/llm_faithfulness_check.md`.

**Definition of done**
- The diagnosis paragraph mentions only signals present in the explanation tuple.
- Fallback path produces a coherent paragraph when Ollama is killed.
- Cache hit on repeated cycles is instant.

## Day 5 — Streamlit polish, report, demo

**Goal:** package everything for the jury.

**Deliverables**
- `app/streamlit_app.py` extended with a per-cycle drill-down panel:
  - Scalar values table.
  - Pressure waveform plot with AE reconstruction overlay.
  - Top-3 features bar chart.
  - Counterfactual suggestions table.
  - LLM diagnosis paragraph.
- 4 dashboard screenshots committed under `reports/figures/screenshots/`.
- `reports/REPORT.md` (or .docx scaffold) with the full academic structure listed in `docs/DEFENSE.md`.
- Updated top-level `README.md` reflecting the multimodal pipeline.

**Definition of done**
- Demo flow works end-to-end on a fresh CSV without manual intervention.
- All numbers in the report cite `reports/results.json`.

## Stop-loss rules

- If 1D CNN AE doesn't converge in two attempts, **drop to a 1D residual CNN classifier** trained on synthetic anomalies — still defensible, simpler.
- If Ollama is too slow on the demo machine, **set the template fallback as the default** and document the LLM path as an optional enhancement.
- If precision@k of fused < either single-modality model, **report it honestly** in the discussion section and analyze why. Negative results that are explained are still strong.

## Out of scope (do not start)

- Active learning UI.
- Drift detection.
- Docker.
- Rewriting `predict.py`.
- Multi-user support.
- More than 4 dashboard screenshots.
