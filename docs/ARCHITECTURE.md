# Architecture

## System diagram

```
                   ┌──────────────────────┐
   Scalar CSV  ───▶│  Isolation Forest    │──┐
                   │  src/factory_mode.py │  │
                   └──────────────────────┘  │
                                             ├──▶ ┌──────────────────┐
   Pressure       ┌──────────────────────┐   │    │ Fused risk score │
   waveform   ───▶│  1D CNN Autoencoder  │───┘    │  src/waveform/   │
   (2048 pts)     │  src/waveform/       │        │     fusion.py    │
                  └──────────────────────┘        └────────┬─────────┘
                                                           │
                                                           ▼
                                              ┌─────────────────────────┐
                                              │ Counterfactual engine   │
                                              │ src/explain/            │
                                              │   counterfactual.py     │──┐
                                              └─────────────────────────┘  │
                                                                           ▼
                                                              ┌────────────────────────┐
                                                              │ Local LLM (Ollama)     │
                                                              │ src/explain/           │
                                                              │   llm_diagnosis.py     │
                                                              │ Turkish operator text  │
                                                              └────────────┬───────────┘
                                                                           ▼
                                                              ┌────────────────────────┐
                                                              │ Streamlit dashboard    │
                                                              │ app/streamlit_app.py   │
                                                              └────────────────────────┘

   Held-out evaluation:  fused score  ──vs──  quality_deviation_flag
                         src/evaluation/benchmark.py
                         (precision@k, ROC-AUC, score correlation)
```

## Module responsibilities

### `src/factory_mode.py` (existing, kept lean)
Scalar pipeline only. Inputs: cycle-level CSV. Outputs: enriched DataFrame with `anomaly_risk_score`, `risk_level`, `predicted_process_status`, `top_abnormal_feature_*`, `inspection_hypothesis`, plus quality-deviation columns when quality columns are present.

Core function: `score_factory_anomalies(data, ...) -> (enriched_df, FactoryProfile, sklearn_Pipeline)`.

### `src/waveform/loader.py` (new)
Reads the wide-format pressure CSV. Wide format means rows = timesteps (2048), columns = cycle IDs (~1174). Loader transposes to `(n_cycles, 2048)` and returns:
- `waveforms: np.ndarray` shape `(n_cycles, n_timesteps)`
- `cycle_ids: np.ndarray` aligned with the column order

Handles comma-decimal European format and missing values.

### `src/waveform/autoencoder.py` (new)
Small 1D CNN autoencoder in PyTorch:
- Encoder: 4 conv blocks, channels `1 → 32 → 64 → 64 → 32`, kernel 7, stride 2, ReLU + BatchNorm.
- Bottleneck: flatten → linear → `latent_dim=32`.
- Decoder: mirror of encoder using `ConvTranspose1d`.
- Loss: MSE on the reconstructed waveform.

Training set: cycles whose scalar anomaly score is in the bottom 80% (presumed normal). Test signal: per-cycle MSE on the full set. Cycles with high reconstruction error = waveform anomalies.

CPU training target: under 5 minutes on a modern Mac.

### `src/waveform/fusion.py` (new)
Combines scalar and waveform anomaly scores:
1. Z-score normalize each.
2. Weighted sum. Default weight = 0.5; an alternative selects weight by maximizing Spearman correlation with `quality_deviation_score` on a held-out 30%.
3. Output: `fused_risk_score ∈ [0, 1]` after min-max scaling.

### `src/explain/counterfactual.py` (new)
For a single flagged cycle, finds the minimum-change perturbation that brings the fused risk score below a target threshold.

Algorithm: **gradient-free coordinate descent**.
- For each process feature, step toward its median in fractions of its IQR (e.g., 0.25, 0.5, 1.0 IQR).
- After each step, re-score the cycle.
- Greedily pick the feature whose change drops the risk the most.
- Stop when risk < threshold (default 0.5) or after 50 evaluations.

Returns a list of `(feature, original_value, suggested_value, delta)` records.

### `src/explain/llm_diagnosis.py` (new)
Generates an operator-facing Turkish paragraph for a flagged cycle.

Inputs (the *only* data the LLM ever sees):
- Top 3 abnormal features with values + high/low direction.
- Fused risk score and risk level.
- Counterfactual suggestions.
- The `inspection_hypothesis` tag.

Backend: `ollama` HTTP API at `http://localhost:11434`, model `llama3.2:latest`. Cached by SHA-256 hash of the prompt to avoid re-calls during demo. Falls back to a Turkish template string if Ollama is unreachable.

### `src/evaluation/benchmark.py` (new)
Held-out evaluation against the quality columns:
- **Precision@k** for k ∈ {5, 10, 20, 50}.
- **ROC-AUC** treating `quality_deviation_flag` as binary label.
- **Ablation**: scalar-only / waveform-only / fused.
- **Counterfactual success rate**: percentage of flagged cycles where the CF reduces risk below threshold within budget.

Writes `reports/results.json` and saves figures to `reports/figures/`.

### `app/streamlit_app.py` (extended)
Adds per-cycle drill-down:
- Scalar feature table (existing).
- Pressure waveform plot with autoencoder reconstruction overlaid (new).
- Top-3 abnormal features bar chart (existing, restyled).
- Counterfactual table (new).
- "🤖 Operatör için yorum" expander with the LLM paragraph (new).

## Data contracts

### Scalar pipeline input
A CSV with at least 3 numeric process columns. Cycle ID column optional. Quality columns (`weight`/`distanceA` or `part_weight`/`dimension_distance_a`) optional but enable held-out evaluation when present.

### Waveform pipeline input
A wide CSV where:
- Column 1 is `time` (decimal seconds, comma-decimal accepted).
- Remaining columns are cycle IDs, each holding the pressure value at that timestep.
- All cycles must share the same timestep grid.

### Fusion contract
Both scalar and waveform pipelines emit a `cycle_id`-indexed `pd.Series` of raw anomaly scores. Fusion aligns by `cycle_id`, drops cycles missing in either, and returns a `pd.DataFrame` with `scalar_score`, `waveform_score`, `fused_score`, `fused_risk_score`, `risk_level`.

### LLM contract
The LLM **never sees raw data**. Its input is a small JSON-like dict containing only the deterministic explanation tuple. This is the safety story: it cannot hallucinate values, only rephrase signals already produced.

## Versioning

Trained model artifacts go to `models/` with names that include their config (e.g., `waveform_ae_latent32_epochs20.pt`). `reports/results.json` records which artifact produced which numbers.
