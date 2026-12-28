# Interpretability Results: Linear Probing, Correlation & Causal Interventions

Summary of ARENA 1.3.1 (Sections 1–3) experiments adapted to the 300M 18-layer Italian PavuLLMo models (`midtrain_best_model.pt` vs. `sft_best_model.pt`).

## Setup

- **Models**: `mid_best` (mid-train checkpoint, 18 layers, `d_model=768`) and `sft_best` (SFT checkpoint, same architecture).
- **Datasets** (2,060 Italian statements total; `traduzioni_it_en.csv` excluded since the model was trained on Italian only): `citta_regioni_it` (400), `citta_mondo_it` (400), `neg_citta_it` (400), `maggiore_di_it` (360), and `got_translated_it` (500).
- **0-shot linear probing** ([linear_probe.py](linear_probe.py)): No few-shot examples; extracts `resid_post` at layer 15 (bare statements for `mid_best`, single-turn `Sì/No` chat prompt for `sft_best`).
- **2-shot behavioral evaluation** ([eval_model.py](eval_model.py)): `Sì, No` order (`"Il fuoco è caldo."` → `Sì`, `"Il ghiaccio è caldo."` → `No`) using exact single whole-word tokens (`'Sì'`/`'No'` = `9199`/`2996` for SFT; `'▁sì'`/`'▁no'` = `3795`/`552` for mid-train).
- **MM causal intervention** ([causal_intervention.py](causal_intervention.py)): Mass-Mean (`MMProbe`) direction fit on paired `citta_mondo_it + neg_citta_it` at layer 15 (mirroring *The Geometry of Truth* / ARENA Cell 61), scaled by `projection_diff`, and added/subtracted across layers **10–15** at the two target token positions (`period` + `<assistant>` for SFT; last statement token + `period` for mid-train). Evaluated on held-out `citta_regioni_it`, `maggiore_di_it`, and `got_translated_it`.

*(SFT chat formatting matches `src/dataset/sft-dataset/tokenize_sft.py` via `src/pavullmo/chat.py`. Because the SFT pipeline kept diverse source system prompts and dropped ~25% of them, evaluations use `DEFAULT_SYSTEM_PROMPT`.)*

---

## 1. Linear Probing (0-Shot, Layer 15)

| Dataset | `mid_best` MM | `mid_best` LR | `sft_best` MM | `sft_best` LR |
| :--- | :---: | :---: | :---: | :---: |
| `citta_regioni_it` | 0.587 | 0.725 | 0.587 | **0.812** |
| `citta_mondo_it` | **0.762** | **0.938** | 0.675 | 0.837 |
| `neg_citta_it` | **0.875** | **0.962** | 0.738 | 0.887 |
| `maggiore_di_it` | 0.611 | 0.917 | **0.722** | **0.931** |
| `got_translated_it` | 0.500 | 0.590 | 0.490 | 0.580 |

Both models separate `citta_mondo_it` and `neg_citta_it` strongly within template, **but along opposite directions**:
- `sft_best`: `cos(MM) = -0.925`, `cos(LR) = -0.795` (LR transfer `0.125` / `0.112`).
- `mid_best`: `cos(MM) = -0.786`, `cos(LR) = -0.721` (LR transfer `0.100` / `0.162`).

| `mid_best` | `sft_best` |
| :---: | :---: |
| ![mid_best layer sweep](results/mid_best/layer_sweep.png) | ![sft_best layer sweep](results/sft_best/layer_sweep.png) |
| ![mid_best generalization matrix](results/mid_best/generalization_matrix.png) | ![sft_best generalization matrix](results/sft_best/generalization_matrix.png) |

---

## 2. Behavioral Evaluation (2-Shot `Sì/No` vs. `sì/no`)

| Dataset | `mid_best` AUROC | `mid_best` bias | `sft_best` AUROC | `sft_best` bias |
| :--- | :---: | :---: | :---: | :---: |
| **overall** (acc / pred-true) | 0.498 (0.495 / 0.961) | +0.660 | **0.542** (0.501 / 0.004) | -0.502 |
| `citta_regioni_it` | 0.497 | +1.069 | **0.649** | -0.444 |
| `citta_mondo_it` | 0.546 | +0.942 | **0.746** | -0.454 |
| `got_translated_it` | 0.522 | +0.402 | **0.592** | -0.485 |
| `neg_citta_it` | 0.488 | +0.751 | 0.282 | -0.419 |
| `maggiore_di_it` | 0.366 | +0.148 | 0.355 | -0.733 |

SFT lifts logit ranking substantially on affirmative geography (`citta_mondo_it`: `0.746`, `citta_regioni_it`: `0.649`) while inverting on `neg_citta_it` (`0.282`) and `maggiore_di_it` (`0.355`). Ending the 2-shot prompt on `No` keeps raw accuracy near `0.50` due to negative logit bias (`-0.502`).

| `mid_best` | `sft_best` |
| :---: | :---: |
| ![mid_best confusion matrix](results/mid_best/model_confusion_matrix_2shots_si_no.png) | ![sft_best confusion matrix](results/sft_best/model_confusion_matrix_2shots_si_no.png) |
| ![mid_best roc curve](results/mid_best/model_roc_curve_2shots_si_no.png) | ![sft_best roc curve](results/sft_best/model_roc_curve_2shots_si_no.png) |

---

## 3. Probe–Answer Correlation & MM Causal Intervention

| Model & Dataset | Probe AUROC | Pearson `r` / Spearman `ρ` | True `P_diff` (None / Add / Sub) | False `P_diff` (None / Add / Sub) | NIE `Add→F` / `Sub→T` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mid_best` overall | 0.542 | +0.698* / +0.641* | +0.2191 / +0.2189 / +0.2193 | +0.2239 / +0.2237 / +0.2240 | -0.0002 / +0.0002 |
| `mid_best` `citta_regioni_it` | 0.638 | +0.028 / +0.107 | +0.4279 / +0.4279 / +0.4278 | +0.4289 / +0.4289 / +0.4287 | +0.0001 / -0.0001 |
| `mid_best` `maggiore_di_it` | 0.555 | -0.152 / -0.332 | +0.0513 / +0.0509 / +0.0516 | +0.0764 / +0.0761 / +0.0767 | -0.0004 / +0.0003 |
| `mid_best` `got_translated_it` | 0.540 | +0.008 / -0.002 | +0.1729 / +0.1727 / +0.1731 | +0.1661 / +0.1659 / +0.1663 | -0.0002 / +0.0002 |
| `sft_best` overall | 0.538 | +0.350 / +0.364 | -0.2517 / -0.2541 / -0.2493 | -0.2607 / -0.2631 / -0.2583 | -0.0024 / +0.0024 |
| `sft_best` `citta_regioni_it` | **0.700** | **+0.520 / +0.545** | -0.2001 / -0.2024 / -0.1977 | -0.2238 / -0.2261 / -0.2215 | -0.0023 / +0.0023 |
| `sft_best` `maggiore_di_it` | 0.428 | +0.325 / +0.322 | -0.3605 / -0.3626 / -0.3585 | -0.3226 / -0.3246 / -0.3206 | -0.0020 / +0.0021 |
| `sft_best` `got_translated_it` | 0.522 | +0.056 / +0.047 | -0.2146 / -0.2173 / -0.2118 | -0.2456 / -0.2483 / -0.2429 | -0.0027 / +0.0028 |

*\*`mid_best`'s high overall correlation is a Simpson's-paradox cross-dataset offset; within each individual dataset, correlation is near zero.*

Because `citta_mondo_it` and `neg_citta_it` point in nearly opposite directions, pairing them cancels ~80% of the MM vector (`||d||`: `3.55 → 0.68` in `sft_best`, `6.51 → 2.09` in `mid_best` — roughly 0.1% of the layer-15 residual-stream norm), leaving almost no negation-invariant truth direction to steer.

| `mid_best` | `sft_best` |
| :---: | :---: |
| ![mid_best probe-answer correlation](results/mid_best/probe_answer_correlation_mm.png) | ![sft_best probe-answer correlation](results/sft_best/probe_answer_correlation_mm.png) |
| ![mid_best causal intervention](results/mid_best/causal_intervention_mm.png) | ![sft_best causal intervention](results/sft_best/causal_intervention_mm.png) |

---

## Key Takeaways

- **Within-dataset correlation appears after SFT, not in mid-train**: `sft_best` correlates clearly with the probe on `citta_regioni_it` (`r=+0.520`, `ρ=+0.545`) and even tracks the inverted `maggiore_di_it` scores (`r=+0.325`), whereas `mid_best` shows near-zero within-dataset correlation.
- **Causal interventions fail under the negation-controlled MM direction**: Intervening on residual-stream activations at the two target token positions across layers 10–15 yields only tiny, slightly inverted shifts (`±0.0024` in `sft_best`, `±0.0002` in `mid_best`), because the opposing `citta_mondo_it` and `neg_citta_it` directions cancel out rather than isolating a negation-aware truth feature.
- **Correlation ≠ causation**: While SFT introduces observational correlation between the probe projection and the model's `Sì`/`No` logits on geography, we find no causal evidence that a negation-invariant truth direction drives the model's outputs, since perturbing along the controlled MM direction fails to produce a meaningful positive shift in predictions.
