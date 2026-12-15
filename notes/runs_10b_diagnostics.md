# 10B Pretraining Runs: Tight Diagnostic Summary

Comparison of the four 300M-class (18-block, `d=768`, GQA 6:3, `qk_norm=true`, `split_qkv_projections=true`, standard Pre-Norm, `muon_adamw` with `match_rms_adamw`, WSD) 10B-token runs:

- `tokv2_300m_alr4e-3_10b` (`lr=4e-3`, `mwd=0.05`, `fw2hq_full_v2`, `diagnostics_interval=30`, `activation_probe_interval=0`) — final val `2.5754` (v2 val)
- `eos_w3_10b_alr4e-3_mwd0.05` (`lr=4e-3`, `mwd=0.05`, `fw2hq_full`, `diagnostics_interval=100`, `activation_probe_interval=250`) — final val `2.5221`
- `eos_w3_10b_jlr1.2e-2_mwd0.05` (`lr=1.2e-2`, `mwd=0.05`, `fw2hq_full`) — final val `2.5216`
- `eos_w3_10b_jlr1.2e-2_tscaled_mwd0.008` (`lr=1.2e-2`, `mwd=0.008`, `fw2hq_full`) — final val `2.5236`

---

## 1. Spikiness in `grad_x_weight_norm`, Norms, and QKV

- **Spikes are 100% in single-batch `||g||`, not in `||w||` or updates.** Step-to-step relative jitter on `tokv2` (steps 500–7500, med/p95): `block_norm` `w_norm` `0.02% / 0.17%` vs `g*w` `35% / 158%`; `final_norm` `w_norm` `0.23% / 0.84%` vs `g*w` `43% / 212%`; `attention_qkv` `w_norm` `0.14% / 1.7%` vs `g*w` `7.7% / 20%`. Post-warmup gradient clipping is `0.0%` across all four runs.
- **Norm parameters sit in Edge-of-Stability (EoS):** On `tokv2`, `preconditioned_directional_sharpness` is `1.19` (`block_norm`), `1.38` (`final_norm`, p95 `2.45`, 14% of steps `> 2`), and `1.43` (`qk_norm`, p95 `2.00`), with `same_batch_grad_cosine` of `-0.65` to `-0.72` (the gradient flips sign every step). `eos/adamw_precond_sharpness_ratio` is `2.35` median (`4.03` p95) on `tokv2` — ~2× higher than `eos_w3_10b_alr4e-3_mwd0.05` (`1.13`).
- **Low-dimensionality + activation outliers:** `final_norm` (768 params) and `block_norm` (36×768 params) aggregate across all 131k tokens/batch, so batch-to-batch activation outliers (reaching `300–757×` RMS in the `eos_w3` runs) hit their gradients directly.
- **`attention_qkv` spikes are driven by `V` (`r = 0.99`):** `Q` and `K` are immediately normalized by `q_norm`/`k_norm` (tight `g*w`, CV `0.09–0.18`). `V` has no norm after it, carries attention-sink/outlier-token signal straight into the residual stream, has a 3–5× larger `g*w` (`9.62` vs `3.28` for Q and `1.95` for K), and dominates the `attention_qkv` rollup.
- **Sampling-density visual artifact on `tokv2`:** `diagnostics_interval = 30` (vs `100` in `eos_w3`) is 3.3× denser, making identical underlying high-frequency variance look visually spikier in TensorBoard (`block_norm` CV is `0.677` on `tokv2` vs `0.654` on `eos_w3_10b_alr4e-3_mwd0.05`).

---

## 2. Q vs K & V Scale Under GQA 2:1 + Muon

- **Frobenius norm (`Q > K, V`):** `q_proj` is `(768, 768)` while `k_proj`/`v_proj` are `(384, 768)` (half the parameters, so $\sqrt{2} \approx 1.414\times$ baseline Frobenius ratio). Observed step-7500 ratios are `Q/K ≈ 1.29×`, `Q/V ≈ 1.15–1.21×`.
- **Per-element RMS (`V > K > Q`):** Normalizing by $\sqrt{\text{numel}}$ reverses the order in every run (e.g., `alr4e-3` at step 7500: `Q=0.161`, `K=0.176` [+9%], `V=0.192` [+19%]).
  - Under Muon (`match_rms_adamw`), Newton-Schulz equalizes per-step `u_rms` across Q/K/V, so equilibrium `w_rms` against weight decay is governed by **directional coherence across steps**.
  - Because each K/V head sums gradients from 2 query heads under GQA, `K` has higher `consecutive_update_cosine` (`0.68` vs `0.63`) and `grad_update_cosine` (`0.24–0.26` vs `0.16–0.19`) → ~9–10% higher `w_rms` than `Q`.
  - `V` gets both GQA gradient summing **and** has no QK-norm after it (growing $\|W_V\|$ directly increases attention output magnitude), pushing `V` to the highest `w_rms` (+16–23% over `Q`).

---

## 3. Residual Growth Across the Four Runs

| Run (step 7500 → final) | `layer_0/rms` | `layer_18/rms` | `residual_growth_ratio` | `max_spikiness` | `final_norm` `w_rms` | `ffn_output` `w_rms` |
|---|---:|---:|---:|---:|---:|---:|
| `tokv2_300m_alr4e-3_10b` | *(no probe)* | *(~500 → 405 proxy)* | *(~1,700× → 1,300×)* | — | `0.448 → 0.454` | `0.199 → 0.191` |
| `eos_w3_10b_alr4e-3_mwd0.05` | `0.29 → 0.32` | `500 → 405` | `1,708× → 1,286×` | `233 → 300` | `0.450 → 0.450` | `0.200 → 0.192` |
| `eos_w3_10b_jlr1.2e-2_mwd0.05` | `0.84 → 0.90` | `1,079 → 851` | `1,288× → 943×` | `404 → 461` | `0.128 → 0.147` | `0.349 → 0.300` |
| `eos_w3_10b_jlr1.2e-2_tscaled_mwd0.008` | `0.86 → 0.93` | **`11,030 → 12,090`** | **`12,800× → 13,040×`** | **`693 → 757`** | `0.170 → 0.186` | `0.775 → 0.778` |

- **Root causes:**
  1. Standard Pre-Norm (`x + sublayer(RMSNorm(x))`) feeds unit-RMS inputs into every sublayer regardless of `||x||`, so output-projection norms (`c_proj`, `w2`) compound across depth.
  2. Although `gpt_scaled` initializes `c_proj`/`w2` small (`0.003`), Muon's scale-invariant orthogonalized steps rapidly grow `ffn_output`/`attention_output` RMS 50–250× (`0.19` at `4e-3`, `0.35` at `1.2e-2 / mwd 0.05`, `0.78` at `1.2e-2 / mwd 0.008`). At `mwd=0.008`, `block_norm` also drifts up to `1.38`, so `layer_18/rms` never saturates and reaches `12,090`.
  3. `decay_embeddings = false` lets `embeddings` grow 15–44× (`0.02 → 0.31–0.88`), forcing `final_norm` to collapse (`1.0 → 0.13–0.45`) to keep `logits_rms ≈ 5`.
- **What works / what was already ruled out (from 1.6B sweeps):**
  - **Hyperball (`eos_hyperball_summary_16793.csv`) — not a good trade:** Crushed residual growth (`layer_18/rms = 1.6`, `residual_growth = 6.1×`), but lost **+0.0285 nats** on the *same* tokenizer (`val_end = 2.8038` vs `2.7753`, a real ~15–20% compute-efficiency loss, unlike a tokenizer change). Meanwhile `block_norm` drifted up to `1.86` fighting the pinned `0.0033` output-projection radius, and norm EoS was unchanged (`block_norm` `1.47`, `final_norm` `1.93`, `adamw_precond_sharpness_ratio = 3.14`).
  - **`adjust_lr_fn = "original"` (`eos_p4b_muon_orig_jlr1.2e-2_mwd0.05`) — much cleaner trade:** Cut `layer_18/rms` by **60×** (`29.4` vs `1,743`), `residual_growth` by **59×** (`91×` vs `5,370×`), `max_spikiness` (`212` vs `343`), and `plat_nm_g2_pct` (`4.0%` vs `50–80%`), with `block_norm` steady at `1.02` and only **+0.0039 nats** (`2.7792` vs `2.7753`) — without any LR re-tuning.
  - **Promising upstream architectural fix:** Post-sublayer RMSNorm (**Peri-LN / OLMo-2 style**) or residual scaling ($1/\sqrt{2L}$ / LayerScale). Note: `decay_embeddings = true` is **not** recommended with tied embeddings because decoupled WD shrinks rare-token embeddings toward zero and degrades tail logits.

---

## 4. Muon vs AdamW Behavior, Planned Pretrain Changes & Open Questions

- **Muon stays sub-EoS and drives ~90% of descent:** `preconditioned_directional_sharpness = 0.32–0.49` across all four runs. At `1.2e-2 / mwd 0.05`, Muon's equilibrium norm self-scales by $\sim\sqrt{3}\times$ (`2971 → 5768`), keeping relative step `u/w` moderate (`0.0064`). At `mwd=0.008`, Muon's norm grows to `10,570`, which *lowers* its effective relative step `u/w` to `0.0035` (slower than `4e-3`) — explaining why `tscaled` had lower mid-run val loss (`2.629` @7500) but slightly worse final val loss after WSD decay (`2.5236` vs `2.5216`).
- **Norm LR (`norm_lr_multiplier`) is a downstream patch, not an upstream fix:** In the 1.6B sweeps (`eos_norm_wd_summary_norm_wd_16595.csv`, `ratio_nlm_16596.csv`), lowering `norm_lr_multiplier` (`1.0 → 0.5 → 0.33`) partially reduced `plat_nm_g2_pct` (`79% → 29–42%`) but **did not exit EoS** (`plat_sNm_mean` stayed `~1.58`, `plat_cg_nrm ≈ -0.86`, `plat_hess_all` rose `12.8 → 22.8` via EoS self-stabilization) and hurt 1.6B val loss by `+0.003–0.008` nats.
- **Next pretrain changes to test:**
  1. **First directional probe (decoupled Muon/AdamW LR):** `optimizer.lr = 0.006`, `optimizer.muon.lr_multiplier = 2.0` (`muon_lr = 0.012`), `optimizer.muon.weight_decay = 0.05`, and **enable `logging.activation_probe_interval = 250`** (was `0` on `tokv2`). Cleanly isolates halving AdamW LR while holding Muon LR at the 10B winner (`0.012`).
  2. **Follow-up aggressive Muon probe (if #1 improves or matches):** `optimizer.lr = 0.006`, `optimizer.muon.lr_multiplier = 3.0` (`muon_lr = 0.018`), `optimizer.muon.weight_decay = 0.067` (holds `muon_lr * mwd ≈ 0.0012`).
  3. **Architectural follow-up for residual growth:** Peri-LN (post-sublayer RMSNorm) or $1/\sqrt{2L}$ / LayerScale residual scaling — and/or LR-tuning `adjust_lr_fn = "original"`.
- **Open questions to keep tracking:**
  1. Does `final_norm` EoS (`precond_dir_sharpness ~ 1.4–2.1`) persist even when residual growth is tamed (as seen in `muon_orig` and Hyperball), because `final_norm` shrinks to counter un-decayed tied-embedding growth? If so, is it benign or does logit soft-capping / z-loss / untying embeddings help at 10B+?
  2. Does `tokv2` (`fw2hq_full_v2`) have genuinely higher `adamw_precond_sharpness_ratio` (`2.35` vs `1.13`) due to the v2 tokenizer's token-frequency distribution, and does `lr = 0.006` with `muon_lr_mult = 2.0` bring it down?
  3. At 10B scale, does `adjust_lr_fn = "original"` (tuned slightly higher in LR to offset its smaller `c_proj`/`w2` scale) close its `+0.0039` 1.6B gap while keeping residual growth 60× lower?

---

## 5. Follow-up Run: `tokv2_300m_periln_alr6e-3_mlr2x_mwd0.05_10b`

**Result:** **-0.0095 nats better** on `fw2hq_full_v2_val` (`2.5659` vs `2.5754` for `tokv2_300m_alr4e-3_10b`; plateau `2.743` @7500, cooldown drop `-0.1768`).

- **Residual & activation health (massive win even at `muon_lr=0.012`):**
  - `layer_18/rms`: `47.2` (9–18× lower than `407` / `855`)
  - `residual_growth_ratio`: `110.6×` (~10× lower than `1,291×` / `947×`)
  - `coord_check/cum_delta_h_ratio_mean`: `5.41` (100–200× lower than `538` / `1,066`)
  - `max_spikiness`: `99.7` (3–4.6× lower than `301` / `465`)
  - `attention/sink_pos0_mean`: `0.072` (nearly 2× lower than `0.127` / `0.145`)
  - `embeddings` RMS stayed at `0.46` (vs `0.87` at `jlr=1.2e-2`), `final_norm` stayed at `0.50` (vs `0.15`), and `attention_value` `g*w` CV dropped `0.30 → 0.15`.
- **Two caveats observed:**
  1. **`block_norm` grew to `1.47` RMS and drove `train/gradient_norm` spikes** (p95 `0.508`, max `0.990`, vs `0.102` / `0.138` on `tokv2_alr4e-3`; `block_norm` `g*w` CV `1.06`, `precond_dir_sharpness = 1.61`, `adamw_precond_sharpness_ratio = 2.62`, p95 `7.39`). Because `post_attn_norm`/`post_ffn_norm` have zero WD and ran at `norm_lr = 0.006`, they absorbed the sublayer-gain pressure and sat deeper in EoS.
  2. **`attention/max_logit_global` rose to `46.0`** (vs `24.4` at `4e-3`, `37.0` at `1.2e-2`), even though `sink_pos0_mean` stayed low (`0.072`).
- **Answers to open questions:**
  - `final_norm` stayed healthier (`0.50` vs `0.15`), confirming decoupling AdamW LR (`6e-3` vs `1.2e-2`) prevented `final_norm` collapse, though `final_norm` `s_pre` (`1.48`) still sits near EoS.
  - `tokv2`'s high `adamw_precond_sharpness_ratio` (`2.62`) persisted — next lever if we want to damp `block_norm` spikes without hurting Muon is testing `norm_lr_multiplier = 0.5` (`norm_lr = 0.003`) or small WD on `post_*_norm` specifically.

---

## 6. `261213` 2.5B Ablations (`ab01`–`ab03`, `ab05`)

| Run (2.52B tok, 2400 steps, `fw2hq_full_v2`) | `val_end` (Δ vs `ab01`) | `layer_18/rms` | `res_growth` | `block_norm` `w_rms` / `g*w` CV | `final_norm` `w_rms` / `s_pre` p95 | `adamw` EoS peak (med) | `z_loss` final |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ab01` (`periln_base`, `ones`, `ffn_bias=T`, `z=0`, `nlm=1.0`) | `2.76410` (`0`) | `21.5` | `103.9×` | `1.17` / `0.57` | `0.54` / `4.71` | `6.20` (`2.01`) | `239.2` |
| **`ab02` (`periln_clean`, `gpt_scaled`, `ffn_bias=F`, `z=1e-4`, `nlm=1.0`)** | **`2.76096` (`-0.00314`)** | **`8.77`** | **`44.6×`** | **`0.74` / `0.15`** | **`0.71` / `2.58`** | **`5.14`** (`2.88`) | **`66.4`** |
| `ab03` (`periln_clean` + `nlm=0.5`) | `2.76500` (`+0.00090`) | `5.68` | `29.8×` | `0.73` / `0.14` | `0.64` / `3.84` | `8.85` (`4.90`) | `66.6` |
| `ab05` (`block_attnres_clean`) | *OOM at step 0 eager EoS* | — | — | — | — | — | — |

- **Clear winner: `ab02` (`periln_clean`, `nlm=1.0`).** Beats `ab01` by `-0.00314` nats at 2.5B while cutting `block_norm` `g*w` CV **3.8×** (`0.57 → 0.15`), `layer_18/rms` **2.5×** (`21.5 → 8.77`), early `mean_sublayer_ratio` **4×** (`1.77 → 0.45`), `final_norm` `s_pre` p95 nearly **2×** (`4.71 → 2.58`), `z_loss` **3.6×** (`239 → 66`), and eliminating the FFN-bias AdamW group completely.
- **Rule out `nlm = 0.5` (`ab03`):** Hurt val loss by `+0.00404` nats vs `ab02` and triggered EoS self-stabilization (`adamw_precond_sharpness_ratio` jumped `2.88 → 4.90`, peak `8.85`). Keep `norm_lr_multiplier = 1.0`.
- **`ab05` (`block_attnres`) OOM root cause:** Our DDP `use_autograd_grad` fix resolved the `norm.weight marked ready twice` error, but `BlockAttnResGate.forward` only enables activation checkpointing `if self.training`, which is `False` during the eager EoS probe (`self.model.eval()`), blowing past 265 GiB at `batch_size = 128`. Fix: check `torch.is_grad_enabled()` instead of `self.training` in `BlockAttnResGate.forward` (and/or use `batch_size=64, grad_accum_steps=2`).

---

## 7. `261214` Results: Full 10B `ab02` + 2.5B `ab04` & Fixed `ab05` (`block_attnres`)

### Full 10B (`fw2hq_full_v2`, 9737 steps)
| Run | `val_end` (Δ vs `tokv2_4e-3`) | `layer_18/rms` (`growth`) | `max_logit` (`L0`) | `grad_norm` p95 / max | `blk_norm` `w_rms` / `g*w` med | `adamw` EoS med / peak | `lse` (`z_loss`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tokv2_300m_alr4e-3_10b` | `2.57545` (`0`) | *(no probe)* | *(no probe)* | `0.102 / 0.138` | `0.92 / 4.1` | `2.35 / 5.04` | *(no probe)* |
| `tokv2_300m_periln_alr6e-3_mlr2x_mwd0.05_10b` | **`2.56586` (`-0.0096`)** | `47.2` (`110.6×`) | `46.0` (`46.0`) | `0.508 / 0.990` | `1.47 / 26.9` | `2.62 / 11.82` | `15.09` (`0`) |
| **`261214_ab02_periln_clean_alr6e-3_mlr2x_10b`** | **`2.56846` (`-0.0070`)** | **`24.7` (`61.0×`)** | **`23.4` (`18.9`)** | **`0.319 / 0.576`** | **`0.98 / 14.1`** | **`1.26 / 2.72`** | **`6.19` (`47.6`)** |

- `261214_ab02` (4× B300, `grad_accum=2`) cured **every** stability issue from the earlier Peri-LN 10B run: AdamW EoS peak dropped **4.3×** (`11.82 → 2.72`, med `1.26`), Layer-0 `max_logit` dropped **2.4×** (`46.0 → 18.9`), `layer_18/rms` halved (`47.2 → 24.7`), `block_norm` stayed dead-on `0.98` RMS, `grad_norm` max dropped `0.99 → 0.58`, and `lse` dropped `15.1 → 6.2`, at a tiny `+0.0026` nat trade-off (from `z_loss=1e-4` regularization).

### Complete 2.5B Matrix (`fw2hq_full_v2`, 2400 steps)
| Run | `val_end` (Δ vs `ab01`) | `layer_18/rms` (`growth`) | `sink_pos0` | `adamw` EoS med / peak | Verdict |
|---|---:|---:|---:|---:|---|
| `ab01` (`periln_base`) | `2.76410` (`0`) | `21.5` (`103.9×`) | `0.0644` | `2.01 / 6.20` | Baseline |
| `ab02` (`periln_clean`) | `2.76096` (`-0.0031`) | **`8.77` (`44.6×`)** | `0.0761` | `2.88 / 5.14` | Best Peri-LN |
| `ab03` (`periln_clean` + `nlm=0.5`) | `2.76500` (`+0.0009`) | `5.68` (`29.8×`) | `0.0693` | `4.90 / 8.85` | Ruled out |
| `ab04` (`periln_clean` + `mlr=3x, mwd=0.075`) | `2.78925` (`+0.0252`) | `6.81` (`35.7×`) | `0.1041` | `4.86 / 8.16` | Ruled out (`mlr=3x` too high) |
| **`ab05` (`block_attnres_clean`, `peri_ln=F`)** | **`2.75134` (`-0.0128`)** | `255.4` (`1,213×`) | **`0.0118`** | `5.36 / 14.60` | **Massive loss win (-0.0096 vs `ab02`)!** |

- **Key next hypothesis:** `block_attnres` + `peri_ln=true` (`peri_ln_init=gpt_scaled`) composes out of the box in `model.py` and could combine `ab05`'s `-0.010` nat loss win and near-zero attention sinks (`0.0118`) with `ab02`'s bounded residual growth (`~25` vs `255`) and calm AdamW sharpness (`1.26` vs `5.36`).
