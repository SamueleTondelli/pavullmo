# Edge-of-Stability Sweep Comparison & Plotting Plan

This document specifies how to build a reproducible, self-contained analysis and figure suite comparing:
1. **Teammate baseline grid** (`/home/carruc/repos/pavizz/300m_sweep`, 36 runs across 12 `(lr, mwd)` configs × 3 `awd` values)
2. **EoS Sweep v1** (`/home/carruc/repos/pavizz/eos-sweep`, 17 `eos_*` runs across Phases `1A`, `2`, `1B`, `1C`)
3. **Phase-3 Norm-LR + Scaled-MWD Sweep (optional)** (`eos_p3*` runs once downloaded from Curiosity `lr_norm_wd_sweep.sbatch`, via `--v2-dir` or merged into `--eos-dir`)

Any engineer or follow-up session can implement the plotting script directly from this specification without prior conversation context.

---

## 1. Input Directories & Run-Name Conventions

### 1.1 Teammate `300m_sweep` (36 runs)
- **Root:** `/home/carruc/repos/pavizz/300m_sweep` (or CLI `--team-dir`)
- **TensorBoard events:** `<root>/<run_name>/tensorboard/`
- **Run regex:**
  ```regex
  ^300m_cur_bs128x8_1\.6b_([0-9.e-]+)lr_([0-9.]+)mwd_([0-9.]+)awd$
  ```
- **Grid parameters:**
  - `lr` (`optimizer.lr`, coupled with `muon.lr_multiplier=1.0`, `norm_lr_multiplier=1.0`): `{2.5e-3, 3e-3, 3.5e-3, 4e-3}`
  - `mwd` (`optimizer.muon.weight_decay`): `{0.05, 0.1, 0.2}`
  - `awd` (`optimizer.adamw.weight_decay`): `{0.05, 0.1, 0.2}`
- **Critical replicate rule:** Because `kind = "muon_adamw"`, `model.canon_layers = false`, and `optimizer.adamw.decay_embeddings = false`, `adamw/group_0` has **0 parameters**. Varying `awd` is therefore a pure **GPU-nondeterminism replicate** (verified replicate `std(val1596) = 0.00018–0.00065` nats across all 12 `(lr, mwd)` cells). Aggregate every `(lr, mwd)` cell as **3-replicate mean ± std**; never present `awd` as an active hyperparameter.

### 1.2 EoS Sweep v1 (`eos-sweep`, 17 runs)
- **Root:** `/home/carruc/repos/pavizz/eos-sweep` (or CLI `--eos-dir`)
- **Exclusion filter:** Ignore non-sweep directories (e.g., `smoke_300m_ddp`, `smoke_300m_ddp_resume`); load only `eos_*` directories (optionally read `config.toml` inside each run directory to double-check parsed hyperparameters).
- **Groups (from `scripts/curiosity/lr_eos_sweep.sbatch`):**
  - `phase1a` (decoupled Muon ceiling, `adamw_lr=0.004, nlm=1.0, mwd=0.05`):
    `eos_p1a_alr4e-3_mlr{1.0,1.5,2.0,3.0,4.0,6.0,8.0}x_mwd0.05` (7 runs)
  - `phase2` (coupled joint LR, `mlr=1.0, nlm=1.0, mwd=0.05`):
    `eos_p2_jlr{6e-3,8e-3,1.2e-2,1.6e-2}_mwd0.05` (4 runs)
  - `phase1b` (constant `muon_lr × mwd = 2.0e-4` at `adamw_lr=0.004`):
    `eos_p1b_alr4e-3_mlr{2.0x_mwd0.025, 4.0x_mwd0.0125, 8.0x_mwd0.00625}` (3 runs)
  - `phase1c` (high `mwd=0.2` at `adamw_lr=0.004`, stored inside `PHASE1B_RUNS`):
    `eos_p1c_alr4e-3_mlr{2.0,4.0,8.0}x_mwd0.2` (3 runs)

### 1.3 Phase-3 Sweep (`eos_p3*`, optional up to 16 runs)
- **Root:** Optional CLI `--v2-dir` (or scanned inside `--eos-dir` if placed there)
- **Run regex / `config.toml`:** Parse `eos_p3{a,b,c}_*` using each run's saved `config.toml` (`optimizer.lr`, `optimizer.muon.lr_multiplier`, `optimizer.norm_lr_multiplier`, `optimizer.muon.weight_decay`) rather than relying solely on rounded directory labels (`nlm0.33` is `0.3333`, `nlm0.17` is `0.1667`, `nlm0.083` is `0.0833`).

---

## 2. Methodological Rules & Verified Scalar Inventory

### 2.1 Anchor Calibration & Cross-Sweep Offset
Both sweeps share one exact hyperparameter configuration: `lr=0.004, muon.lr_multiplier=1.0, norm_lr_multiplier=1.0, mwd=0.05, BS=128×8, total_steps=1596, WSD 80/20`.
- Teammate 3-rep anchor vs. EoS `eos_p1a_alr4e-3_mlr1.0x_mwd0.05`:
  - `val/loss @ 1596`: `2.67383 ± 0.00029` vs. `2.78448` (`+0.11064` nats constant offset from the `fineweb2-hq-filter` vs. `fw2hq_full_*` split)
  - `diagnostics/parameter_norm`: `2120.0` vs. `2115.6` (`-0.21%`)
  - `diagnostics/embedding_norm`: `407.0` vs. `411.4` (`+1.08%`)
  - `train/clip_fraction`: `0.0222` vs. `0.0219`
  - Late-plateau `gradient_groups/norms`: `0.0115` vs. `0.0121` (`1.5%` vs. `1.6%` of `||g||²`)
- **Plotting rule:** Whenever `300m_sweep` and `eos-sweep` losses appear on the same panel, plot **`Δval = val - anchor_val(sweep)`** (relative to each sweep's own `0.004 / mwd=0.05` anchor), OR explicitly shift teammate curves by `+0.11064` nats and label `"Teammate (+0.11064 split offset)"`. Never compare raw cross-sweep `validation/loss` without this adjustment.

### 2.2 Step Windows & Transient Trap
All completed 1-epoch runs share `total_steps = 1596`, `warmup_steps = 219`, and `decay_fraction = 0.2` (WSD cooldown begins after step `1320`; evaluations run every `149` steps plus `1596`: `149, 298, 447, 596, 745, 894, 1043, 1192, 1341, 1490, 1596`).
- **Pre-cooldown validation:** `step 1192`
- **Final validation:** `step 1596`
- **Cooldown drop:** `val(1192) - val(1596)`
- **Steady plateau window:** `steps 300..1260` (strictly post-warmup, pre-cooldown)
- **Late plateau window (for gradient shares / norms):** `steps 900..1260`
- **CRITICAL GUARDRAIL:** Do **NOT** use full-run `max(eos/taylor_overshoot_ratio)` or full-run `min(momentum/muon/grad_momentum_cosine)` when characterizing steady-state EoS! In `eos-sweep`, global `kap_max` (`1.43–1.69`) and negative `min(grad_momentum_cosine)` (`-0.184`) occurred during **early warmup (`steps 30–150`)** or **late cooldown (`steps 1470–1560`)**. Always compute steady-state means/peaks inside `300..1260`.

### 2.3 Verified TensorBoard Scalar Tags
- **Shared (present in ALL 36 `300m_sweep` + 17 `eos-sweep` runs — 31 tags total):**
  - `validation/loss`, `train/loss`, `train/gradient_norm`, `train/learning_rate`, `train/muon_learning_rate`, `train/norm_learning_rate`, `train/clip_fraction`, `train/gradient_clipped`, `train/tokens_per_second`, `train/tokens_seen`
  - `diagnostics/parameter_norm`, `diagnostics/parameter_rms`, `diagnostics/embedding_norm`
  - `gradient_groups/{norms,embeddings,attention_qkv,attention_query,attention_key,attention_value,attention_output,ffn_input_gate,ffn_output}`
- **EoS v1+ only (+256 tags, logged at `diag=30`, `eos=30`, `hess=150` plus step `1` and `1596`):**
  - Directional EoS & overshoot: `eos/taylor_overshoot_ratio`, `eos/preconditioned_directional_sharpness`, `eos/same_batch_grad_cosine`, `eos/directional_sharpness`, `eos/first_order_descent`, `eos/optimizers/{muon,adamw}/{preconditioned_directional_sharpness,same_batch_grad_cosine}`, `eos/groups/{norms,embeddings,attention_qkv,attention_query,attention_key,attention_value,attention_output,ffn_input_gate,ffn_output}/{preconditioned_directional_sharpness,same_batch_grad_cosine}`
  - Hessian power iteration: `eos/hessian_lambda_max`, `eos/hessian_muon_lambda_max`, `eos/hessian_adamw_precond_lambda_max`, `eos/adamw_precond_sharpness_ratio`, `eos/adamw_aeos_threshold`
  - Update geometry & cosines: `diagnostics/consecutive_grad_cosine`, `diagnostics/consecutive_update_cosine`, `optimizer/{all,muon,adamw}/{parameter_norm,update_norm,angular_step,grad_update_cosine}`, `parameter_groups/{norms,embeddings,attention_qkv,attention_query,attention_key,attention_value,attention_output,ffn_input_gate,ffn_output}/{parameter_norm,update_norm,angular_step,consecutive_grad_cosine,grad_update_cosine}`
  - Momentum / AdamW SNR: `momentum/muon/{grad_momentum_cosine,consecutive_grad_cosine,momentum_to_grad_norm}`, `momentum/adamw/{grad_exp_avg_cosine,consecutive_grad_cosine,snr_rms}`, `momentum/adamw_groups/{norms,embeddings}/{grad_exp_avg_cosine,exp_avg_to_grad_norm,snr_rms,effective_lr_rms}`
- **Wave 1+/longer-run optional tags (present when newer telemetry is enabled):**
  - Norm sub-groups: `gradient_groups/{qk_norm,block_norm,final_norm}` and `parameter_groups/{qk_norm,block_norm,final_norm}/*`
  - Scale invariances: `invariances/*/grad_x_weight_norm`
  - Coordinate check, activations, and attention sinks: `activation/{residual_growth_ratio,max_spikiness,logits_centered_rms,logits_logsumexp_mean}`, `coord_check/{step_delta_h_ratio_mean,cum_delta_h_ratio_mean}`, `attention/{max_logit_global,sink_pos0_mean,sink_head_frac_0.1,sink_head_frac_0.3,sink_vnorm_ratio,bos_midseq_mass}`

### 2.4 Wave 0 & Phase-3 Empirical Findings (Critical Context for Figures 4 & 5)
- **No DeFazio cooldown spike at 1.6B tokens (`eos-sweep`):** Across all checked EoS v1 runs, `train/gradient_norm` dropped **3–4×** during WSD cooldown (`1320..1596`, e.g., `0.0497 → 0.0134` at `lr=0.012` and `0.0528 → 0.0138` at `lr=0.016`) with **`0.0%` cooldown clipping** (`gt_maxCD = 0.078–0.150`). Include a cooldown-tail ratio check (`gt_end / gt_plat` and cooldown clipping rate) so 1.6B behavior can be contrasted directly against 10B-token runs where `T · η · λ ≫ 1`.
- **`Q` vs. `K` vs. `V` asymmetry (`300..1260`):** Unnormalized `attention_value` (`V`) carries >90% of `attention_qkv` squared gradient norm (`g_V = 0.0121–0.0744` vs `g_Q = 0.0027–0.0102`, `g_K = 0.0021–0.0085`) and drives `attention_qkv`'s high oscillation and sharpness (`sPr_V = 1.30–1.69`, `sb_V = -0.77..-0.85`, `cg_V = -0.83..-0.89`), whereas `qk_norm`-normalized `Q` and `K` stay calmer (`sPr_Q = 0.63–0.79`, `sPr_K = 0.87–0.97`, `sb_Q/K = -0.55..-0.72` across Anchor and Phase 2).
- **Phase-3 causal findings (`norm_lr_multiplier` vs. scaled `mwd`):**
  - Cutting `norm_lr_multiplier < 1` **hurt monotonically** at every coupled LR `0.012 → 0.032` (`+0.0076..+0.0127` nats worse), **doubled–tripled** `plat_hess_all` (`8–13 → 22–23`), and failed to lower `sNm_mean` (`~1.56–1.73`) — confirming adaptive EoS self-stabilization (`λ_max ∝ 1/η`) and refuting the norm-throttling hypothesis.
  - Scaling `mwd` down at `nlm=1.0` improved `lr=0.016` (`2.77758 → 2.77585`, pre-cooldown `-0.01681` nats) and kept `lr=0.032, nlm=1.0, mwd=0.015` (`2.78208`) better than the `0.004` anchor (`2.78448`); even `0.048` completed without diverging.
  - Muon satisfies the norm-decay relaxation law `||W||(T) ∝ (1/λ) * (1 - exp(-T·η·λ))`: across `lr ∈ {0.024, 0.032, 0.048}` at fixed `η·λ = 4.8e-4`, `end_pnorm × mwd` held invariant within `3%` (`217.3`, `216.5`, `211.1`) and `plat_mu_ang` stayed locked at `9.14–9.32 mrad`.
  - Meanwhile `muon.lr_multiplier > 1.0` hurt, while `mlr ∈ {0.75, 1.0}` won (`2.78255` vs `2.78991` at `0.012`).

---

## 3. Script & Output Architecture

- **Target script:** `notes/eos_sweep_analysis/plot_sweep_comparison.py`
- **Output directory default:** `notes/eos_sweep_analysis/` (save every figure at **200 DPI `.png` AND `.svg`**, following `notes/muon_analysis/analyze_sweep.py` style: `matplotlib.use("Agg")`, `axes.spines.top = False`, `axes.spines.right = False`, `layout="constrained"`, consistent Okabe-Ito / ColorBrewer palette).
- **CLI interface:**
  ```text
  --team-dir PATH     Default: /home/carruc/repos/pavizz/300m_sweep
  --eos-dir PATH      Default: /home/carruc/repos/pavizz/eos-sweep
  --v2-dir PATH       Optional Phase-3 directory (e.g. eos_p3* runs)
  --out-dir PATH      Default: notes/eos_sweep_analysis
  --cache-json PATH   Optional JSON cache path (default: <out-dir>/summary.json)
  --from-cache        Skip TensorBoard loading and regenerate plots from cache JSON (<2s)
  ```
- **Extracted `summary.json` schema:**
  - `metadata`: run counts, anchor values, computed split offset (`+0.11064`), plateau windows.
  - `team_cells`: keyed by `(lr, mwd)` -> `awd` replicates, mean/std of `val1192`, `val1596`, `cd_drop`, `pnorm`, `enorm`, `g_norm`, `g_tot`, `nm_g2_pct`, plus downsampled `val_curve`.
  - `eos_runs`: keyed by `run_name` -> parsed config (`lr`, `mlr`, `nlm`, `mwd`, `phase`), `val1192`, `val1596`, `cd_drop`, `clip_frac`, plateau (`300..1260`) & late-plateau (`900..1260`) aggregates for every metric needed across Figures 1–5, plus time-series arrays (`steps`, `vals`) for step-trajectory panels and Hessian probe steps.

---

## 4. Figure Specifications

### Figure 1: `fig1_anchor_and_coupled_lr.{png,svg}` — Cross-Sweep Calibration & WSD Cooldown Reversal (2×2)
1. **Panel (0, 0) — Anchor Parity & Constant Split Offset (`lr=0.004, mlr=1.0x, mwd=0.05`):**
   - Step trajectory (`steps 149..1596`): `validation/loss` of teammate 3-rep mean ± std band vs. `eos_p1a_alr4e-3_mlr1.0x_mwd0.05` vs. offset-corrected teammate (`+0.11064`).
   - Inset (top-right): `eos_val - team_val` over steps `447..1596` showing flat `+0.107..+0.112` band and annotated telemetry cost (`+58 s` wall time / `-3.4%` tok/s, `-0.21%` end `pnorm`).
2. **Panel (0, 1) — Stitched Coupled LR Curve (`mwd=0.05`, `mlr=1.0x`, `lr = 0.0025 → 0.016`):**
   - X-axis: Coupled LR (`log` scale, teammate `2.5e-3..4e-3` + EoS anchor `4e-3` + Phase 2 `6e-3..1.6e-2`; include Phase-3 `nlm=1.0` / `nlm<1.0` overlay if present).
   - Y-axis: `Δval = val - val(4e-3 anchor)` for **both** pre-cooldown (`step 1192`, dashed) and final (`step 1596`, solid, with teammate replicate error bars).
   - Annotation: Call out the **cooldown ranking reversal** — `lr=0.012` is `+0.00698` nats *worse* at step `1192` yet **`-0.00925` nats better** at step `1596` (`cd_drop = 0.15075` vs `0.13452`).
3. **Panel (1, 0) — Validation Trajectories Across Coupled LR (`steps 447..1596`):**
   - Plot offset-aligned teammate (`2.5e-3`, `4e-3`) + Phase 2 (`6e-3`, `8e-3`, `1.2e-2`, `1.6e-2`). Shade WSD cooldown (`steps 1320..1596`) so crossing trajectories during cooldown are visually unmistakable.
4. **Panel (1, 1) — Coupled (`Phase 2`) vs. Decoupled Muon (`Phase 1A`) at Matched `muon_lr`:**
   - Dual-panel or twin-axis vs. `muon_lr ∈ {0.004, 0.006, 0.008, 0.012, 0.016, 0.024, 0.032}`:
     - Primary curves: `Δval1596` for `Phase 1A` (monotonically worse `+0.0067 → +0.0355`) vs `Phase 2` (`-0.0040 → -0.00925`), annotating **`-0.02185` nats gap at `muon_lr=0.012`**.
     - Secondary dashed / inset metric: final `enorm / pnorm` ratio (`0.194 → 0.045` collapse in `Phase 1A` vs balanced `0.194 → 0.241` in `Phase 2`).

### Figure 2: `fig2_decay_product_law.{png,svg}` — The Unified `muon_lr × mwd` Weight-Decay Law (1×3)
1. **Panel (0, 0) — Master Collapse on `muon_lr × mwd` (`log` X-axis):**
   - Scatter + connected iso-`mwd` / iso-`lr` lines for **all 12 teammate cells** (`mwd=0.05/0.1/0.2` at `lr=2.5e-3..4e-3`) + **`Phase 1A`**, **`Phase 1B`** (const `2e-4`), **`Phase 1C`** (`mwd=0.2`), and **`Phase 2`**.
   - Y-axis: `Δval1596` vs each sweep's anchor.
   - Shaded green band at `2e-4..6e-4` (sweet spot) and vertical dashed red line at **`8.0e-4`** (over-decay onset explaining both teammate `4e-3 × 0.20` and our `1.6e-2 × 0.05`).
2. **Panel (0, 1) — Muon Angular Step (`mrad`) vs. `muon_lr` (`steps 300..1260` mean):**
   - Three curves (`Phase 1B` flat `8.61–8.65 mrad`, `Phase 1A` rising `8.46 → 12.11 mrad`, `Phase 1C` exploding `12.04 → 21.93 mrad`) plus `Phase 2` overlay (`8.46 → 9.92 mrad`). Proves constant `muon_lr × mwd` preserves equilibrium weight norm and rotational step size.
3. **Panel (0, 2) — Paired 2D Heatmaps (`Δval1596`):**
   - Side-by-side small heatmaps or split axes: (left) Teammate `(lr ∈ 2.5e-3..4e-3) × (mwd ∈ 0.05..0.20)` showing the `0.004` crossover to `mwd=0.05`; (right) EoS `(mlr ∈ 1x..8x at alr=4e-3) × (mwd ∈ const-2e-4, 0.05, 0.20)` annotated with exact `Δval1596` values.

### Figure 3: `fig3_rmsnorm_eos_bottleneck.{png,svg}` — Why RMSNorm Blocks Coupled LR ≥ `0.012` (2×2)
1. **Panel (0, 0) — Plateau `preconditioned_directional_sharpness` by Parameter Group Across `Phase 2` (`0.004 → 0.016`):**
   - Grouped bars / connected markers (`300..1260` mean as solid circle, `300..1260` max as open triangle) for `norms`, `muon`, `embeddings`, and `global`.
   - Horizontal dashed red line at **`2.0` (classical EoS)** showing `norms` alone crossing `2.0` (`1.916 → 2.008 → 2.037 → 2.147`, mean `1.55–1.70`) while Muon and Embeddings sit at `0.52–0.71`.
2. **Panel (0, 1) — Step Trajectories of `sNm` vs. `sMu` (`steps 30..1596`):**
   - Plot `eos/groups/norms/preconditioned_directional_sharpness` (solid) vs `eos/optimizers/muon/preconditioned_directional_sharpness` (dashed) for `lr ∈ {0.004, 0.008, 0.012, 0.016}`, with horizontal `2.0` reference line and shaded plateau window `300..1260`.
3. **Panel (1, 0) — Late-Plateau Gradient Energy Share (`||g_group||² / ||g_total||²`, `900..1260`):**
   - Teammate `2.5e-3 → 4e-3` + EoS Anchor `4e-3` + `Phase 2` `6e-3 → 1.6e-2` stacked area or multi-line shares (`norms`, `embeddings`, `attention_qkv`, `ffn+attO`).
   - Annotate RMSNorm share exploding **`0.5% → 1.5%/1.6% → 10.2% → 59.8% → 59.0% → 88.4%`** despite accounting for ~`0.03%` of parameters.
4. **Panel (1, 1) — Quantitative Period-2 AdamW Fixed-Point Signature on RMSNorms:**
   - Multi-metric normalized or 2-sub-panel view across coupled LR `0.004 → 0.016`:
     - `momentum/adamw_groups/norms/exp_avg_to_grad_norm` (`0.126 → 0.075`) with horizontal dashed theory line at `(1 - β₁)/(1 + β₁) = 0.0526` for `β₁ = 0.9` alternating gradients `g_t = (-1)^t v`, alongside flat embeddings (`0.085–0.086`).
     - `momentum/adamw_groups/norms/grad_exp_avg_cosine` (`+0.507 → +0.777`), `parameter_groups/norms/consecutive_grad_cosine` (`-0.810 → -0.862`), and `momentum/adamw_groups/norms/snr_rms` (`0.144 → 0.119`).

### Figure 4: `fig4_group_oscillation_and_hessian.{png,svg}` — Split EoS, Q/K/V & Hessian Structure (2×2)
1. **Panel (0, 0) — Functional-Group Oscillation Heatmap (`eos/groups/*/same_batch_grad_cosine`, `300..1260` mean):**
   - Rows: representative runs (`p1a 1x/4x/8x`, `p2 6e-3/8e-3/1.2e-2/1.6e-2`, `p1b 4x`, `p1c 8x`).
   - Columns (splitting `attention_qkv` into `Q`, `K`, `V`): `ffn_input_gate`, `ffn_output`, `attention_output`, `attention_query`, `attention_key`, `embeddings`, `norms`, `attention_value`.
   - Highlights two distinct splits: FFN stays calm (`-0.17..-0.40` in `Phase 2`) vs. QKV/Norms/Emb (`-0.67..-0.84`), and inside attention, unnormalized `attention_value` (`V`: `-0.77..-0.85`, `sPr_V = 1.30–1.69`) oscillates much harder than `qk_norm`-protected `attention_query`/`attention_key` (`-0.55..-0.72`).
2. **Panel (0, 1) — Warmup Transient vs. Steady Plateau & Cooldown Tail Check (`taylor_overshoot_ratio` & `gt_end / gt_plat`):**
   - Full-step trajectories (`1..1596`) of `eos/taylor_overshoot_ratio` for `p1a 1x`, `p1a 6x`, `p2 1.2e-2`, `p2 1.6e-2`, `p1c 8x`.
   - Shade warmup (`0..219`) and cooldown (`1320..1596`), calling out exact early/late extrema (`kap_max @ steps 60–150`) vs. calm steady plateau (`kap_m = 0.63–0.72` except `p1c 8x` at `1.16`).
   - Inset (or companion text/bar markers): cooldown-tail DeFazio ratio `gt_end (1530..1596) / gt_plat (900..1260)` = `0.18–0.37` and `0.0%` cooldown clipping (confirming no DeFazio tail blow-up at 1.6B tokens).
3. **Panel (1, 0) — Hessian Sharpness (`eos/hessian_lambda_max` vs. `eos/hessian_muon_lambda_max`, log Y):**
   - Step trajectories (`1, 150, 300, ..., 1596`) for `p1a 1x`, `p1a 4x`, `p2 1.2e-2`, `p2 1.6e-2`: `hess_muon` collapses after warmup (`39.3 → 0.0–3.2`) while `hess_all` stays ~`8–23` along non-Muon / AdamW directions.
4. **Panel (1, 1) — AdamW AEoS Ratio (`eos/adamw_precond_sharpness_ratio`) Trajectories:**
   - Plot over probe steps (`1..1500`; skip final `nan` at `min_lr=0`) for key runs with dashed line at `1.0` AEoS threshold, showing plateau hovering (`~1.2–2.5`) followed by `<0.6` cooldown drop.

### Figure 5: `fig5_v2_unblocking_overlay.{png,svg}` — Phase-3 Causal Falsification of `norm_lr < 1` & Muon `pnorm × mwd` Invariance (Conditional on `--v2-dir` or `eos_p3*` runs) (2×2)
Skip gracefully with a clear stdout log if zero `eos_p3*` runs are supplied; when present, generate:
1. **Panel (0, 0) — Clean Causal Factorial at `lr = 0.016` (`nlm ∈ {0.25, 0.5, 1.0}` × `mwd ∈ {0.025, 0.05}`):**
   - Compare `eos_p2_jlr1.6e-2_mwd0.05` (`nlm=1.0, mwd=0.05`, `val_end=2.77758`) vs `eos_p3a_jlr1.6e-2_nlm1.0_mwd0.025` (`2.77585`) vs `eos_p3b_jlr1.6e-2_nlm0.5_mwd0.025` (`2.77686`) vs `eos_p3a_jlr1.6e-2_nlm0.25_mwd0.025` (`2.78858`) vs `eos_p3a_jlr1.6e-2_nlm0.25_mwd0.05` (`2.78788`), plotting both pre-cooldown `Δval1192` and final `Δval1596`. Visually proves scaling `mwd` down wins (`-0.0168` pre-cd, `-0.0017` final) while throttling `norm_lr < 1` hurts (`+0.010..+0.013` nats).
2. **Panel (0, 1) — Extended Coupled LR Curve (`0.004 → 0.048`, `nlm = 1.0` vs. `nlm < 1.0`):**
   - Curve 1 (`nlm=1.0`, `lr×mwd = 4e-4–6e-4`): Phase 2 (`0.006..0.012`), `p3a 0.016/0.025`, `p3c 0.024/0.020`, `p3c 0.032/0.015` — flat winning basin (`0.012–0.016`, `Δval ≈ -0.009` nats) and `0.032` (`2.78208`) still beating the `0.004` anchor (`2.78448`).
   - Curve 2 (`norm_lr ≈ 0.004`, `nlm ∈ {0.33, 0.25, 0.17, 0.125, 0.083}`): uniformly shifted `+0.0076..+0.0127` nats worse across the entire range, establishing causal falsification of `nlm < 1`.
3. **Panel (1, 0) — Self-Stabilization Mechanism (`plat_hess_all` & `plat_sNm_mean` vs. `norm_lr_multiplier`):**
   - Dual-axis / paired trajectories across coupled LR `{0.012, 0.016, 0.024, 0.032}` contrasting `nlm = 1.0` vs `nlm ≤ 0.33`: `plat_hess_all` doubles–triples when `nlm` is cut (`12.8 → 22.4` at `0.016`; `8.1 → 22.4` at `0.024`; `3.5 → 4.7` at `0.032`), while `plat_sNm_mean` stays pinned around `1.56–1.73` (`λ_max ∝ 1/η` adaptive self-stabilization).
4. **Panel (1, 1) — Muon Relaxation Invariance (`end_pnorm × mwd`) & `muon.lr_multiplier` Ablation:**
   - Primary plot: `end_pnorm × mwd` (expected `∝ 1 - exp(-T·η·λ)`) across `0.004 → 0.048`, highlighting the exact `3%` invariance (`217.3 / 216.5 / 211.1`) and locked `plat_mu_ang ≈ 9.14–9.32 mrad` across `0.024–0.048` (`η·λ = 4.8e-4`).
   - Secondary bar/inset: `muon.lr_multiplier ∈ {0.75, 1.0, 1.5}` at `lr=0.012` (`nlm=0.33`, `2.78255` / `2.78288` / `2.78991`), showing `mlr > 1.0` always loses while `mlr ∈ {0.75, 1.0}` wins.

---

## 5. Verification Checklist for Script Authoring

When implementing `notes/eos_sweep_analysis/plot_sweep_comparison.py`, verify all of the following before accepting the plots:
1. **Exact run-count assertions:** Verify `36` teammate runs (`12` unique `(lr, mwd)` cells with `3` replicates each) and `17` EoS v1 runs (ignoring `smoke_300m_ddp*`).
2. **Anchor parity assertion:** Assert `abs((eos_anchor_v1596 - team_anchor_v1596) - 0.11064) < 0.002` and `max(abs(team_rep_stds)) < 0.002`.
3. **No NaN/Inf leaks in plotted arrays:** Filter non-finite points before plotting (notably `eos/adamw_precond_sharpness_ratio` at final step `1596` when `lr=0.0`).
4. **Cache round-trip check:** Run once to produce `summary.json` + `.png`/`.svg` outputs, then re-run with `--from-cache` and confirm identical outputs in `<3s`.
5. **Visual inspection:** Inspect every generated `.png` image directly to confirm zero overlapping labels, legible colorbar ranges, accurate legends, and clear threshold annotations (`2.0` EoS, `1.0` AEoS, `8e-4` decay limit, `0.0526` period-2 fixed point).
