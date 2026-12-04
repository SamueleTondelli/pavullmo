# Curiosity v2 Setup & Safe Private Dataset Runbook

Step-by-step copy-paste procedure for setting up `pavullmo` (branch `pretrain-scaling-dgx`) on the **Curiosity v2** cluster (`slogin01` + `dgx[01-02,05-13,20]` 8× B300 nodes) and safely downloading [`TorteLLM/fw2-hq-filtered`](https://huggingface.co/datasets/TorteLLM/fw2-hq-filtered).

## Cluster Constraints Summary

- **Login node (`slogin01`)**: SLURM commands and lightweight git/file ops only — **never** run `uv sync`, dataset downloads, container builds, or Python compute directly on `slogin01`.
- **User `$HOME`**: **50 GB** NFS quota (private, purged at end of hackathon). Store `~/.secrets/hf_token`, `~/.config/pavullmo/curiosity.env`, `~/logs/slurm/` (tiny SLURM stdout/stderr logs so `tail -f` works from `slogin01`), `~/pavullmo`, and `~/pavullmo/.venv` (~5.5 GB).
- **Team shared folder (`$HOME/cic-team05` → `/lustre/storage/storage/hackathon_teams/cic-team05`)**: **300 GB** Lustre quota mounted **on compute nodes (`dgx*`) only**, not on `slogin01` (shared with `cic-team05`, purged at end of hackathon). Store raw Parquet shards, future tokenized `uint16` shards, runs, and `pretrain_runs.csv`.
- **Compute scratch (`/raid/storage`)**: Fast local NVMe on `dgx*` nodes (ephemeral per job). All `scripts/curiosity/*.sbatch` jobs automatically keep `TMPDIR`, `UV_CACHE_DIR`, `HF_HOME`, `HF_XET_CACHE`, `TORCHINDUCTOR_CACHE_DIR`, and `TRITON_CACHE_DIR` here and clean up on exit.
- **B300 (`sm_103a`) `torch.compile`**: `triton==3.5.1` (from `torch==2.9.1+cu128`) bundles CUDA 12.8 `ptxas`, which rejects `sm_103a`. `common.sh` (`configure_b300_triton`) loads `cuda12.9/toolkit/12.9.1` and exports `TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH` so `torch.compile` works natively without modifying `uv.lock`.
- **SLURM flags**: `--account=cic-hackathon`, `--partition=cineca`, `--qos=cic-team05`. CPU-only jobs (no `--gres`) work on `cineca` for dataset downloads.

---

> [!NOTE]
> `.gitignore` in `pavullmo` ignores `scripts`. On your local machine before pushing `pretrain-scaling-dgx` to GitHub, stage the Curiosity SLURM scripts with `git add -f scripts/curiosity/` so they are included when cloning on `slogin01`.

## Phase 1 — Clone `pavullmo`, Configure `curiosity.env`, and Initialize Directories

Run on `slogin01` (note: `/lustre` is mounted on compute nodes only, so team subdirectories are created via `srun`):

```bash
# 1. Clone pavullmo (branch: pretrain-scaling-dgx) into $HOME/pavullmo
cd "$HOME"
git clone -b pretrain-scaling-dgx https://github.com/SamueleTondelli/pavullmo.git "$HOME/pavullmo"
cd "$HOME/pavullmo"
git status -sb

# 2. Persist cluster config outside the repo & create local SLURM log dir
mkdir -p "$HOME/.config/pavullmo" "$HOME/logs/slurm"
cat > "$HOME/.config/pavullmo/curiosity.env" <<'EOF'
CURIOSITY_TEAM_DIR=/lustre/storage/storage/hackathon_teams/cic-team05
EOF
chmod 600 "$HOME/.config/pavullmo/curiosity.env"
```

Verify and initialize the team Lustre subdirectories on a compute node (once `cic-team05` Lustre traversal permissions are active):

```bash
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=2 --time=00:02:00 \
  bash -c '
    source "$HOME/.config/pavullmo/curiosity.env"
    if [[ -n "${CURIOSITY_TEAM_DIR:-}" && -d "$CURIOSITY_TEAM_DIR" && -w "$CURIOSITY_TEAM_DIR" ]]; then
      mkdir -p \
        "$CURIOSITY_TEAM_DIR/datasets/raw" \
        "$CURIOSITY_TEAM_DIR/datasets/tokens" \
        "$CURIOSITY_TEAM_DIR/tokenizers" \
        "$CURIOSITY_TEAM_DIR/runs" \
        "$CURIOSITY_TEAM_DIR/results"
      ls -la "$CURIOSITY_TEAM_DIR"
    else
      echo "Team Lustre dir not yet writable: ${CURIOSITY_TEAM_DIR:-unset} (you can still proceed with Phases 2, 3, 4, and 7)"
    fi
  '
```

---

## Phase 2 — Provision Fine-Grained Read-Only HF Token Safely

Before running this on `slogin01`, create a **fine-grained Read-only** Hugging Face token scoped to `TorteLLM/fw2-hq-filtered` (or read-only on `TorteLLM`).

Run on `slogin01` (hidden prompt keeps the token out of shell history and creates `chmod 600`):

```bash
(
  umask 077
  mkdir -p "$HOME/.secrets"
  chmod 700 "$HOME/.secrets"
  read -rsp "Paste fine-grained READ-ONLY HF token (input hidden): " HF_TOK
  echo
  printf '%s\n' "$HF_TOK" > "$HOME/.secrets/hf_token"
  unset HF_TOK
  chmod 600 "$HOME/.secrets/hf_token"
)
ls -ld "$HOME/.secrets" "$HOME/.secrets/hf_token"
```

> Never copy `hf_token` into `$CURIOSITY_TEAM_DIR`, Git, or `--override` arguments. The downloader enforces `chmod 600`/`400` and aborts if permissions are wider.

---

## Phase 3 — Build `.venv` and Verify B300 (`sm_103`) Stack via SLURM

*(Works immediately even if team Lustre permissions are still pending.)*

Submit the 1-GPU setup & verification job from `~/pavullmo`:

```bash
cd "$HOME/pavullmo"
mkdir -p "$HOME/logs/slurm"
sbatch -o "$HOME/logs/slurm/setup-%j.out" scripts/curiosity/setup_env.sbatch
squeue --me
```

Watch the log once running (replace `<JOBID>`):

```bash
tail -f "$HOME/logs/slurm/setup-<JOBID>.out"
```

Verify in the completed log:
- `uv sync --frozen --python 3.12` finished cleanly and `du -sh "$HOME"` is well below 50 GB (around 5.8 GB).
- `TRITON_PTXAS_PATH=/cm/shared/apps/cuda12.9/toolkit/12.9.1/bin/ptxas` is set (required so Triton compiles `sm_103a` kernels without modifying `uv.lock`).
- `Default GQA SDPA (fwd+bwd): PASSED`, `SDPA FLASH_ATTENTION: PASSED`, and `Compiled DecoderTransformer (fwd+bwd): PASSED`.
- All CPU unit tests passed.
- Note on `causal_conv1d`: `300m_tuned_config.toml` sets `canon_layers = false`, so a warning on `causal_conv1d` does not block 330M/660M/1B runs.

### Contingency B — If `torch==2.9.1+cu128` Fails on B300 (`sm_103`)

If the B300 probe reports kernel-image or SDPA/compile errors on `sm_103`, switch execution to an NVIDIA NGC PyTorch container (via Curiosity's Pyxis/Enroot) instead of modifying `uv.lock`:

```bash
# Test interactive NGC PyTorch container on 1 B300 via Pyxis/Enroot:
srun -A cic-hackathon -p cineca --qos=cic-team05 --gres=gpu:b300:1 --cpus-per-task=8 --time=00:15:00 \
  --container-image=nvcr.io/nvidia/pytorch:25.11-py3 \
  --container-mounts="$HOME/pavullmo:/workspace/pavullmo,$CURIOSITY_TEAM_DIR:/team" \
  bash -c 'cd /workspace/pavullmo && python3 src/pavullmo/check_environment.py'
```

*(Adjust the NGC image tag to the latest tag available on Curiosity if needed; check `/raid/enroot` or cached images with `#cluster_support`.)*

---

## Phase 4 — Dry-Run Inspect `TorteLLM/fw2-hq-filtered` (Metadata Only)

*(Works immediately even if team Lustre permissions are still pending.)*

Run a short CPU-only `srun` to resolve the commit SHA, check whether all 6 chunks are finalized, and inspect exact GB vs the 300 GB team quota (writes nothing to `$CURIOSITY_TEAM_DIR`):

```bash
cd "$HOME/pavullmo"
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=4 --time=00:05:00 \
  env DRY_RUN=1 bash scripts/curiosity/download_fw2hq.sbatch
```

Check `finalized`, `chunks`, `remaining_download_gb`, and `fits_max_total_gb` in the JSON output before downloading data shards.

---

## Phase 5 — 1-Shard Smoke Download

*(Requires writable `$CURIOSITY_TEAM_DIR` on compute nodes.)*

Download 1 Parquet shard + manifests (`LIMIT_FILES=1`) to confirm end-to-end authentication, triple verification, atomic `.download_state.json`, and zero `$HOME/.cache` growth:

```bash
cd "$HOME/pavullmo"
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=4 --time=00:10:00 \
  bash -c '
    LIMIT_FILES=1 bash scripts/curiosity/download_fw2hq.sbatch
    source "$HOME/.config/pavullmo/curiosity.env"
    ls -lh "$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered/data/"
    ls -la "$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered/"
  '
ls -la "$HOME/.cache"
```

---

## Phase 6 — Full Resumable Download & Offline Integrity Audit

*(Requires writable `$CURIOSITY_TEAM_DIR` on compute nodes.)*

Submit the CPU-only SLURM download job (default `--max-total-gb 140 --min-free-gb 20 --workers 2`):

```bash
cd "$HOME/pavullmo"
mkdir -p "$HOME/logs/slurm"
sbatch -o "$HOME/logs/slurm/download-%j.out" scripts/curiosity/download_fw2hq.sbatch
squeue --me
```

Optional overrides when submitting:
- Require finalized top-level `manifest.json` before downloading:
  `sbatch --export=ALL,REQUIRE_FINALIZED=1 -o "$HOME/logs/slurm/download-%j.out" scripts/curiosity/download_fw2hq.sbatch`
- Download specific chunks only (e.g., if chunking under tight disk headroom):
  `sbatch --export=ALL,CHUNKS=1,2 -o "$HOME/logs/slurm/download-%j.out" scripts/curiosity/download_fw2hq.sbatch`

If the job hits the 4-hour walltime or new chunks finish uploading on Hugging Face, resubmit the exact same `sbatch` command — verified shards recorded in `.download_state.json` are skipped automatically.

After completion, run an offline integrity audit (zero network calls):

```bash
cd "$HOME/pavullmo"
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=4 --time=00:15:00 \
  env VERIFY_ONLY=1 REQUIRE_FINALIZED=1 bash scripts/curiosity/download_fw2hq.sbatch
```

*(Omit `REQUIRE_FINALIZED=1` if you intentionally downloaded a partial subset of chunks.)*

---

## Phase 7 — 8× B300 DDP Sanity Check & Quota Hygiene

*(Works immediately even if team Lustre permissions are still pending.)*

Verify 8-GPU NCCL `ProcessGroup` and BF16 `all_reduce` across all 8 B300s on a node:

```bash
cd "$HOME/pavullmo"
mkdir -p "$HOME/logs/slurm"
sbatch -o "$HOME/logs/slurm/ddp-test-%j.out" scripts/curiosity/test_ddp_b300.sbatch
```

### Quota & Hackathon Cleanup Reminders

1. **Combined dataset + tokens footprint**: Under the **300 GB** `cic-team05` Lustre quota, if raw Parquet (`~60–90 GB`) plus future pre-tokenized `uint16` shards (`~85–100 GB`) leaves too little headroom for 330M/660M/1B optimizer checkpoints:
   - Either tokenize in chunks (`CHUNKS=1`, tokenize, remove raw chunk shards), or
   - Once all `uint16` token shards and `metadata.json` are built and verified, remove `$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered` (the raw dataset stays safely hosted on Hugging Face) to free ~60–90 GB for checkpoints.
2. **Pretraining preset**: When launching runs on Curiosity, include `--extends curiosity_config` (which sets `distributed.strategy = "ddp"`) and pass `--override "runtime.dataset_dir=$CURIOSITY_TEAM_DIR/datasets/tokens;runtime.output_dir=$CURIOSITY_TEAM_DIR/runs;runtime.runs_csv=$CURIOSITY_TEAM_DIR/results/pretrain_runs.csv"` (or use `scripts/curiosity/pretrain_ddp.sbatch`, which injects these paths automatically).
3. **Off-cluster backup**: Both `$HOME` and `$CURIOSITY_TEAM_DIR` are purged without backup after the hackathon — transfer final checkpoints, `config.toml`, TensorBoard events, and `pretrain_runs.csv` via `scp` or upload to Hugging Face before access ends.

---

## Phase 8 — Download Chunk 2 & Train 16k SentencePiece Tokenizer

*(Requires writable `$CURIOSITY_TEAM_DIR` on compute nodes and completed Phases 1–3.)*

First inspect available chunks `2`–`5` (metadata only), then download all of **Chunk 2** (`~10–15 GB`, resumable to `CHUNKS=2-5` later without re-downloading verified shards), and run an offline integrity audit:

```bash
cd "$HOME/pavullmo"
mkdir -p "$HOME/logs/slurm"

# 1. Dry-run inspect chunks 2-5
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=4 --time=00:05:00 \
  env DRY_RUN=1 CHUNKS=2-5 bash scripts/curiosity/download_fw2hq.sbatch

# 2. Download full Chunk 2 (CPU-only SLURM job)
sbatch --export=ALL,CHUNKS=2,MAX_TOTAL_GB=40 \
  -o "$HOME/logs/slurm/download-chunk2-%j.out" scripts/curiosity/download_fw2hq.sbatch

# 3. After download completes, run offline integrity audit (omit REQUIRE_FINALIZED=1 for partial chunks)
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=4 --time=00:10:00 \
  env VERIFY_ONLY=1 CHUNKS=2 bash scripts/curiosity/download_fw2hq.sbatch
```

Once Chunk 2 is verified, train the 16k SentencePiece BPE tokenizer (`fw2hq_16k`, matching `300m_tuned_config.toml` `vocab_size = 16384`) on 1 GiB of non-validation text (`val_holdout_permille = 20` excludes the deterministic 2% validation slice):

```bash
cd "$HOME/pavullmo"
sbatch -o "$HOME/logs/slurm/train-tok-%j.out" scripts/curiosity/train_tokenizer_fw2hq.sbatch
```

Verify in `slurm/train-tok-<JOBID>.out`:
- `Validated .../tokenizers/fw2hq_16k/tokenizer.model: vocab_size=16384, unk=0, bos=1, eos=2, pad=3, <system>=4, <user>=5, <assistant>=6`.
- `training_metadata.json` records `documents_skipped_val > 0`.

---

## Phase 9 — Tokenize Smoke Dataset (`100M` Train + `5M` Val)

Convert Chunk 2 raw Parquet shards into `PretrainingTrainer`-compatible little-endian `uint16` shards (`fw2hq_smoke_train` = 100M tokens, `fw2hq_smoke_val` = 5M tokens) using the exact same `val_holdout_permille = 20` hash split:

```bash
cd "$HOME/pavullmo"
sbatch -o "$HOME/logs/slurm/tokenize-smoke-%j.out" scripts/curiosity/tokenize_fw2hq.sbatch
```

Verify in `slurm/tokenize-smoke-<JOBID>.out`:
- `Train artifact verified: tokens=100,000,000, blocks(seq_len=1024)=97,656, vocab_size=16384`.
- `Validation artifact verified: tokens=5,000,000, blocks(seq_len=1024)=4,882, vocab_size=16384`.
- Matching `sha256` reported for both train and validation tokenizers.

---

## Phase 10 — 8× B300 300M PyTorch DDP Smoke Test & Resume Verification

Run the 2-stage DDP smoke test using `curiosity_300m_smoke_config` (`300m_tuned_config` + `curiosity_config`, `warmup_steps=10`, `max_steps=60`, `evaluation.interval_steps=20`, `checkpoint.interval_steps=30`):

```bash
cd "$HOME/pavullmo"

# Stage A: Fresh 8x B300 compiled DDP run (60 optimizer steps; checkpoints at steps 30 and 60)
sbatch -o "$HOME/logs/slurm/smoke-300m-ddp-%j.out" \
  scripts/curiosity/pretrain_ddp.sbatch \
  --config curiosity_300m_smoke_config \
  --override 'name=smoke_300m_ddp;train_dataset.path=fw2hq_smoke_train;validation_dataset.path=fw2hq_smoke_val'
```

Verify Stage A in `slurm/smoke-300m-ddp-<JOBID>.out`:
- `Model parameters: 299,505,408 total, 299,505,408 trainable` (approx. 300M GQA model).
- `Distributed ddp initialized (backend=nccl, world_size=8)` and `TRITON_PTXAS_PATH` active.
- Zero `NaN`/`Inf`; `train_loss` decreases smoothly over 60 steps.
- `validation_loss` logged at steps `20`, `40`, and `60`.
- `Completed 'smoke_300m_ddp' after 60 optimizer steps`, checkpoints `step_00000030.pt` + `step_00000060.pt` saved, and 1 row appended to `$CURIOSITY_TEAM_DIR/results/pretrain_runs.csv`.

Once Stage A completes, verify full DDP `--resume` (model, optimizer/scheduler, RNG streams, and data cursor) from the intermediate step-30 checkpoint:

```bash
# Stage B: Resume 8x B300 DDP run from step_00000030.pt to step 60 under a new run name
sbatch -o "$HOME/logs/slurm/smoke-300m-resume-%j.out" \
  scripts/curiosity/pretrain_ddp.sbatch \
  --resume smoke_300m_ddp/checkpoints/step_00000030.pt \
  --override 'name=smoke_300m_ddp_resume'
```

Verify Stage B completes step `60` without topology/RNG/cursor errors and matches Stage A's `31..60` loss trajectory.

---

## Phase 11 — Batch-Size Throughput Sweep & Nsight Systems Profiling

### 1. 8× B300 Batch-Size Throughput Sweep

Measure steady-state tokens/s and peak VRAM across per-GPU batch sizes (`16 32 64 128` by default) without leaving checkpoints behind (scratch logs go to `/raid/storage`, summary CSV to `$CURIOSITY_TEAM_DIR/results/bench_bs_sweep_<JOBID>.csv`):

```bash
cd "$HOME/pavullmo"
sbatch -o "$HOME/logs/slurm/bs-sweep-%j.out" scripts/curiosity/bench_bs_sweep.sbatch
```

Optional 1× B300 baseline sweep (useful to separate per-GPU compute scaling from DDP communication overhead):

```bash
sbatch --gres=gpu:b300:1 --cpus-per-task=16 --export=ALL,NPROC_PER_NODE=1 \
  -o "$HOME/logs/slurm/bs-sweep-1gpu-%j.out" scripts/curiosity/bench_bs_sweep.sbatch
```

### 2. Nsight Systems (`nsys`) Profiling on B300

`PretrainingTrainer` supports opt-in NVTX ranges (`PAVULLMO_NVTX=1`) and `cudaProfilerApi` capture windows (`PAVULLMO_PROFILE_START_STEP` / `PAVULLMO_PROFILE_STOP_STEP`) so Nsight Systems records steady-state steps (default `11..15` of `16`) after `torch.compile` and warmup finish.

Run a 1× B300 trace at `BATCH_SIZE=16` and at a larger batch size (e.g. `BATCH_SIZE=64`):

```bash
cd "$HOME/pavullmo"

# 1x B300 trace at batch_size=16
sbatch -o "$HOME/logs/slurm/nsys-bs16-%j.out" scripts/curiosity/profile_nsys_b300.sbatch

# 1x B300 trace at batch_size=64
sbatch --export=ALL,BATCH_SIZE=64 -o "$HOME/logs/slurm/nsys-bs64-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
```

Optional 8× B300 DDP trace (captures NCCL all-reduce overlap + Muon optimizer overhead across all 8 GPUs):

```bash
sbatch --gres=gpu:b300:8 --cpus-per-task=64 --export=ALL,NPROC_PER_NODE=8,BATCH_SIZE=64 \
  -o "$HOME/logs/slurm/nsys-ddp-bs64-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
```

Reports and CLI summaries (`nvtx_sum`, `cuda_gpu_kern_sum`, `cuda_api_sum`) are saved in `$CURIOSITY_TEAM_DIR/results/profiles/`:
- Read the CLI breakdown directly on `slogin01` via `srun` or in the SLURM job `.out` log.
- Transfer `*.nsys-rep` locally with `scp` to inspect timelines interactively in the Nsight Systems GUI.
