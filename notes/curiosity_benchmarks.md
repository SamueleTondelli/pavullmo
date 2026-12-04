# Curiosity v2 Benchmarks, Smoke Tests & Nsight Systems Profiling Notes

Recorded on `2026-12-04` (`pretrain-scaling-dgx` branch).

## 1. Environment & Model Configuration

- **Cluster**: Curiosity v2 (`dgx08` / 8× NVIDIA B300 `sm_103a`)
- **Software stack**: Python 3.12 (`uv`), PyTorch `2.9.1+cu128`, Triton `3.5.1` using CUDA `12.9.1` `ptxas` (`TRITON_PTXAS_PATH`), BF16 autocast + FP32 parameters/optimizer state, `torch.compile(mode="default")`
- **Model preset**: [300m_tuned_config.toml](file:///home/carruc/repos/pavullmo/src/pavullmo/configs/300m_tuned_config.toml) (`300m_config.toml` + `curiosity_config.toml` via [curiosity_300m_smoke_config.toml](file:///home/carruc/repos/pavullmo/src/pavullmo/configs/curiosity_300m_smoke_config.toml))
  - Architecture: `n_blocks=18`, `embed_dim=768`, `attn_heads=6`, `num_kv_heads=3` (2:1 GQA, `head_dim=128`), `ffn_dim=6144`, `seq_len=1024`, `vocab_size=16384`, `qk_norm=true`, `split_qkv_projections=true`, `canon_layers=false`
  - Parameter count: **`299,505,408`** total / trainable parameters
  - Optimizer: `muon_adamw` (`lr=0.0015`, `wsd` schedule)
- **Storage note**: Team Lustre `/lustre/storage/storage/hackathon_teams/cic-team05` currently fails traversal on compute nodes (`drwx------ root:root` on `/lustre/storage/storage/hackathon_teams`). Smoke data, tokenizer, runs, and benchmark outputs were temporarily staged under `$HOME/smoke_work` (keeping `$HOME` within its 50 GB NFS quota) while `/raid/storage` holds ephemeral job caches/scratch.

---

## 2. Dataset & Tokenizer Preparation (`TorteLLM/fw2-hq-filtered`, Chunk 2)

- **HF snapshot**: `TorteLLM/fw2-hq-filtered` (`pinned_sha=3c498cd34b6d122d7c27ce17bf0783fd5ba7e813`, `finalized=false`)
- **Dry-run chunks `2–5`** (`job 15804` on `dgx08`):
  - Chunk `01`: `running` (`40/46` shards)
  - Chunk `02`: `completed` (`46/46` shards)
  - Chunk `03`: `completed` (`47/47` shards)
  - Chunk `04`: `completed` (`46/46` shards)
  - Chunk `05`: `running` (`30/46` shards)
  - Total across chunks `2–5`: `169` Parquet shards = **`13.528 GB`** (~`80 MB`/shard)
- **Chunk 2 download & offline verification** (`jobs 15817`, `15829`):
  - `47/47` files verified (`46` Parquet shards + chunk-02 manifest), **`3.876 GB`** (`1.5G` reported by `du -sh`), `0` errors
- **Tokenizer (`fw2hq_16k`)**:
  - SentencePiece BPE, `vocab_size=16384`, `unk=0`, `bos=1`, `eos=2`, `pad=3`, `<system>=4`, `<user>=5`, `<assistant>=6`
  - `sha256`: `58079957bd47e1665c7e0382a4c8e630d4e61cd1357e657df01d5266114824bc`
  - Trained on **`1,073,743,418` bytes** across **`342,915`** Chunk-2 training documents; **`7,008`** validation-bucket documents excluded (`val_holdout_permille=20`, 2.00%)
- **Smoke token artifacts**:
  - `fw2hq_smoke_train`: `100,000,000` tokens (`uint16`)
  - `fw2hq_smoke_val`: `5,000,000` tokens (`uint16`)

---

## 3. 8× B300 DDP Smoke Test & `--resume` Verification

| Run | Mode | Steps | Final `train_loss` | Final `validation_loss` |
|---|---|---:|---:|---:|
| `smoke_300m_ddp` | Fresh compiled 8× B300 DDP (`BS=16`/GPU) | `1 → 60` | `5.461893439` | `5.440404266` |
| `smoke_300m_ddp_resume` | Resumed from `step_00000030.pt` | `30 → 60` | `5.46184814` | `5.440421462` |
| **Absolute difference** | — | — | `4.53e-5` | `1.72e-5` |

Stage A TensorBoard telemetry (`BS=16`/GPU, `131,072` global tokens/step):
- `train/tokens_per_second` windows:
  - Step `10` (includes initial `torch.compile`): `14,965.2 tok/s`
  - Steps `20–60`: `1,051,061.4`, `1,005,133.6`, `939,847.3`, `1,065,855.0`, `1,054,299.4 tok/s`
- `runtime/cuda_peak_allocated_bytes`: `22,216,814,592 B` at step 1, then flat at **`23,483,043,840 B` (`21.87 GiB`)** for steps `2–60`.
- Total `$HOME` storage after Stage A + B: **`17G / 50G`**.

---

## 4. 8× B300 Batch-Size Throughput Sweep (`job 15946`)

Source: `/home/cic-zketb/smoke_work/results/bench_bs_sweep_15946.csv` (`grad_accum_steps=1`, `seq_len=1024`, `world_size=8`, `torch.compile=true`, `muon_adamw`).

| BS/GPU | Global Tok/Step | Median tok/s | Max tok/s | Per-GPU tok/s | ms/step | Peak VRAM (GiB) | Speedup vs BS=16 | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 16 | 131,072 | 1,089,286.9 | 1,093,004.6 | 136,160.9 | 120.33 | 21.87 | 1.00× | OK |
| 32 | 262,144 | 1,708,842.9 | 1,710,010.9 | 213,605.4 | 153.40 | 39.72 | 1.57× | OK |
| 64 | 524,288 | 2,194,956.9 | 2,198,002.8 | 274,369.6 | 238.86 | 75.43 | 2.02× | OK |
| 128 | 1,048,576 | 2,542,782.4 | 2,546,131.5 | 317,847.8 | 412.37 | 146.86 | 2.33× | OK |

### Key Takeaways from the Sweep

1. **Large fixed per-step overhead (`~65.4 ms/step`)**:
   - Scaling from `BS=64` to `BS=128` adds `173.51 ms` for `64` additional sequences per GPU (**`~2.71 ms` compute slope per sequence/GPU**), leaving **`~65.4 ms/step` of fixed per-step cost** (DDP gradient sync, `Muon` Newton-Schulz iterations + AdamW updates, gradient clipping, Python/step overhead).
   - At `BS=16` (`120.33 ms/step`), more than half of each step is fixed overhead rather than compute.
2. **Linear memory scaling**:
   - Peak allocated VRAM fits **`4.01 GiB + 1.116 GiB × BS`** across all four points (`146.86 GiB` at `BS=128`, still well under B300 ~288 GiB HBM3e).
3. **Training time projections (8× B300)**:
   - At `BS=64` (`2.195M tok/s`, `524K` tok/step): **6B tokens ≈ 46 min**; **20B tokens ≈ 2.5 h**.
   - At `BS=128` (`2.543M tok/s`, `1.05M` tok/step): **6B tokens ≈ 39 min**; **20B tokens ≈ 2.2 h**.

Post-sweep `$HOME` usage: **`17G / 50G`**.

---

## 5. Nsight Systems (`nsys`) Profiling Results & Interrogation Guide

### Recorded 1× B300 Traces (`steps 11..15`, `PAVULLMO_NVTX=1`)

Both 1-GPU traces ran concurrently on `dgx08` across steady-state steps `11..15` (`5` steps, `seq_len=1024`, `torch.compile=true`, `muon_adamw`), saving `2.1M` (`job 15947`, `BS=16`) and `2.2M` (`job 15948`, `BS=64`) `.nsys-rep` files under `/home/cic-zketb/smoke_work/results/profiles/`.

#### Per-Step Phase Breakdown (`nvtx_sum`, `nvtx_gpu_proj_sum`, `nvtx_kern_sum`, `cuda_gpu_kern_sum`)

| Metric (per-step avg over 5 steps) | `BS=16` (`job 15947`, `16,384` tok/step) | `BS=64` (`job 15948`, `65,536` tok/step) |
|---|---:|---:|
| `:train_step` CPU wall (`nvtx_sum`) | `127.30 ms` (`128.7K tok/s`) | `211.27 ms` (`310.2K tok/s`) |
| `:train_step` GPU projected (`nvtx_gpu_proj_sum`) | — | `209.90 ms` (`5,026` GPU ops/step) |
| Total GPU kernel sum (`cuda_gpu_kern_sum`) | `61.50 ms` (`4,198` kernels/step) | `183.43 ms` (`4,219` kernels/step) |
| Effective GPU kernel busy rate (`kern_sum / train_step`) | **`48.3%`** | **`86.8%`** |
| `:forward_backward` CPU wall (`nvtx_sum`) | `37.68 ms` | `78.64 ms` |
| `:forward_backward` GPU proj / forward kernels | — | `53.48 ms` (`434` ops) / `52.11 ms` (`430` kernels) |
| `<unannotated / autograd bwd TID 846594>` GPU kernels | — | `112.20 ms` (`805` kernels/step) |
| Combined forward + backward (`kern_sum` / residual proj) | — | `164.31 ms` kernels / `~170.50 ms` proj |
| `:grad_clip` CPU wall (`nvtx_sum`) | `11.92 ms` | `89.67 ms` *(sync-bound)* |
| `:grad_clip` GPU proj / kernels | — | `1.21 ms` (`45` ops) / `0.83 ms` (`43` kernels) |
| `:optimizer/muon` CPU wall (`nvtx_sum`) | **`68.03 ms` (`53.4%`)** | **`37.18 ms` (`17.6%`)** |
| `:optimizer/muon` GPU proj / kernels | — | `36.62 ms` (**`4,284` ops**) / `17.53 ms` (`2,934` kernels) |
| `:optimizer/adamw` CPU wall / GPU proj (`nvtx_gpu_proj_sum`) | `0.74 ms` / — | `0.44 ms` / `0.80 ms` (`7` ops, fused) |
| `:data_h2d` CPU wall / GPU proj (`nvtx_gpu_proj_sum`) | `1.53 ms` / — | `1.39 ms` / `0.77 ms` (`2` H2D ops, `13.0 µs`/op) |
| `:schedule_step` CPU wall (`nvtx_sum`) | `0.02 ms` | `0.01 ms` |

#### `BS=64` MemOps & CUDA API Comparison (5-step totals)

- **`BS=16` `cuda_api_sum`** (5 steps): `cudaStreamSynchronize` `65.48 ms` (`30.1%`, `30` calls = `6`/step, max `10.29 ms`); `cuLaunchKernelEx` `50.21 ms` (`10,815` calls); `cudaMemcpyAsync` `45.50 ms` (`7,430` calls); `cudaLaunchKernel` `30.37 ms` (`6,185` calls).
- **`BS=64` `cuda_api_sum`** (5 steps): `cudaStreamSynchronize` `659.69 ms` (`85.8%`, `30` calls = `6`/step, max `88.29 ms`); `cuLaunchKernelEx` `35.28 ms` (`10,815` calls); `cudaMemcpyAsync` `27.97 ms` (`7,430` calls); `cudaLaunchKernel` `22.17 ms` (`6,290` calls).
- **`BS=64` `cuda_gpu_mem_time_sum`** (5 steps): `7,390` Device-to-Device `cudaMemcpyAsync` (`17.14 ms` = `3.43 ms/step`), `630` `cudaMemset` (`0.76 ms` = `0.15 ms/step`), `10` H2D (`0.13 ms`), `30` D2H (`0.10 ms`).

> [!IMPORTANT]
> **Interpreting `:forward_backward` vs `:grad_clip` in `nvtx_gpu_proj_sum`**: PyTorch's autograd backward executes asynchronously on a separate C++ thread (`TID 846594`), outside Python NVTX Push/Pop ranges on the main thread. Thus `:forward_backward` only sees forward + loss kernels (`53.48 ms/step` proj, `52.11 ms/step` kernels), while backward kernels (`112.20 ms/step`) run with blank NVTX range and `:grad_clip` absorbs `89.67 ms/step` of `cudaStreamSynchronize` waiting for backward to finish (`1.21 ms/step` actual GPU work).

#### Key Bottleneck Diagnosis

1. **#1 Bottleneck — Uncompiled per-parameter `torch.optim.Muon` (`37.2–68.0 ms/step`, `4,284` GPU ops/step)**:
   - `torch.optim.Muon` loops eagerly over all `126` 2D hidden matrices (`18` blocks × `7`: `q_proj`, `k_proj`, `v_proj`, `c_proj`, `w1`, `w2`, `w3`) × `5` Newton-Schulz iterations per step.
   - At `BS=64`, it launches **`4,284` GPU ops/step** (`2,934` kernels + `1,224` D2D memcpys + `126` memsets — vs `434` ops/step in `:forward_backward` and `7` ops/step in fused `adamw`), including thousands of tiny `4.4–9.0 µs` GEMMs (`nvjet_tst_64x64_64x16_*`: `5,220` calls over 5 steps; `nvjet_tst_128x256_*`: `1,170` calls).
   - Actual GPU kernel execution inside Muon is only **`17.53 ms/step`** (plus ~`3 ms/step` inferred for its `1,224` D2D copies + `126` memsets, since 82.8% of total D2D copies and 100% of memsets sit in Muon), so **`~16 ms/step` at `BS=64` and `~47 ms/step` at `BS=16`** (further inflated by host CPU contention while both jobs shared `dgx08`) is pure host launch/Python-loop overhead.
   - Because all `126` matrices span only 4 parameter shapes (`36× [768, 768]`, `36× [384, 768]`, `36× [6144, 768]`, `18× [768, 6144]`, or just 3 shapes if transposing tall matrices), batching Newton-Schulz with `torch.bmm` + `torch.compile` and/or ZeRO-1 sharding across 8 DDP ranks targets ~`30–35 ms/step` directly. This also reconciles the 8× B300 sweep's `~65.4 ms/step` fixed overhead (`~37 ms` Muon + `~28 ms` DDP NCCL tail/sync).
2. **#2 Bottleneck — Synchronous `.item()` host-GPU stalls (`6` `cudaStreamSynchronize` + `6` D2H copies/step)**:
   - [PretrainingTrainer.compute_loss()](file:///home/carruc/repos/pavullmo/src/components/pretraining_trainer.py#L243-L257) calls `torch.isfinite(objective).item()` and `loss/objective/z_loss.detach().item()` (`4` D2H syncs/step) **before `loss.backward()`**, forcing host-GPU synchronization (`nll_loss_forward_reduce` shows `QAvg ≈ 43.8 ms`) instead of letting autograd enqueue asynchronously.
   - [PretrainingTrainer._update()](file:///home/carruc/repos/pavullmo/src/components/pretraining_trainer.py#L310-L312) calls `clip_grad_norm_(..., error_if_nonfinite=True).item()` (`2` D2H syncs/step; max sync `88.29 ms` inside `:grad_clip` at `BS=64`).
3. **#3 Single-GPU extra D2D copies — Unconditional `parameter.grad.clone()`**:
   - [PretrainingTrainer._update()](file:///home/carruc/repos/pavullmo/src/components/pretraining_trainer.py#L285-L290) clones all `254` parameter gradients on single-GPU even when `grad_accum_steps == 1`, accounting for all `1,270` (`254`/step) non-kernel `:train_step` ops outside child NVTX ranges (not triggered in DDP thanks to `and not self.distributed.enabled`).
4. **Confirmed Healthy Components**:
   - **FlashAttention-2 on B300 (`sm_103a`)**: `flash_fwd_kernel` (`3.5%`, `361 µs`/call) and `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel` (`10.1%`, `1.02 ms`/call) execute cleanly.
   - **`nn.RMSNorm` BF16/FP32 compile warnings**: Benign — Inductor fuses RMSNorm backward into Triton kernels (`3.92%` / `7.18 ms/step` combined across all norms at `BS=64`).
   - **`split_qkv_projections` & `data_h2d`**: `data_h2d` takes `0.77 ms/step` GPU (`13.0 µs` H2D), and QKV weight concatenation (`triton_poi_fused__to_copy_cat_1`: `0.30 ms` over 5 steps = `0.06 ms/step`, `0.0%` at `BS=64`, `0.1%` at `BS=16`) is negligible. Minor secondary targets: `direct_copy_kernel_cuda` (`1.6%`, `2.84 ms/step`) in `:forward_backward` and vocab `cunn_SoftMaxForwardSmem`/`BackwardSmem` (`1.3%`, `2.26 ms/step`).

### How to Interrogate the Two `nsys` Jobs on Curiosity

> [!NOTE]
> Remember Curiosity's login-node rule: read small `*_stats.txt` files directly on `slogin01`, and run any `nsys stats` / `nsys analyze` commands on a compute node via `srun` using `/raid/storage` for temporary SQLite export files so `$HOME` stays clean.

#### 1. Read the pre-generated summaries on `slogin01`
[profile_nsys_b300.sbatch](file:///home/carruc/repos/pavullmo/scripts/curiosity/profile_nsys_b300.sbatch) already saves `nvtx_sum`, `cuda_gpu_kern_sum`, and `cuda_api_sum` into `*_stats.txt` alongside each `.nsys-rep`:

```bash
source "$HOME/.config/pavullmo/curiosity.env"
ls -lh "$CURIOSITY_TEAM_DIR/results/profiles/"

# View the pre-generated stats tables (replace <JOBID_16> and <JOBID_64>)
cat "$CURIOSITY_TEAM_DIR/results/profiles/nsys_300m_ngpu1_bs16_job<JOBID_16>_stats.txt"
cat "$CURIOSITY_TEAM_DIR/results/profiles/nsys_300m_ngpu1_bs64_job<JOBID_64>_stats.txt"
```

#### 2. Run deeper NVTX-to-GPU correlation reports via CPU `srun`
Because CUDA kernels execute asynchronously on the GPU, `nvtx_sum` alone measures **CPU push/pop wall time**, which can make `forward_backward` look short if kernels run asynchronously until `grad_clip` or `optimizer/muon` synchronizes. Use `nvtx_gpu_proj_sum` and `nvtx_kern_sum` to attribute **actual GPU kernel duration** to each training phase:

```bash
srun -A cic-hackathon -p cineca --qos=cic-team05 -N 1 -n 1 --cpus-per-task=4 --time=00:10:00 \
  bash -c '
    set -euo pipefail
    source "$HOME/.config/pavullmo/curiosity.env"
    module load nsight-systems/2026.4.1 2>/dev/null || module load nsight-systems

    WORK="/raid/storage/${USER}-nsys-inspect"
    export TMPDIR="$WORK/tmp"
    export NSYS_TMPDIR="$WORK/tmp"
    mkdir -p "$WORK" "$TMPDIR"
    trap "rm -rf -- \"$WORK\"" EXIT

    for rep in "$CURIOSITY_TEAM_DIR/results/profiles"/*.nsys-rep; do
      base="$(basename "$rep" .nsys-rep)"
      cp -f "$rep" "$WORK/${base}.nsys-rep"
      echo "================================================================"
      echo "REPORT: $base"
      echo "================================================================"
      nsys stats --force-export=true \
        --report nvtx_gpu_proj_sum \
        --report nvtx_kern_sum \
        --report cuda_gpu_mem_time_sum \
        --report cuda_kern_exec_sum \
        --format table \
        "$WORK/${base}.nsys-rep"
    done
  '
```

What each extra report tells you:
- **`nvtx_gpu_proj_sum`**: True GPU time projected onto `train_step`, `forward_backward`, `grad_clip`, `optimizer_step`, `optimizer/adamw`, `optimizer/muon`, and `schedule_step`. Immediately shows the exact % of GPU time spent in `forward_backward` vs `optimizer/muon` vs `grad_clip`.
- **`nvtx_kern_sum`**: Top CUDA kernels broken down per NVTX range — separates `forward_backward` GEMMs/SDPA/RMSNorm from Muon's Newton-Schulz matmuls and AdamW elementwise kernels.
- **`cuda_gpu_mem_time_sum`**: Time spent in H2D, D2D, D2H, and `cudaMemset` (e.g., `zero_grad`, `Muon` buffers).
- **`cuda_kern_exec_sum`**: Kernel launch latency / host queue gaps vs GPU execution time.

#### 3. Inspect the timeline visually in Nsight Systems GUI (`nsys-ui`)
Download the `.nsys-rep` files to your local workstation using your active Axis SSH username/hostname:

```bash
mkdir -p ./nsys_profiles
scp <axis_user>@ssh.axisapps.io:~/smoke_work/results/profiles/*.nsys-rep ./nsys_profiles/
```

Open both traces in Nsight Systems GUI (`nsys-ui`) and check:
1. **GPU Utilization row (`CUDA HW`)**: Look for white idle gaps between `forward_backward` and `optimizer_step` or inside `grad_clip` / `optimizer/muon` (compare `bs=16` vs `bs=64` to see how much idle gap vanishes at larger batch size).
2. **`NVTX` row (`train_step`)**: Measure exact steady-state single-step GPU duration and compare `forward_backward` vs `optimizer/muon` vs `optimizer/adamw` vs `grad_clip`.
3. **Sync stalls (`CUDA API` row)**: Look for long `cudaStreamSynchronize` / `cudaMemcpyAsync` calls inside `grad_clip` (`.item()` on `clip_grad_norm_`), `compute_loss` (`torch.isfinite(objective).item()`), or `data_h2d`.
4. **Attention & RMSNorm kernels**: Confirm Flash/cuDNN SDPA kernels run cleanly on B300 (`sm_103a`) and check whether the BF16/FP32 `nn.RMSNorm` fallback (`q_norm`/`k_norm`) adds measurable cast/kernel overhead.

---

## 6. Optimization Experiments (P0, P1, P2)

### Planned & Executed Experiment Tracker

| Exp ID | Change / Scope | Target Bottleneck | Implementation Status | Curiosity Run / Job ID | Measured Result (`BS=64`, 8× B300 unless noted) |
|---|---|---|---|---|---|
| **Exp-0 (Baseline)** | Unmodified `torch.optim.Muon` + 6 syncs/step + unconditional single-GPU `grad.clone()` | Baseline measurement | Done (`jobs 15946–15948`) | `15946` (sweep), `15947` (`1× bs=16`), `15948` (`1× bs=64`) | 8× B300 `BS=64`: `2,194,956.9 tok/s` (`238.86 ms/step`, `~65.4 ms/step` fixed overhead); `1× BS=64`: `:optimizer/muon` = `36.62 ms/step` (`4,284` GPU ops), `cudaStreamSynchronize` = `6` calls/step |
| **P0 (`BatchedMuon`)** | Shape-bucketed `torch.bmm`/`torch.baddbmm` Newton-Schulz (`BatchedMuon` in [optimizer.py](file:///home/carruc/repos/pavullmo/src/components/optimizer.py)) + DDP-sharded NS with overlapped async `dist.all_gather_into_tensor`; `momentum_buffer` state-dict parity preserved | `#1`: `37–68 ms/step` eager Muon loop (`4,284` ops/step across 126 matrices) | Implemented locally; tested on CPU/CUDA/DDP | *(pending Curiosity sweep + `nsys`)* | *(fill post-run: expected steep drop in `:optimizer/muon` ops/time and ~8× less NS work per rank under 8-GPU DDP)* |
| **P1 (Single-sync + guarded clone)** | Defer metric/norm host readback in [pretraining_trainer.py](file:///home/carruc/repos/pavullmo/src/components/pretraining_trainer.py) to one `step_stats_sync` per step; guard single-GPU `grad.clone()` with `grad_accum_steps > 1` | `#2` (`6` D2H syncs/step blocking async backward) & `#3` (`254` single-GPU `grad.clone()` D2D/step) | Implemented locally; tested on CPU/CUDA/DDP | *(pending Curiosity sweep + `nsys`)* | *(fill post-run: expected `cudaStreamSynchronize` calls `30 → 5` across 5 steps and elimination of the `1,270` unnested D2D `grad.clone()` copies on 1-GPU)* |
| **P2 (8× B300 DDP `nsys` + sweep)** | Add `nvtx_gpu_proj_sum` + `cuda_gpu_mem_time_sum` + `NSYS_TMPDIR="$TMPDIR"` in [profile_nsys_b300.sbatch](file:///home/carruc/repos/pavullmo/scripts/curiosity/profile_nsys_b300.sbatch); capture 8× B300 DDP `nsys` trace at `BS=64` + full sweep | Quantify exact 8-GPU NCCL all-reduce + `BatchedMuon` `all_gather` overlap and post-P0/P1 throughput | Script ready locally | *(pending Curiosity `sbatch`)* | *(fill post-run: 8-GPU DDP `BS=16..128` tok/s, ms/step, and `nvtx_gpu_proj_sum` overlap breakdown)* |

### Curiosity Launch Commands (After Pushing Changes)

1. **8× B300 Post-P0/P1 Batch-Size Sweep** (apples-to-apples vs `job 15946`):

```bash
cd "$HOME/pavullmo"
mkdir -p "$HOME/logs/slurm"
sbatch -o "$HOME/logs/slurm/bs-sweep-p0p1-%j.out" scripts/curiosity/bench_bs_sweep.sbatch
```

2. **P2: 8× B300 DDP `nsys` Profile at `BS=64`** (measures NCCL gradient all-reduce + `BatchedMuon` `all_gather` overlap):

```bash
sbatch --gres=gpu:b300:8 --cpus-per-task=64 --export=ALL,NPROC_PER_NODE=8,BATCH_SIZE=64 \
  -o "$HOME/logs/slurm/nsys-ddp-bs64-p0p1-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
```

3. **Optional 1× B300 `nsys` Verification at `BS=64`** (apples-to-apples vs `job 15948`):

```bash
sbatch --export=ALL,BATCH_SIZE=64 \
  -o "$HOME/logs/slurm/nsys-1gpu-bs64-p0p1-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
```
