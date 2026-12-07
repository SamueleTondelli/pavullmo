---
language:
  - it
tags:
  - causal-lm
  - pretraining
  - research
---

# PavuLLMo 300M — Curiosity/B300

## Status and scope

This draft describes the 300M Italian causal language model configured on the
`pretrain-scaling-dgx` branch. It documents the architecture, pretraining setup,
and recorded Curiosity v2 smoke tests as of **2026-12-04**. It does not identify
a completed, released pretraining checkpoint. Final training duration, token
count, evaluation results, release identifier, authors, and license remain to
be supplied for the chosen release.

The model is designed for Italian next-token prediction and research on small
language-model pretraining and scaling. The documented setup is base
pretraining; no instruction tuning, preference optimization, or safety alignment
is established by the evidence reviewed here. Chat-related tokenizer symbols
alone do not establish conversational capabilities.

## Architecture

| Property | Value |
|---|---|
| Model type | Decoder-only, pre-normalized Transformer |
| Parameters | 299,505,408 total/trainable, reported in the benchmark notes |
| Transformer blocks | 18 |
| Hidden dimension | 768 |
| Attention | Causal grouped-query attention; 6 query heads, 3 key/value heads |
| Head dimension | 128 |
| Feed-forward network | SwiGLU, intermediate dimension 6,144 |
| Normalization | RMSNorm; additional query/key RMSNorm before RoPE |
| Position encoding | RoPE, base 10,000 |
| Context limit | 1,024 tokens |
| Vocabulary | 16,384 tokens |
| Output head | Tied to input token embeddings |
| Q/K/V parameters | Separate projections, concatenated for the forward projection |
| Attention projection bias | Disabled |
| FFN linear biases | Enabled |
| Dropout | 0.0 |
| Canon convolution layers | Disabled |
| Initialization | `gpt_scaled`, standard deviation 0.02; residual output projections scaled by `1/sqrt(2 × 18)` |

The architecture preset describes inspiration from Ai2's Olmicro. This is a
local implementation, not evidence that it reproduces another model's training
recipe or results. Native PyTorch scaled-dot-product attention provides causal
attention; kernel selection depends on the runtime.

## Data and tokenizer

The recorded Curiosity smoke setup uses `TorteLLM/fw2-hq-filtered`, with source
snapshot `3c498cd34b6d122d7c27ce17bf0783fd5ba7e813`. The download record has
`finalized=false`; this is not evidence that the full corpus was acquired or
used for training. The smoke preparation used Chunk 2. A final release needs
its own complete dataset manifests, revisions, filtering description, split
identities, and consumed-token count.

The recorded `fw2hq_16k` tokenizer is SentencePiece BPE with full character
coverage and byte fallback. It was trained on 1,073,743,418 bytes from 342,915
Chunk-2 training documents; 7,008 validation-bucket documents were excluded
using `val_holdout_permille=20` (a 2% bucket allocation).

| Token | ID |
|---|---:|
| UNK | 0 |
| BOS | 1 |
| EOS | 2 |
| PAD | 3 |
| `<system>` | 4 |
| `<user>` | 5 |
| `<assistant>` | 6 |

Recorded tokenizer SHA-256:
`58079957bd47e1665c7e0382a4c8e630d4e61cd1357e657df01d5266114824bc`.

Smoke artifacts contain 100,000,000 training tokens (`fw2hq_smoke_train`) and
5,000,000 validation tokens (`fw2hq_smoke_val`). These are artifact sizes, not
the number of tokens consumed by the smoke run. Documents are encoded as
`[BOS, content..., EOS]` into flat little-endian uint16 shards with metadata.
Training uses shifted next-token targets and may span document boundaries.

## Training setup

Training uses the shared `PretrainingTrainer`, single-node DistributedDataParallel
via `torchrun`, and BF16 autocast with FP32 parameters and optimizer state.
The recorded hardware is **8 NVIDIA B300 GPUs on Curiosity v2**. The benchmark
stack was Python 3.12, PyTorch 2.9.1+cu128, Triton 3.5.1, CUDA 12.9.1 `ptxas`,
and `torch.compile(mode="default")`.

| Setting | 300M tuned preset | Recorded smoke preset |
|---|---|---|
| Objective | Next-token cross-entropy | Same |
| Optimizer | Muon for hidden matrices, AdamW for remaining parameters | Same |
| Base learning rate | 0.0015 | Same |
| Muon LR multiplier / momentum | 1.0 / 0.95 | Same |
| Muon update | Nesterov; 5 Newton–Schulz iterations; `match_rms_adamw` adjustment | Same |
| AdamW betas / epsilon | (0.9, 0.95) / 1e-8 | Same |
| Weight decay | 0.05; norms, biases and tied embeddings excluded | Same |
| Schedule | Warmup–stable–decay; final 20% decay; minimum LR 0 | Same |
| Warmup | 219 steps | 10 steps |
| Batch size per GPU | 16 | 16 |
| Gradient accumulation | 1 | 1 |
| Gradient clipping | Global norm 1.0 | Same |
| Z-loss coefficient | 0.0 | Same |
| Seed | 42 (schema default) | Same unless overridden |
| Step cap | No cap (schema default); dataset/epochs determine horizon | 60 |
| Validation | Every 149 steps, 14 batches | Every 20 steps, 16 batches |

At eight GPUs, batch size 16, accumulation 1 and sequence length 1,024, an
optimizer update processes 131,072 target tokens. Sixty completed updates
therefore imply **7,864,320 training-token presentations**, rather than a full
pass through the 100M-token artifact. These settings describe presets and the
recorded smoke configuration; the selected checkpoint's embedded resolved
configuration must be used for a final release.

## Recorded evaluation

The following values are transcribed from the local benchmark notes. Remote
checkpoints and raw cluster logs were not independently inspected for this card.

| Smoke run | Final step | Training loss | Validation loss |
|---|---:|---:|---:|
| `smoke_300m_ddp` | 60 | 5.461893439 | 5.440404266 |
| `smoke_300m_ddp_resume` (resumed from step 30) | 60 | 5.46184814 | 5.440421462 |

Validation uses token-weighted cross-entropy with an ordered loader and the
configured validation-batch limit. These smoke scores should not be presented
as full-artifact evaluation or final model quality. The small fresh/resumed
differences establish approximate agreement in this test, not bitwise replay.
No downstream Italian benchmark, contamination audit, safety evaluation, or
human evaluation has been established for this variant in the reviewed evidence.
Historical results for other model sizes or datasets do not measure this model.

## Efficiency observations

The pre-optimization batch-size sweep (`job 15946`) recorded a median
**2,194,956.9 tokens/s** across eight B300 GPUs at batch size 64 per GPU,
1,024-token sequences, accumulation 1 and compilation enabled. Reported step
time was 238.86 ms and peak allocated memory was 75.43 GiB per GPU.
This measures training throughput, not generation speed or end-to-end training
time. Compilation, validation, checkpointing and job setup affect total time.
The subsequent BatchedMuon and synchronization changes have no measured
Curiosity result in the reviewed notes; the baseline does not validate their
performance. Full-run GPU-hours, energy use and emissions are unreported.

## Intended uses and limitations

Intended uses include Italian language-model research, controlled pretraining
experiments, and downstream adaptation after appropriate evaluation. The
1,024-token context is a hard implementation limit. Multilingual performance,
reasoning, factual reliability, and instruction following have not been
established. Generated text may contain errors, biased or offensive material,
or memorized training content. Privacy, memorization, and training/evaluation
overlap have not been audited for this variant. The smoke checkpoint alone
does not support claims of production readiness or use in consequential
decisions without additional task-specific validation and safeguards.

## Local usage

Use the repository's checkpoint loader and the exact matching tokenizer:

```bash
uv run python src/pavullmo/generate.py /path/to/run \
  /path/to/fw2hq_16k/tokenizer.model \
  --checkpoint checkpoints/step_00000060.pt
```

Paths are placeholders. The run must contain the selected checkpoint; do not
substitute another 16K tokenizer merely because its vocabulary size matches.
The loader uses the current checkpoint's embedded model configuration and
supports CPU or CUDA. This repository does not establish Hugging Face
`AutoModelForCausalLM` compatibility or a published weights download.

## Release information still required

- Model owner/authors, contact, published model identifier and citation.
- Selected checkpoint filename, SHA-256, exact training-code revision and resolved config.
- Final tokenizer files, hash verification, and tokenizer training manifest.
- Complete training/validation manifests, dataset terms, filtering/deduplication and overlap checks.
- Actual completed steps, token presentations, training dates and GPU-hours.
- Final held-out loss with evaluation coverage, downstream benchmarks and limitations.
- Explicit model-weight and code licenses, plus confirmation of applicable data obligations.

No repository license file was found during this review; no weight license is
assigned by this draft. Dataset availability alone does not establish rights
to redistribute the data or model.

## Evidence and provenance

This card was compiled from the working tree on `pretrain-scaling-dgx`, whose
HEAD was `bd71b96a59a252166f0d9b85a9993cd6ceaed8ec`. Training/optimizer files
had local modifications, so that commit alone does not identify the complete
reviewed implementation or the code used by the recorded cluster jobs.

- [Architecture preset](src/pavullmo/configs/300m_config.toml) and [tuned settings](src/pavullmo/configs/300m_tuned_config.toml).
- [Smoke preset](src/pavullmo/configs/curiosity_300m_smoke_config.toml), [Curiosity preset](src/pavullmo/configs/curiosity_config.toml), and [DDP preset](src/pavullmo/configs/ddp_config.toml).
- [Model implementation](src/model/model.py), [configuration defaults](src/config/schema.py), and [shared trainer](src/components/pretraining_trainer.py).
- [Recorded smoke tests and benchmarks](notes/curiosity_benchmarks.md) and [cluster setup](notes/curiosity_setup.md).
- [Generation entry point](src/pavullmo/generate.py) and [repository usage](README.md).
