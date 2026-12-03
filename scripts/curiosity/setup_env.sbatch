#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-setup
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:b300:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-setup-%j.out

# Submit from ~/pavullmo with logs in $HOME/logs/slurm:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/setup-%j.out" scripts/curiosity/setup_env.sbatch

set -euo pipefail

if [[ -n "${REPO_DIR:-}" && -f "$REPO_DIR/scripts/curiosity/common.sh" ]]; then
    :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/curiosity/common.sh" ]]; then
    REPO_DIR="$SLURM_SUBMIT_DIR"
elif [[ -f "$PWD/scripts/curiosity/common.sh" ]]; then
    REPO_DIR="$PWD"
elif [[ -f "$HOME/pavullmo/scripts/curiosity/common.sh" ]]; then
    REPO_DIR="$HOME/pavullmo"
else
    echo "ERROR: Could not locate pavullmo repository." >&2
    exit 1
fi
export REPO_DIR

# shellcheck disable=SC1091
source "$REPO_DIR/scripts/curiosity/common.sh"
require_compute_node
resolve_team_dir_optional
load_curiosity_modules
setup_job_scratch
configure_b300_triton

cd "$REPO_DIR"

echo "=== NODE & ENVIRONMENT ==="
hostname
uname -a
git status -sb
uv --version
nvidia-smi -L
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | tail -n 2
fi
echo "TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-<bundled>}"
if [[ -n "${CURIOSITY_TEAM_DIR:-}" ]]; then
    df -h "$HOME" "$CURIOSITY_TEAM_DIR" "$JOB_SCRATCH"
else
    df -h "$HOME" "$JOB_SCRATCH"
fi

echo "=== UV SYNC (LOCKED PYTHON 3.12) ==="
uv sync --frozen --python 3.12

echo "=== PAVULLMO-CHECK ==="
set +e
.venv/bin/pavullmo-check
PAVULLMO_CHECK_STATUS=$?
set -e
echo "pavullmo-check exit code: $PAVULLMO_CHECK_STATUS"

echo "=== B300 (SM_103) READINESS PROBE ==="
.venv/bin/python - <<'PY'
import sys
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from config import ModelConfig
from model import DecoderTransformer

print(f"Python:          {sys.version.split()[0]}")
print(f"PyTorch:         {torch.__version__}")
print(f"PyTorch CUDA:    {torch.version.cuda}")
print(f"cuDNN:           {torch.backends.cudnn.version()}")

assert torch.cuda.is_available(), "CUDA is not available"
device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(device)
print(f"GPU:             {props.name}")
print(f"Compute cap.:    {props.major}.{props.minor}")
print(f"VRAM:            {props.total_memory / 2**30:.1f} GiB")
assert torch.cuda.is_bf16_supported(), "BF16 is not supported"

# 1. Default SDPA with 300M GQA shape (6 query heads, 3 KV heads, head_dim=128)
q = torch.randn(2, 6, 1024, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(2, 3, 1024, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(2, 3, 1024, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
out.float().square().mean().backward()
torch.cuda.synchronize()
print("Default GQA SDPA (fwd+bwd): PASSED")

# 2. Individual SDPA backend diagnostics (non-fatal if at least default SDPA works)
for name, backend in (
    ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
    ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
):
    try:
        bq, bk, bv = (
            torch.randn(1, 4, 128, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(3)
        )
        with sdpa_kernel(backend):
            bo = F.scaled_dot_product_attention(bq, bk, bv, is_causal=True)
            bo.float().square().mean().backward()
        torch.cuda.synchronize()
        print(f"SDPA {name}: PASSED")
    except Exception as exc:
        print(f"SDPA {name}: FAILED ({type(exc).__name__}: {exc})")

# 3. Compiled DecoderTransformer forward+backward (canon_layers=False matches 300M+ presets)
cfg = ModelConfig(
    vocab_size=256,
    n_blocks=2,
    embed_dim=256,
    attn_heads=4,
    num_kv_heads=2,
    ffn_dim=768,
    seq_len=128,
    qk_norm=True,
    split_qkv_projections=True,
    canon_layers=False,
)
model = DecoderTransformer(cfg).to(device)
compiled = torch.compile(model)
tokens = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len), device=device)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    logits = compiled(tokens)
    loss = logits.float().square().mean()
loss.backward()
torch.cuda.synchronize()
print("Compiled DecoderTransformer (fwd+bwd): PASSED")

# 4. Non-fatal causal_conv1d probe (only needed if canon_layers=true)
try:
    from causal_conv1d import causal_conv1d_fn

    x = torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = causal_conv1d_fn(x, w, bias=None, activation=None)
    y.float().square().mean().backward()
    torch.cuda.synchronize()
    print("causal_conv1d probe: PASSED")
except Exception as exc:
    print(
        f"causal_conv1d probe: WARN ({type(exc).__name__}: {exc}). "
        "Safe for 300m_tuned_config (canon_layers=false); rebuild causal-conv1d from source if canon_layers=true."
    )
PY

echo "=== CPU UNIT TESTS ==="
PYTHONPATH="$REPO_DIR/tests${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -m unittest -v \
    tests/test_config.py \
    tests/test_layout.py \
    tests/test_download_hf_dataset.py \
    tests/test_pretrain_entrypoints.py

echo "=== DISK USAGE ==="
du -sh "$HOME" "$REPO_DIR/.venv"
echo "Setup and B300 readiness check completed successfully."
