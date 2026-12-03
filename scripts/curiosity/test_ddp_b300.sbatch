#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-ddp-test
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b300:8
#SBATCH --time=00:10:00
#SBATCH --output=slurm-ddp-test-%j.out

# Submit from ~/pavullmo with logs in $HOME/logs/slurm:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/ddp-test-%j.out" scripts/curiosity/test_ddp_b300.sbatch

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
setup_job_scratch
configure_b300_triton

cd "$REPO_DIR"

TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"
if [[ ! -x "$TORCHRUN_BIN" ]]; then
    echo "ERROR: torchrun not found at $TORCHRUN_BIN. Run setup_env.sbatch first." >&2
    exit 1
fi

echo "=== 8x B300 NCCL DDP SMOKE TEST ==="
nvidia-smi -L

cat > "$JOB_SCRATCH/ddp_smoke.py" <<'PY'
import time
import torch

from components.distributed import init_distributed
from config import DistributedConfig

ctx = init_distributed(
    DistributedConfig(strategy="ddp", backend="nccl", timeout_seconds=300),
    device_selector=lambda local_rank: torch.device("cuda", local_rank or 0),
)
try:
    t0 = time.perf_counter()
    tensor = torch.full((1024, 1024), float(ctx.rank + 1), device=ctx.device, dtype=torch.bfloat16)
    reduced = ctx.all_reduce_sum(tensor)
    torch.cuda.synchronize(ctx.device)
    elapsed = time.perf_counter() - t0

    expected = float(ctx.world_size * (ctx.world_size + 1) // 2)
    actual = float(reduced[0, 0].item())
    if abs(actual - expected) > 1e-2:
        raise RuntimeError(f"rank {ctx.rank} all_reduce mismatch: got {actual}, expected {expected}")

    props = torch.cuda.get_device_properties(ctx.device)
    ctx.barrier()
    if ctx.is_main:
        print(
            f"8x B300 DDP NCCL check PASSED: world_size={ctx.world_size}, "
            f"gpu={props.name} (sm_{props.major}{props.minor}), "
            f"all_reduce_sum={actual:.1f} in {elapsed*1000:.1f}ms",
            flush=True,
        )
finally:
    ctx.destroy()
PY

"$TORCHRUN_BIN" --standalone --nproc_per_node=8 "$JOB_SCRATCH/ddp_smoke.py"
