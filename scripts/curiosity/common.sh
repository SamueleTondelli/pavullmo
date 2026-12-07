#!/usr/bin/env bash
# Shared environment, login-node guard, scratch setup, and quota safety helpers
# for Curiosity v2 SLURM scripts.

if [[ -f "$HOME/.config/pavullmo/curiosity.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$HOME/.config/pavullmo/curiosity.env"
    set +a
fi

resolve_repo_dir() {
    if [[ -n "${REPO_DIR:-}" && -f "$REPO_DIR/scripts/curiosity/common.sh" ]]; then
        export REPO_DIR
        return 0
    fi
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/curiosity/common.sh" ]]; then
        export REPO_DIR="$SLURM_SUBMIT_DIR"
        return 0
    fi
    if [[ -f "$PWD/scripts/curiosity/common.sh" ]]; then
        export REPO_DIR="$PWD"
        return 0
    fi
    if [[ -f "$HOME/pavullmo/scripts/curiosity/common.sh" ]]; then
        export REPO_DIR="$HOME/pavullmo"
        return 0
    fi
    echo "ERROR: Could not locate pavullmo repository. Set REPO_DIR or submit from repo root." >&2
    return 1
}

require_compute_node() {
    local host_short
    host_short="$(hostname -s 2>/dev/null || hostname)"
    if [[ "${ALLOW_LOGIN_NODE:-0}" != "1" ]] && { [[ -z "${SLURM_JOB_ID:-}" ]] || [[ "$host_short" == slogin* ]]; }; then
        echo "ERROR: Curiosity policy forbids builds/compute/downloads on login node ($host_short)." >&2
        echo "Submit via sbatch/srun (e.g. -A cic-hackathon -p cineca --qos=cic-team05)." >&2
        return 1
    fi
}

resolve_team_dir() {
    local candidate="${CURIOSITY_TEAM_DIR:-}"
    if [[ -z "$candidate" && ( -d "$HOME/cic-team05" || -L "$HOME/cic-team05" ) ]]; then
        candidate="$(readlink -e "$HOME/cic-team05" 2>/dev/null || true)"
    fi
    if [[ -z "$candidate" ]]; then
        echo "ERROR: CURIOSITY_TEAM_DIR is unset and $HOME/cic-team05 could not be resolved." >&2
        echo "Note: /lustre is mounted on compute nodes only, and hackathon_teams requires cluster permissions." >&2
        echo "Set CURIOSITY_TEAM_DIR in $HOME/.config/pavullmo/curiosity.env" >&2
        return 1
    fi
    if [[ ! -d "$candidate" || ! -w "$candidate" ]]; then
        echo "ERROR: Team directory is missing or not writable: $candidate" >&2
        return 1
    fi
    export CURIOSITY_TEAM_DIR="$candidate"
}

resolve_team_dir_optional() {
    local candidate="${CURIOSITY_TEAM_DIR:-}"
    if [[ -z "$candidate" && ( -d "$HOME/cic-team05" || -L "$HOME/cic-team05" ) ]]; then
        candidate="$(readlink -e "$HOME/cic-team05" 2>/dev/null || true)"
    fi
    if [[ -n "$candidate" && -d "$candidate" && -w "$candidate" ]]; then
        export CURIOSITY_TEAM_DIR="$candidate"
        return 0
    fi
    echo "[warn] Team shared directory is currently unavailable or not writable (${candidate:-unset}); continuing without team Lustre." >&2
    export CURIOSITY_TEAM_DIR=""
    return 0
}

cleanup_job_scratch() {
    if [[ "${JOB_SCRATCH_MANAGED_BY_US:-0}" == "1" && -n "${JOB_SCRATCH:-}" ]]; then
        case "$JOB_SCRATCH" in
            /raid/storage/*|/tmp/*)
                rm -rf -- "$JOB_SCRATCH" || true
                ;;
        esac
    fi
}

setup_job_scratch() {
    local job_tag="${SLURM_JOB_ID:-$$}"
    local safe_user="${USER:-$(id -un)}"
    JOB_SCRATCH_MANAGED_BY_US=0

    if [[ -n "${SLURM_JOB_ID:-}" && -d "/raid/${SLURM_JOB_ID}" && -w "/raid/${SLURM_JOB_ID}" ]]; then
        JOB_SCRATCH="/raid/${SLURM_JOB_ID}"
    elif [[ -d "/raid/storage" && -w "/raid/storage" ]]; then
        JOB_SCRATCH="$(mktemp -d "/raid/storage/${safe_user}-${job_tag}-XXXXXX")"
        chmod 700 "$JOB_SCRATCH"
        JOB_SCRATCH_MANAGED_BY_US=1
    else
        JOB_SCRATCH="$(mktemp -d "/tmp/${safe_user}-${job_tag}-XXXXXX")"
        chmod 700 "$JOB_SCRATCH"
        JOB_SCRATCH_MANAGED_BY_US=1
    fi

    export JOB_SCRATCH JOB_SCRATCH_MANAGED_BY_US
    export TMPDIR="$JOB_SCRATCH/tmp"
    export UV_CACHE_DIR="$JOB_SCRATCH/uv-cache"
    export UV_LINK_MODE=copy
    export HF_HOME="$JOB_SCRATCH/hf-cache"
    export HF_XET_CACHE="$JOB_SCRATCH/hf-cache/xet"
    export HF_HUB_CACHE="$JOB_SCRATCH/hf-cache/hub"
    export HF_ASSETS_CACHE="$JOB_SCRATCH/hf-cache/assets"
    export TORCHINDUCTOR_CACHE_DIR="$JOB_SCRATCH/torch-cache/inductor"
    export TRITON_CACHE_DIR="$JOB_SCRATCH/torch-cache/triton"

    mkdir -p \
        "$TMPDIR" \
        "$UV_CACHE_DIR" \
        "$HF_XET_CACHE" \
        "$HF_HUB_CACHE" \
        "$HF_ASSETS_CACHE" \
        "$TORCHINDUCTOR_CACHE_DIR" \
        "$TRITON_CACHE_DIR"

    trap cleanup_job_scratch EXIT
}

load_curiosity_modules() {
    if type module >/dev/null 2>&1; then
        module load python312 2>/dev/null || true
        module load py-uv/0.11.31 2>/dev/null || module load py-uv 2>/dev/null || true
    fi
    if ! command -v uv >/dev/null 2>&1 && [[ -x "$HOME/.local/bin/uv" ]]; then
        export PATH="$HOME/.local/bin:$PATH"
    fi
    if ! command -v uv >/dev/null 2>&1; then
        echo "ERROR: 'uv' not found in PATH after loading modules." >&2
        return 1
    fi
}

configure_b300_triton() {
    if type module >/dev/null 2>&1; then
        module load cuda12.9/toolkit/12.9.1 2>/dev/null || true
    fi
    local ptxas_bin=""
    if command -v ptxas >/dev/null 2>&1; then
        ptxas_bin="$(command -v ptxas)"
    elif [[ -x "/cm/shared/apps/cuda12.9/toolkit/12.9.1/bin/ptxas" ]]; then
        ptxas_bin="/cm/shared/apps/cuda12.9/toolkit/12.9.1/bin/ptxas"
    fi
    if [[ -n "$ptxas_bin" && -x "$ptxas_bin" ]]; then
        export TRITON_PTXAS_PATH="$ptxas_bin"
        export TRITON_PTXAS_BLACKWELL_PATH="$ptxas_bin"
    else
        echo "[warn] CUDA 12.9+ ptxas not found; torch.compile on B300 (sm_103a) may fail." >&2
    fi
}

ensure_hf_token_file() {
    local token_file="${HF_TOKEN_FILE:-$HOME/.secrets/hf_token}"
    if [[ -n "${HF_TOKEN:-}" || -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
        return 0
    fi
    if [[ ! -f "$token_file" ]]; then
        echo "ERROR: HF token file not found: $token_file" >&2
        echo "Create it with chmod 600 (see notes/curiosity_setup.md Phase 2)." >&2
        return 1
    fi
    local mode
    mode="$(stat -c '%a' "$token_file")"
    if [[ "$mode" != "600" && "$mode" != "400" ]]; then
        echo "ERROR: Unsafe permissions ($mode) on $token_file. Run: chmod 600 $token_file" >&2
        return 1
    fi
    if [[ ! -s "$token_file" ]]; then
        echo "ERROR: HF token file is empty: $token_file" >&2
        return 1
    fi
}

detect_allocated_gpus() {
    local count=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        count="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
        if [[ "$count" =~ ^[1-9][0-9]*$ ]]; then
            printf '%s\n' "$count"
            return 0
        fi
    fi
    if [[ "${SLURM_GPUS_ON_NODE:-}" =~ ([1-9][0-9]*)$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
        return 0
    fi
    printf '1\n'
}
