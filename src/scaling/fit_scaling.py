"""Fit and plot language-model scaling laws from validation losses."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.stats import qmc


REQUIRED_COLUMNS = {
    "tokenizer",
    "parameters",
    "train_tokens",
    "validation_loss",
}
HUBER_DELTA = 0.05
COEFFICIENT_BOUNDS = (1e-6, 1e7)
EXPONENT_BOUNDS = (0.01, 2.0)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "artifacts" / "datasets"


@dataclass(frozen=True)
class ScalingData:
    tokenizer: str
    parameters: np.ndarray
    train_tokens: np.ndarray
    validation_loss: np.ndarray
    parameter_reference: float
    token_reference: float
    flops_per_token: np.ndarray | None = None

    @property
    def normalized_parameters(self) -> np.ndarray:
        return self.parameters / self.parameter_reference

    @property
    def normalized_tokens(self) -> np.ndarray:
        return self.train_tokens / self.token_reference


@dataclass(frozen=True)
class LawFit:
    name: str
    result: OptimizeResult
    normalized_coefficients: dict[str, float]
    raw_coefficients: dict[str, float]
    mape: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit Skaling and Chinchilla laws for one tokenizer and plot the "
            "data- and model-scaling curves."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="CSV containing tokenizer, parameters, train_tokens, validation_loss",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Value from the CSV tokenizer column, for example 8k",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional output image path; when omitted, open an interactive "
            "Matplotlib window"
        ),
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        help="Optional path for fitted coefficients and diagnostics",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=256,
        help="Number of Sobol-initialized L-BFGS-B fits per law (default: 256)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sobol initialization seed (default: 42)",
    )
    parser.add_argument(
        "--max-floor",
        type=float,
        default=3.0,
        help="Upper bound for irreducible loss E (default: 3.0)",
    )
    parser.add_argument(
        "--extrapolation-factor",
        type=float,
        default=2.0,
        help=(
            "Extend plots this far beyond the largest observed N and D; "
            "1 disables extrapolation (default: 2.0)"
        ),
    )
    parser.add_argument(
        "--compute-budget",
        "--compute-budgets",
        dest="compute_budgets",
        type=float,
        nargs="+",
        action="extend",
        default=[],
        metavar="FLOPS",
        help=(
            "Additional compute budgets in FLOPs. May be passed more than "
            "once; automatic budgets are derived from the N-D grid and the "
            "extrapolation factor."
        ),
    )
    parser.add_argument(
        "--plot-bpb",
        action="store_true",
        help=(
            "Plot validation bits per source byte instead of raw validation "
            "loss; fitting remains in nats per token"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=(
            "Dataset artifact root used by --plot-bpb "
            f"(default: {DEFAULT_DATASET_DIR})"
        ),
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        help=(
            "Explicit validation artifact directory used by --plot-bpb "
            "(overrides --dataset-dir / validation_<tokenizer>)"
        ),
    )
    parser.add_argument(
        "--source-bytes",
        type=int,
        help=(
            "Explicit validation source UTF-8 byte count for --plot-bpb when "
            "metadata.json predates source_text_byte_count"
        ),
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Optional bootstrap resamples for parameter confidence intervals (default: 0)",
    )
    parser.add_argument(
        "--leave-largest-out",
        action="store_true",
        help="Evaluate extrapolation error by holding out the highest-compute tier",
    )
    parser.add_argument(
        "--isoflops",
        action="store_true",
        help="Group points into empirical IsoFLOPs buckets and fit quadratic optima",
    )
    return parser.parse_args(argv)


def exact_flops_breakdown(config: Any) -> dict[str, int]:
    """Compute forward+backward FLOPs/token (3x forward MACs) for a DecoderTransformer config.

    Includes:
    - Transformer linear GEMMs: 6 * n_blocks * (attn_proj + ffn_proj)
    - Causal self-attention QK^T + AV (half-triangle forward, 3x fwd+bwd): 6 * n_blocks * seq_len * d
    - Tied output-head logits GEMM: 6 * vocab_size * d
    - Optional Canon depthwise convolutions: 6 * n_blocks * kernel_size * width_sum
    """
    n_blocks = int(config.n_blocks)
    embed_dim = int(config.embed_dim)
    attn_heads = int(config.attn_heads)
    kv_heads = int(getattr(config, "num_kv_heads", 0) or attn_heads)
    head_dim = embed_dim // attn_heads
    kv_dim = kv_heads * head_dim
    ffn_dim = int(config.ffn_dim)
    seq_len = int(config.seq_len)
    vocab_size = int(config.vocab_size)

    attn_proj = embed_dim * (embed_dim + 2 * kv_dim) + embed_dim * embed_dim
    ffn_proj = 3 * embed_dim * ffn_dim
    linear_block_flops = 6 * n_blocks * (attn_proj + ffn_proj)
    head_flops = 6 * vocab_size * embed_dim
    attention_flops = 6 * n_blocks * seq_len * embed_dim
    canon_flops = 0
    if bool(getattr(config, "canon_layers", False)):
        kernel = int(getattr(config, "canon_kernel_size", 4))
        canon_width = 2 * embed_dim + (embed_dim + 2 * kv_dim) + 2 * ffn_dim
        canon_flops = 6 * n_blocks * kernel * canon_width
    total_flops = linear_block_flops + head_flops + attention_flops + canon_flops
    return {
        "linear_block_flops_per_token": linear_block_flops,
        "head_flops_per_token": head_flops,
        "attention_flops_per_token": attention_flops,
        "canon_flops_per_token": canon_flops,
        "total_flops_per_token": total_flops,
    }


def exact_flops_per_token(config: Any) -> int:
    """Return total forward+backward FLOPs per token for ModelConfig."""
    return exact_flops_breakdown(config)["total_flops_per_token"]


def geometric_mean(values: np.ndarray) -> float:
    return float(np.exp(np.mean(np.log(values))))


def validation_bpb_scale(
    dataset_dir: Path,
    tokenizer: str,
    *,
    validation_dir: Path | None = None,
    source_bytes: int | None = None,
) -> tuple[float, int, int]:
    if validation_dir is not None:
        raw_val_dir = validation_dir.expanduser()
        if raw_val_dir.is_symlink():
            raise ValueError(f"refusing symlink validation directory: {raw_val_dir}")
        resolved_validation_dir = raw_val_dir.resolve()
    else:
        if "/" in tokenizer or "\\" in tokenizer or ".." in tokenizer or "\x00" in tokenizer:
            raise ValueError(f"invalid tokenizer dataset name: {tokenizer!r}")
        raw_dataset_dir = dataset_dir.expanduser()
        if raw_dataset_dir.is_symlink():
            raise ValueError(f"refusing symlink dataset directory: {raw_dataset_dir}")
        dataset_root = raw_dataset_dir.resolve()
        dir_name = f"validation_{tokenizer}" if tokenizer else "validation"
        raw_val_dir = dataset_root / dir_name
        if raw_val_dir.is_symlink():
            raise ValueError(f"refusing symlink validation directory: {raw_val_dir}")
        resolved_validation_dir = raw_val_dir.resolve()
        if resolved_validation_dir.parent != dataset_root:
            raise ValueError(f"invalid tokenizer dataset name: {tokenizer!r}")

    metadata_path = resolved_validation_dir / "metadata.json"
    if metadata_path.is_symlink():
        raise ValueError(f"refusing symlink validation metadata: {metadata_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"validation metadata for tokenizer {tokenizer!r} not found: "
            f"{metadata_path}"
        )
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    token_count = metadata.get("token_count")
    source_byte_count = (
        source_bytes
        if source_bytes is not None
        else metadata.get("source_text_byte_count")
    )
    if (
        not isinstance(token_count, int)
        or isinstance(token_count, bool)
        or token_count <= 0
    ):
        raise ValueError(f"invalid token_count in {metadata_path}")
    if (
        not isinstance(source_byte_count, int)
        or isinstance(source_byte_count, bool)
        or source_byte_count <= 0
    ):
        raise ValueError(
            f"invalid or missing source_text_byte_count in {metadata_path}; "
            "pass --source-bytes to override"
        )

    scale = token_count / (source_byte_count * math.log(2.0))
    return scale, token_count, source_byte_count


def read_scaling_data(csv_path: Path, tokenizer: str) -> ScalingData:
    if not csv_path.is_file():
        raise FileNotFoundError(f"scaling-loss CSV does not exist: {csv_path}")

    rows: list[tuple[float, float, float, float | None]] = []
    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or ())
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(
                f"{csv_path} is missing required columns: {', '.join(sorted(missing))}"
            )
        has_flops_col = "flops_per_token" in columns

        for line_number, row in enumerate(reader, start=2):
            raw_tokenizer = row.get("tokenizer")
            if raw_tokenizer is None:
                raise ValueError(
                    f"missing tokenizer column value in {csv_path} line {line_number}"
                )
            if raw_tokenizer.strip().casefold() != tokenizer.casefold():
                continue
            try:
                parameters = float(row["parameters"])
                train_tokens = float(row["train_tokens"])
                validation_loss = float(row["validation_loss"])
                flops_val: float | None = None
                if has_flops_col:
                    raw_flops = (row.get("flops_per_token") or "").strip()
                    if raw_flops:
                        parsed_flops = float(raw_flops)
                        if not math.isfinite(parsed_flops) or parsed_flops <= 0.0:
                            raise ValueError("flops_per_token must be finite and positive")
                        flops_val = parsed_flops
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid numeric value in {csv_path} line {line_number}"
                ) from error

            values = (parameters, train_tokens, validation_loss)
            if not all(math.isfinite(value) and value > 0.0 for value in values):
                raise ValueError(
                    f"all numeric values must be finite and positive in "
                    f"{csv_path} line {line_number}"
                )
            rows.append((*values, flops_val))

    if not rows:
        raise ValueError(f"no rows found for tokenizer {tokenizer!r} in {csv_path}")

    parameters = np.asarray([r[0] for r in rows], dtype=np.float64)
    train_tokens = np.asarray([r[1] for r in rows], dtype=np.float64)
    validation_loss = np.asarray([r[2] for r in rows], dtype=np.float64)
    flops_arr: np.ndarray | None = None
    if all(r[3] is not None for r in rows):
        flops_arr = np.asarray([float(r[3]) for r in rows], dtype=np.float64)
    unique_points = np.unique(np.column_stack((parameters, train_tokens)), axis=0)

    if len(unique_points) < 7:
        raise ValueError(
            "Skaling has six free parameters; provide at least seven distinct "
            f"(parameters, train_tokens) points, found {len(unique_points)}"
        )
    if len(np.unique(parameters)) < 2 or len(np.unique(train_tokens)) < 2:
        raise ValueError("the selected tokenizer needs variation in both N and D")

    return ScalingData(
        tokenizer=tokenizer,
        parameters=parameters,
        train_tokens=train_tokens,
        validation_loss=validation_loss,
        parameter_reference=geometric_mean(parameters),
        token_reference=geometric_mean(train_tokens),
        flops_per_token=flops_arr,
    )


def predict(
    theta: np.ndarray,
    normalized_parameters: np.ndarray,
    normalized_tokens: np.ndarray,
    fixed_k: float | None,
) -> np.ndarray:
    log_a, log_b, alpha, beta = theta[:4]
    if fixed_k is None:
        k = theta[4]
        floor = theta[5]
    else:
        k = fixed_k
        floor = theta[4]

    size_term = np.exp(log_a) * normalized_parameters ** (-alpha)
    data_term = np.exp(log_b) * normalized_tokens ** (-beta)
    return (size_term + data_term) ** k + floor


def make_objective(
    data: ScalingData,
    fixed_k: float | None,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    normalized_parameters = data.normalized_parameters
    normalized_tokens = data.normalized_tokens
    target = data.validation_loss
    log_parameters = np.log(normalized_parameters)
    log_tokens = np.log(normalized_tokens)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        log_a, log_b, alpha, beta = theta[:4]
        if fixed_k is None:
            k = theta[4]
            floor = theta[5]
        else:
            k = fixed_k
            floor = theta[4]

        size_term = np.exp(log_a - alpha * log_parameters)
        data_term = np.exp(log_b - beta * log_tokens)
        inner = size_term + data_term
        reducible = inner**k
        prediction = reducible + floor
        residual = np.log(prediction) - np.log(target)

        absolute_residual = np.abs(residual)
        huber = np.where(
            absolute_residual <= HUBER_DELTA,
            0.5 * residual**2,
            HUBER_DELTA * (absolute_residual - 0.5 * HUBER_DELTA),
        )
        huber_gradient = np.where(
            absolute_residual <= HUBER_DELTA,
            residual,
            HUBER_DELTA * np.sign(residual),
        )

        common = huber_gradient / prediction
        inner_power_gradient = k * inner ** (k - 1.0)
        prediction_gradients = [
            inner_power_gradient * size_term,
            inner_power_gradient * data_term,
            -inner_power_gradient * size_term * log_parameters,
            -inner_power_gradient * data_term * log_tokens,
        ]
        if fixed_k is None:
            prediction_gradients.append(reducible * np.log(inner))
        prediction_gradients.append(np.ones_like(prediction))

        gradient = np.asarray(
            [np.mean(common * value) for value in prediction_gradients],
            dtype=np.float64,
        )
        return float(np.mean(huber)), gradient

    return objective


def sobol_starts(
    bounds: list[tuple[float, float]], restarts: int, seed: int
) -> np.ndarray:
    sampler = qmc.Sobol(d=len(bounds), scramble=True, seed=seed)
    exponent = math.ceil(math.log2(restarts))
    unit_starts = sampler.random_base2(exponent)[:restarts]
    lower = np.asarray([bound[0] for bound in bounds])
    upper = np.asarray([bound[1] for bound in bounds])
    return qmc.scale(unit_starts, lower, upper)


def fit_law(
    data: ScalingData,
    *,
    fixed_k: float | None,
    restarts: int,
    seed: int,
    max_floor: float,
) -> LawFit:
    floor_upper = min(max_floor, float(np.min(data.validation_loss)) - 1e-9)
    if floor_upper <= 0.0:
        raise ValueError("--max-floor and validation losses must permit E > 0")

    log_coefficient_bounds = tuple(np.log(COEFFICIENT_BOUNDS))
    bounds = [
        log_coefficient_bounds,
        log_coefficient_bounds,
        EXPONENT_BOUNDS,
        EXPONENT_BOUNDS,
    ]
    if fixed_k is None:
        bounds.append(EXPONENT_BOUNDS)
    bounds.append((0.0, floor_upper))

    objective = make_objective(data, fixed_k)
    best: OptimizeResult | None = None
    for start in sobol_starts(bounds, restarts, seed):
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 5_000, "ftol": 1e-14, "gtol": 1e-10},
        )
        if math.isfinite(float(result.fun)) and (
            best is None or result.fun < best.fun
        ):
            best = result

    if best is None:
        law_name = "Skaling" if fixed_k is None else "Chinchilla"
        raise RuntimeError(f"all optimization attempts failed for {law_name}")

    theta = np.asarray(best.x)
    log_a, log_b, alpha, beta = theta[:4]
    if fixed_k is None:
        k = float(theta[4])
        floor = float(theta[5])
        law_name = "Skaling"
    else:
        k = fixed_k
        floor = float(theta[4])
        law_name = "Chinchilla"

    a = float(np.exp(log_a))
    b = float(np.exp(log_b))
    normalized_coefficients = {
        "a": a,
        "b": b,
        "alpha": float(alpha),
        "beta": float(beta),
        "k": float(k),
        "E": floor,
    }
    raw_coefficients = {
        "A": a * data.parameter_reference ** float(alpha),
        "B": b * data.token_reference ** float(beta),
        "alpha": float(alpha),
        "beta": float(beta),
        "k": float(k),
        "E": floor,
    }
    fitted = predict(
        theta,
        data.normalized_parameters,
        data.normalized_tokens,
        fixed_k,
    )
    mape = float(np.mean(np.abs(fitted - data.validation_loss) / data.validation_loss))

    return LawFit(
        name=law_name,
        result=best,
        normalized_coefficients=normalized_coefficients,
        raw_coefficients=raw_coefficients,
        mape=100.0 * mape,
    )


def human_count(value: float, _position: float | None = None) -> str:
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if value >= scale:
            return f"{value / scale:g}{suffix}"
    return f"{value:g}"


def human_flops(value: float, _position: float | None = None) -> str:
    for scale, suffix in (
        (1e30, "Q"),
        (1e27, "R"),
        (1e24, "Y"),
        (1e21, "Z"),
        (1e18, "E"),
        (1e15, "P"),
        (1e12, "T"),
    ):
        if value >= scale:
            return f"{value / scale:g}{suffix}"
    return human_count(value)


def unobserved_grid_points(data: ScalingData) -> np.ndarray:
    unique_parameters = np.unique(data.parameters)
    unique_tokens = np.unique(data.train_tokens)
    discrete_parameters, discrete_tokens = np.meshgrid(
        unique_parameters, unique_tokens
    )
    discrete_pairs = np.column_stack(
        (discrete_parameters.ravel(), discrete_tokens.ravel())
    )
    observed_pairs = set(zip(data.parameters, data.train_tokens, strict=True))
    missing = [
        pair
        for pair in discrete_pairs
        if (pair[0], pair[1]) not in observed_pairs
    ]
    if not missing:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(missing, dtype=np.float64)


def derive_compute_budgets(
    data: ScalingData, extrapolation_factor: float
) -> list[float]:
    """Return grid compute budgets plus the plot's extrapolated upper corner."""
    unique_parameters = np.unique(data.parameters)
    unique_tokens = np.unique(data.train_tokens)
    grid_budgets = 6.0 * np.multiply.outer(unique_parameters, unique_tokens).ravel()
    extrapolated_corner_budget = (
        6.0
        * float(np.max(unique_parameters))
        * extrapolation_factor
        * float(np.max(unique_tokens))
        * extrapolation_factor
    )
    return sorted(
        {
            *(float(budget) for budget in grid_budgets),
            extrapolated_corner_budget,
        }
    )


def compute_optimal_allocation(
    fit: LawFit, compute_budget: float
) -> tuple[float, float]:
    """Minimize a fitted law subject to ``compute_budget = 6 * N * D``."""
    coefficients = fit.raw_coefficients
    a = coefficients["A"]
    b = coefficients["B"]
    alpha = coefficients["alpha"]
    beta = coefficients["beta"]
    nd_product = compute_budget / 6.0

    log_parameters = (
        math.log(alpha * a)
        - math.log(beta * b)
        + beta * math.log(nd_product)
    ) / (alpha + beta)
    parameters = math.exp(log_parameters)
    train_tokens = math.exp(math.log(nd_product) - log_parameters)
    return parameters, train_tokens


def compute_optimal_allocations(
    data: ScalingData,
    fits: list[LawFit],
    compute_budgets: list[float],
    validation_scale: float,
) -> list[dict[str, object]]:
    allocations: list[dict[str, object]] = []
    for compute_budget in compute_budgets:
        fit_allocations: dict[str, object] = {}
        for fit in fits:
            parameters, train_tokens = compute_optimal_allocation(
                fit, compute_budget
            )
            fixed_k = 1.0 if fit.name == "Chinchilla" else None
            predicted_metric = float(
                predict(
                    np.asarray(fit.result.x),
                    np.asarray([parameters / data.parameter_reference]),
                    np.asarray([train_tokens / data.token_reference]),
                    fixed_k,
                )[0]
                * validation_scale
            )
            fit_allocations[fit.name.lower()] = {
                "parameters": parameters,
                "train_tokens": train_tokens,
                "predicted_metric": predicted_metric,
            }
        allocations.append(
            {
                "flops": compute_budget,
                "fits": fit_allocations,
            }
        )
    return allocations


def print_optimal_allocations(
    allocations: list[dict[str, object]], validation_metric: str
) -> None:
    print("\nCompute-optimal allocations (C = 6ND):")
    print(
        f"{'FLOPs':>12} "
        f"{'Skaling N':>12} {'Skaling D':>12} {validation_metric:>16} "
        f"{'Chinchilla N':>13} {'Chinchilla D':>13} {validation_metric:>16}"
    )
    for row in allocations:
        fits = row["fits"]
        assert isinstance(fits, dict)
        skaling = fits["skaling"]
        chinchilla = fits["chinchilla"]
        assert isinstance(skaling, dict) and isinstance(chinchilla, dict)
        print(
            f"{human_flops(float(row['flops'])):>12} "
            f"{human_count(float(skaling['parameters'])):>12} "
            f"{human_count(float(skaling['train_tokens'])):>12} "
            f"{float(skaling['predicted_metric']):>16.8f} "
            f"{human_count(float(chinchilla['parameters'])):>13} "
            f"{human_count(float(chinchilla['train_tokens'])):>13} "
            f"{float(chinchilla['predicted_metric']):>16.8f}"
        )


def predict_unobserved_grid(
    data: ScalingData,
    fits: list[LawFit],
    validation_scale: float,
) -> list[dict[str, float | int]]:
    points = unobserved_grid_points(data)
    if not points.size:
        return []

    predictions: dict[str, np.ndarray] = {}
    for fit in fits:
        fixed_k = 1.0 if fit.name == "Chinchilla" else None
        predictions[fit.name.lower()] = predict(
            np.asarray(fit.result.x),
            points[:, 0] / data.parameter_reference,
            points[:, 1] / data.token_reference,
            fixed_k,
        ) * validation_scale

    return [
        {
            "parameters": int(parameters),
            "train_tokens": int(train_tokens),
            "skaling": float(predictions["skaling"][index]),
            "chinchilla": float(predictions["chinchilla"][index]),
        }
        for index, (parameters, train_tokens) in enumerate(points)
    ]


def print_unobserved_grid(
    predictions: list[dict[str, float | int]], validation_metric: str
) -> None:
    print(f"\nUnobserved grid predictions ({validation_metric}):")
    if not predictions:
        print("  none")
        return

    print(
        f"{'parameters':>14} {'train_tokens':>14} "
        f"{'Skaling':>14} {'Chinchilla':>14}"
    )
    for row in predictions:
        print(
            f"{int(row['parameters']):>14,} "
            f"{int(row['train_tokens']):>14,} "
            f"{float(row['skaling']):>14.8f} "
            f"{float(row['chinchilla']):>14.8f}"
        )


def plot_scaling_curves(
    data: ScalingData,
    fits: list[LawFit],
    optimal_allocations: list[dict[str, object]],
    destination: Path | None,
    extrapolation_factor: float,
    validation_scale: float,
    validation_metric: str,
) -> None:
    surface_parameters = np.geomspace(
        float(np.min(data.parameters)),
        float(np.max(data.parameters)) * extrapolation_factor,
        250,
    )
    surface_tokens = np.geomspace(
        float(np.min(data.train_tokens)),
        float(np.max(data.train_tokens)) * extrapolation_factor,
        250,
    )
    parameter_mesh, token_mesh = np.meshgrid(
        surface_parameters, surface_tokens
    )

    fit_by_name = {fit.name: fit for fit in fits}
    surfaces: dict[str, np.ndarray] = {}
    for law_name in ("Skaling", "Chinchilla"):
        fit = fit_by_name[law_name]
        fixed_k = 1.0 if law_name == "Chinchilla" else None
        surfaces[law_name] = predict(
            np.asarray(fit.result.x),
            parameter_mesh / data.parameter_reference,
            token_mesh / data.token_reference,
            fixed_k,
        )

    unobserved_pairs = unobserved_grid_points(data)

    figure = plt.figure(figsize=(14, 11), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 1.15))
    compute_axes = np.asarray(
        [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])]
    )
    surface_axes = np.asarray(
        [figure.add_subplot(grid[1, 0]), figure.add_subplot(grid[1, 1])]
    )

    compute_budgets = np.asarray(
        [float(row["flops"]) for row in optimal_allocations]
    )
    budget_norm = LogNorm(
        vmin=float(np.min(compute_budgets)),
        vmax=float(np.max(compute_budgets)),
    )
    budget_cmap = plt.get_cmap("plasma")

    optimal_parameters = [
        float(allocation["parameters"])
        for row in optimal_allocations
        for allocation in row["fits"].values()
    ]
    parameter_minimum = min(
        float(np.min(data.parameters)), min(optimal_parameters)
    )
    parameter_maximum = max(
        float(np.max(data.parameters)) * extrapolation_factor,
        max(optimal_parameters),
    )
    iso_parameter_grid = np.geomspace(
        parameter_minimum / 1.25,
        parameter_maximum * 1.25,
        600,
    )

    for compute_axis, fit in zip(compute_axes, fits, strict=True):
        for row in optimal_allocations:
            compute_budget = float(row["flops"])
            color = budget_cmap(budget_norm(compute_budget))
            fixed_k = 1.0 if fit.name == "Chinchilla" else None
            iso_tokens = compute_budget / (6.0 * iso_parameter_grid)
            iso_loss = predict(
                np.asarray(fit.result.x),
                iso_parameter_grid / data.parameter_reference,
                iso_tokens / data.token_reference,
                fixed_k,
            ) * validation_scale
            compute_axis.plot(
                iso_parameter_grid,
                iso_loss,
                color=color,
                linewidth=1.2,
                alpha=0.65,
                zorder=1,
            )

            allocation = row["fits"][fit.name.lower()]
            compute_axis.scatter(
                float(allocation["parameters"]),
                float(allocation["predicted_metric"]),
                color=[color],
                edgecolors="black",
                linewidths=0.45,
                marker="o",
                s=22,
                zorder=3,
            )

    plotted_metrics = [
        *(
            float(allocation["predicted_metric"])
            for row in optimal_allocations
            for allocation in row["fits"].values()
        ),
    ]
    metric_minimum = min(plotted_metrics)
    metric_maximum = max(plotted_metrics)
    metric_padding = max(
        0.05 * metric_maximum,
        0.08 * (metric_maximum - metric_minimum),
    )
    for compute_axis, fit in zip(compute_axes, fits, strict=True):
        compute_axis.set_ylim(
            max(0.0, metric_minimum - metric_padding),
            metric_maximum + metric_padding,
        )
        compute_axis.set_xscale("log")
        compute_axis.xaxis.set_major_formatter(FuncFormatter(human_count))
        compute_axis.set_title(
            f"{fit.name} iso-FLOP curves (MAPE {fit.mape:.2f}%)"
        )
        compute_axis.set_xlabel("Non-embedding parameters N")
        compute_axis.set_ylabel(validation_metric)
        compute_axis.grid(True, which="both", alpha=0.25)
        compute_axis.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color="black",
                    marker="o",
                    linestyle="none",
                    markersize=5,
                    label="Compute optimum",
                )
            ],
            loc="upper right",
        )

    compute_scale = plt.cm.ScalarMappable(norm=budget_norm, cmap=budget_cmap)
    compute_colorbar = figure.colorbar(
        compute_scale,
        ax=list(compute_axes),
        label="Compute budget (FLOPs)",
        pad=0.02,
    )
    compute_colorbar.ax.yaxis.set_major_formatter(FuncFormatter(human_flops))

    surface_minimum = min(
        float(np.min(data.validation_loss)) * validation_scale,
        *(
            float(np.min(surface)) * validation_scale
            for surface in surfaces.values()
        ),
    )
    surface_maximum = max(
        float(np.max(data.validation_loss)) * validation_scale,
        *(
            float(np.max(surface)) * validation_scale
            for surface in surfaces.values()
        ),
    )
    contour_levels = np.linspace(surface_minimum, surface_maximum, 24)
    contour_plot = None
    for axis, law_name in zip(
        surface_axes, ("Skaling", "Chinchilla"), strict=True
    ):
        contour_plot = axis.contourf(
            parameter_mesh,
            token_mesh,
            surfaces[law_name] * validation_scale,
            levels=contour_levels,
            cmap="viridis_r",
            extend="both",
        )
        axis.scatter(
            data.parameters,
            data.train_tokens,
            c=data.validation_loss * validation_scale,
            cmap="viridis_r",
            vmin=surface_minimum,
            vmax=surface_maximum,
            edgecolors="black",
            linewidths=0.8,
            s=48,
            label="Observed runs",
            zorder=3,
            clip_on=False,
        )
        if unobserved_pairs.size:
            axis.scatter(
                unobserved_pairs[:, 0],
                unobserved_pairs[:, 1],
                color="white",
                edgecolors="black",
                linewidths=0.7,
                marker="X",
                s=38,
                label="Unobserved grid points",
                zorder=2,
                clip_on=False,
            )
        if extrapolation_factor > 1.0:
            observed_minimum_parameters = float(np.min(data.parameters))
            observed_maximum_parameters = float(np.max(data.parameters))
            observed_minimum_tokens = float(np.min(data.train_tokens))
            observed_maximum_tokens = float(np.max(data.train_tokens))
            axis.plot(
                [
                    observed_minimum_parameters,
                    observed_maximum_parameters,
                    observed_maximum_parameters,
                    observed_minimum_parameters,
                    observed_minimum_parameters,
                ],
                [
                    observed_minimum_tokens,
                    observed_minimum_tokens,
                    observed_maximum_tokens,
                    observed_maximum_tokens,
                    observed_minimum_tokens,
                ],
                color="black",
                linestyle="--",
                linewidth=1.2,
                label="Observed N-D range",
                zorder=4,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.xaxis.set_major_formatter(FuncFormatter(human_count))
        axis.yaxis.set_major_formatter(FuncFormatter(human_count))
        axis.set_title(f"{law_name} predicted {validation_metric.lower()} surface")
        axis.set_xlabel("Non-embedding parameters N")
        axis.set_ylabel("Training tokens D")
        axis.legend(loc="upper right")

    assert contour_plot is not None
    figure.colorbar(
        contour_plot,
        ax=list(surface_axes),
        label=f"Predicted {validation_metric.lower()}",
        shrink=0.9,
    )

    figure.suptitle(
        f"Scaling-law fits for tokenizer {data.tokenizer} "
        f"({len(data.validation_loss)} observations, {validation_metric})"
    )
    if destination is None:
        plt.show()
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=180)
    plt.close(figure)


def fit_summary(data: ScalingData, fits: list[LawFit]) -> dict[str, object]:
    return {
        "tokenizer": data.tokenizer,
        "observations": len(data.validation_loss),
        "unique_parameters": len(np.unique(data.parameters)),
        "unique_train_tokens": len(np.unique(data.train_tokens)),
        "reference_scales": {
            "parameters": data.parameter_reference,
            "train_tokens": data.token_reference,
        },
        "fits": {
            fit.name.lower(): {
                "objective": float(fit.result.fun),
                "optimizer_success": bool(fit.result.success),
                "optimizer_message": str(fit.result.message),
                "mape_percent": fit.mape,
                "normalized_coefficients": fit.normalized_coefficients,
                "raw_coefficients": fit.raw_coefficients,
            }
            for fit in fits
        },
    }


def _observation_compute_budgets(data: ScalingData) -> np.ndarray:
    if data.flops_per_token is not None:
        return data.flops_per_token * data.train_tokens
    return 6.0 * data.parameters * data.train_tokens


def compute_isoflops_summary(
    data: ScalingData,
    *,
    tolerance: float = 0.12,
    validation_scale: float = 1.0,
) -> list[dict[str, object]]:
    """Group runs into near-constant FLOPs buckets and fit empirical quadratic L(log N) optima."""
    budgets = _observation_compute_budgets(data)
    order = np.argsort(budgets)
    log_c = np.log(budgets[order])
    params_s = data.parameters[order]
    tokens_s = data.train_tokens[order]
    losses_s = data.validation_loss[order] * validation_scale
    budgets_s = budgets[order]

    summaries: list[dict[str, object]] = []
    idx = 0
    n_obs = len(order)
    while idx < n_obs:
        end = idx + 1
        while end < n_obs and (log_c[end] - log_c[idx]) <= 2.0 * tolerance:
            end += 1
        p_b = params_s[idx:end]
        d_b = tokens_s[idx:end]
        l_b = losses_s[idx:end]
        c_b = budgets_s[idx:end]
        if len(np.unique(p_b)) >= 3:
            log_n = np.log(p_b)
            log_d = np.log(d_b)
            quad = np.polyfit(log_n, l_b, 2)
            a, b, c_coef = float(quad[0]), float(quad[1]), float(quad[2])
            c_mean = float(np.exp(np.mean(np.log(c_b))))
            best_obs_idx = int(np.argmin(l_b))
            entry: dict[str, object] = {
                "compute_flops": c_mean,
                "points": int(end - idx),
                "unique_parameters": int(len(np.unique(p_b))),
                "convex": bool(a > 1e-9),
                "observed_best_parameters": float(p_b[best_obs_idx]),
                "observed_best_tokens": float(d_b[best_obs_idx]),
                "observed_best_metric": float(l_b[best_obs_idx]),
            }
            if a > 1e-9:
                log_n_star = -b / (2.0 * a)
                in_range = bool(float(np.min(log_n)) <= log_n_star <= float(np.max(log_n)))
                log_n_clamped = float(np.clip(log_n_star, np.min(log_n), np.max(log_n)))
                lin_d = np.polyfit(log_n, log_d, 1)
                d_star = float(np.exp(lin_d[0] * log_n_clamped + lin_d[1]))
                n_star = float(math.exp(log_n_clamped))
                l_star = float(a * log_n_clamped * log_n_clamped + b * log_n_clamped + c_coef)
                entry.update({
                    "optimal_parameters": n_star,
                    "optimal_tokens": d_star,
                    "optimal_predicted_metric": l_star,
                    "optimum_in_observed_range": in_range,
                })
            summaries.append(entry)
            idx = end
        else:
            idx += 1
    return summaries


def bootstrap_law_fit(
    data: ScalingData,
    *,
    fixed_k: float | None,
    n_bootstrap: int,
    restarts: int,
    seed: int,
    max_floor: float,
) -> dict[str, object]:
    """Estimate percentile confidence intervals via observation bootstrap."""
    rng = np.random.default_rng(seed)
    n_obs = len(data.validation_loss)
    boot_restarts = max(16, min(restarts, 64))
    samples: dict[str, list[float]] = {"alpha": [], "beta": [], "E": []}
    if fixed_k is None:
        samples["k"] = []

    for draw_idx in range(n_bootstrap):
        sub_data: ScalingData | None = None
        for _attempt in range(16):
            idx = rng.integers(0, n_obs, size=n_obs)
            p_sub = data.parameters[idx]
            d_sub = data.train_tokens[idx]
            if (
                len(np.unique(np.column_stack((p_sub, d_sub)), axis=0)) >= 7
                and len(np.unique(p_sub)) >= 2
                and len(np.unique(d_sub)) >= 2
            ):
                sub_data = ScalingData(
                    tokenizer=data.tokenizer,
                    parameters=p_sub,
                    train_tokens=d_sub,
                    validation_loss=data.validation_loss[idx],
                    parameter_reference=geometric_mean(p_sub),
                    token_reference=geometric_mean(d_sub),
                    flops_per_token=(data.flops_per_token[idx] if data.flops_per_token is not None else None),
                )
                break
        if sub_data is None:
            continue
        fit = fit_law(
            sub_data,
            fixed_k=fixed_k,
            restarts=boot_restarts,
            seed=seed + 1000 + draw_idx,
            max_floor=max_floor,
        )
        coeffs = fit.raw_coefficients
        for key in samples:
            samples[key].append(float(coeffs[key]))

    successful = len(samples["alpha"])
    stats: dict[str, object] = {"requested_draws": n_bootstrap, "successful_draws": successful}
    if successful > 0:
        intervals: dict[str, dict[str, float]] = {}
        for key, vals in samples.items():
            arr = np.asarray(vals, dtype=np.float64)
            intervals[key] = {
                "median": float(np.percentile(arr, 50)),
                "p05": float(np.percentile(arr, 5)),
                "p95": float(np.percentile(arr, 95)),
            }
        stats["intervals"] = intervals
    return stats


def leave_largest_compute_out_audit(
    data: ScalingData,
    *,
    fixed_k: float | None,
    restarts: int,
    seed: int,
    max_floor: float,
) -> dict[str, object]:
    """Hold out the highest-compute tier to quantify true out-of-range extrapolation MAPE."""
    budgets = _observation_compute_budgets(data)
    order = np.argsort(budgets)
    n_obs = len(order)
    target_holdout = max(1, int(math.ceil(0.2 * n_obs)))
    chosen_holdout = 0
    for hold in range(target_holdout, 0, -1):
        tr_idx = order[: n_obs - hold]
        p_tr = data.parameters[tr_idx]
        d_tr = data.train_tokens[tr_idx]
        if (
            len(np.unique(np.column_stack((p_tr, d_tr)), axis=0)) >= 7
            and len(np.unique(p_tr)) >= 2
            and len(np.unique(d_tr)) >= 2
        ):
            chosen_holdout = hold
            break
    if chosen_holdout == 0:
        return {
            "skipped": True,
            "reason": "insufficient distinct (N, D) training points after holding out top compute tier",
        }

    tr_idx = order[: n_obs - chosen_holdout]
    te_idx = order[n_obs - chosen_holdout :]
    train_data = ScalingData(
        tokenizer=data.tokenizer,
        parameters=data.parameters[tr_idx],
        train_tokens=data.train_tokens[tr_idx],
        validation_loss=data.validation_loss[tr_idx],
        parameter_reference=geometric_mean(data.parameters[tr_idx]),
        token_reference=geometric_mean(data.train_tokens[tr_idx]),
        flops_per_token=(data.flops_per_token[tr_idx] if data.flops_per_token is not None else None),
    )
    fit = fit_law(
        train_data,
        fixed_k=fixed_k,
        restarts=restarts,
        seed=seed,
        max_floor=max_floor,
    )
    preds = predict(
        np.asarray(fit.result.x),
        data.parameters[te_idx] / train_data.parameter_reference,
        data.train_tokens[te_idx] / train_data.token_reference,
        fixed_k,
    )
    targets = data.validation_loss[te_idx]
    abs_errs = np.abs(preds - targets)
    holdout_mape = 100.0 * float(np.mean(abs_errs / targets))
    return {
        "skipped": False,
        "law": fit.name,
        "train_count": int(len(tr_idx)),
        "holdout_count": int(len(te_idx)),
        "holdout_min_flops": float(np.min(budgets[te_idx])),
        "holdout_max_flops": float(np.max(budgets[te_idx])),
        "train_mape_percent": float(fit.mape),
        "holdout_mape_percent": holdout_mape,
        "holdout_max_abs_err": float(np.max(abs_errs)),
    }


def main() -> None:
    args = parse_args()
    if args.restarts <= 0:
        raise ValueError("--restarts must be greater than zero")
    if args.bootstrap < 0:
        raise ValueError("--bootstrap must be non-negative")
    if not math.isfinite(args.max_floor) or args.max_floor <= 0.0:
        raise ValueError("--max-floor must be finite and greater than zero")
    if (
        not math.isfinite(args.extrapolation_factor)
        or args.extrapolation_factor < 1.0
    ):
        raise ValueError("--extrapolation-factor must be finite and at least 1")
    if any(
        not math.isfinite(budget) or budget <= 0.0
        for budget in args.compute_budgets
    ):
        raise ValueError(
            "--compute-budget values must be finite and greater than zero"
        )

    if args.source_bytes is not None and args.source_bytes <= 0:
        raise ValueError("--source-bytes must be positive")

    data = read_scaling_data(args.csv, args.tokenizer)
    validation_scale = 1.0
    validation_metric = "Validation loss"
    validation_metadata: dict[str, object] | None = None
    if args.plot_bpb:
        validation_scale, validation_tokens, validation_bytes = (
            validation_bpb_scale(
                args.dataset_dir,
                args.tokenizer,
                validation_dir=args.validation_dir,
                source_bytes=args.source_bytes,
            )
        )
        validation_metric = "Validation BPB"
        validation_metadata = {
            "token_count": validation_tokens,
            "source_text_byte_count": validation_bytes,
            "bpb_per_nat_per_token": validation_scale,
        }
    fits = [
        fit_law(
            data,
            fixed_k=None,
            restarts=args.restarts,
            seed=args.seed,
            max_floor=args.max_floor,
        ),
        fit_law(
            data,
            fixed_k=1.0,
            restarts=args.restarts,
            seed=args.seed + 1,
            max_floor=args.max_floor,
        ),
    ]

    summary = fit_summary(data, fits)
    summary["plot"] = {
        "extrapolation_factor": args.extrapolation_factor,
        "metric": "validation_bpb" if args.plot_bpb else "validation_loss",
        "compute_formula": "exact_flops_per_token * D" if data.flops_per_token is not None else "6 * N * D",
    }
    if validation_metadata is not None:
        summary["plot"]["validation_metadata"] = validation_metadata
    if args.isoflops:
        summary["isoflops"] = compute_isoflops_summary(data, validation_scale=validation_scale)
    if args.bootstrap > 0:
        summary["bootstrap"] = {
            "skaling": bootstrap_law_fit(
                data, fixed_k=None, n_bootstrap=args.bootstrap, restarts=args.restarts,
                seed=args.seed, max_floor=args.max_floor,
            ),
            "chinchilla": bootstrap_law_fit(
                data, fixed_k=1.0, n_bootstrap=args.bootstrap, restarts=args.restarts,
                seed=args.seed + 1, max_floor=args.max_floor,
            ),
        }
    if args.leave_largest_out:
        summary["leave_largest_out"] = {
            "skaling": leave_largest_compute_out_audit(
                data, fixed_k=None, restarts=args.restarts, seed=args.seed, max_floor=args.max_floor,
            ),
            "chinchilla": leave_largest_compute_out_audit(
                data, fixed_k=1.0, restarts=args.restarts, seed=args.seed + 1, max_floor=args.max_floor,
            ),
        }
    unobserved_predictions = predict_unobserved_grid(
        data, fits, validation_scale
    )
    summary["unobserved_grid_predictions"] = unobserved_predictions
    automatic_compute_budgets = derive_compute_budgets(
        data, args.extrapolation_factor
    )
    additional_compute_budgets = sorted(set(args.compute_budgets))
    compute_budgets = sorted(
        set(automatic_compute_budgets) | set(additional_compute_budgets)
    )
    optimal_allocations = compute_optimal_allocations(
        data,
        fits,
        compute_budgets,
        validation_scale,
    )
    summary["compute_optimal_allocations"] = {
        "formula": "C = 6ND",
        "automatic_budget_derivation": (
            "Unique 6ND values from the full grid formed from observed N and "
            "D values, plus 6 * (max(N) * extrapolation_factor) * "
            "(max(D) * extrapolation_factor)."
        ),
        "metric": "validation_bpb" if args.plot_bpb else "validation_loss",
        "automatic_budgets": automatic_compute_budgets,
        "additional_budgets": additional_compute_budgets,
        "allocations": optimal_allocations,
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    print_unobserved_grid(unobserved_predictions, validation_metric)
    print_optimal_allocations(optimal_allocations, validation_metric)

    if args.results_json is not None:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote fit results to {args.results_json.resolve()}")

    plot_scaling_curves(
        data,
        fits,
        optimal_allocations,
        args.output,
        args.extrapolation_factor,
        validation_scale,
        validation_metric,
    )
    if args.output is not None:
        print(f"Wrote scaling plot to {args.output.resolve()}")


if __name__ == "__main__":
    main()
