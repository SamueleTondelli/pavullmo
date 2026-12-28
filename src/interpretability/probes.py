"""Model-agnostic PCA, Mass-Mean (MM), and Logistic Regression (LR) probes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
import torch.nn as nn


@runtime_checkable
class LinearProbe(Protocol):
    """Common interface implemented by MMProbe and LRProbe."""

    @property
    def direction(self) -> torch.Tensor: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

    def pred(self, x: torch.Tensor) -> torch.Tensor: ...


def _default_compute_device(fallback: torch.device) -> torch.device:
    if fallback.type == "cuda":
        return fallback
    if torch.cuda.is_available():
        return torch.device("cuda")
    return fallback


def _validate_binary_data(
    acts: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if acts.ndim != 2:
        raise ValueError(f"expected activations with shape [n, d_model], got {tuple(acts.shape)}")
    if labels.ndim != 1 or labels.size(0) != acts.size(0):
        raise ValueError(
            f"expected 1-D labels of length {acts.size(0)}, got {tuple(labels.shape)}"
        )
    if acts.size(0) < 2:
        raise ValueError("need at least 2 samples to fit a probe")
    acts_f = acts.detach().float()
    labels_f = labels.detach().float()
    unique_vals = torch.unique(labels_f).tolist()
    if not all(v in (0.0, 1.0) for v in unique_vals):
        raise ValueError(f"labels must be binary (0 or 1), got values {unique_vals}")
    if (labels_f == 1).sum().item() == 0 or (labels_f == 0).sum().item() == 0:
        raise ValueError("both positive (1) and negative (0) examples are required")
    return acts_f, labels_f


def get_pca_components(
    activations: torch.Tensor,
    k: int = 2,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Compute top-k PCA eigenvectors (as columns) and percent variance explained.

    Returns:
        (components [d_model, k] on activations.device, pct_explained list of length k)
    """
    if activations.ndim != 2:
        raise ValueError(f"expected 2-D activations, got {tuple(activations.shape)}")
    n_samples, d_model = activations.shape
    if n_samples < 2:
        raise ValueError("PCA requires at least 2 samples")
    if k <= 0 or k > d_model:
        raise ValueError(f"k must be in 1..{d_model}, got {k}")

    orig_device = activations.device
    compute_device = (
        _default_compute_device(orig_device) if device is None else torch.device(device)
    )
    centered = (activations.detach().float() - activations.detach().float().mean(dim=0)).to(
        compute_device
    )
    cov = (centered.t() @ centered) / (n_samples - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    order = torch.argsort(eigenvalues, descending=True)
    sorted_evals = eigenvalues[order].clamp(min=0.0)
    total_var = float(sorted_evals.sum().item())
    top_k = eigenvectors[:, order[:k]].to(orig_device)
    if total_var <= 0.0:
        pct_explained = [0.0] * k
    else:
        pct_explained = [float((val / total_var * 100.0).item()) for val in sorted_evals[:k]]
    return top_k, pct_explained


def split_and_center(
    acts: torch.Tensor,
    labels: torch.Tensor,
    *,
    train_frac: float = 0.8,
    seed: int = 42,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically split activations/labels and optionally center on train mean."""
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    n = acts.size(0)
    n_train = int(round(n * train_frac))
    n_train = max(1, min(n - 1, n_train))

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator)
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    train_acts = acts[train_idx].detach().float()
    test_acts = acts[test_idx].detach().float()
    train_labels = labels[train_idx].detach().float()
    test_labels = labels[test_idx].detach().float()

    if center:
        mean = train_acts.mean(dim=0, keepdim=True)
        train_acts = train_acts - mean
        test_acts = test_acts - mean

    return train_acts, test_acts, train_labels, test_labels


class MMProbe(nn.Module):
    """Mass-Mean (difference-of-means) linear probe matching ARENA 1.3.1 / Geometry of Truth."""

    def __init__(
        self,
        direction: torch.Tensor,
        covariance: torch.Tensor | None = None,
        atol: float = 1e-3,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.direction_param = nn.Parameter(direction.detach().float(), requires_grad=False)
        self.bias: nn.Parameter | None = (
            nn.Parameter(bias.detach().float(), requires_grad=False)
            if bias is not None
            else None
        )
        self.covariance: nn.Parameter | None = (
            nn.Parameter(covariance.detach().float(), requires_grad=False)
            if covariance is not None
            else None
        )
        self.atol = atol

    @property
    def direction(self) -> torch.Tensor:
        return self.direction_param

    def forward(
        self,
        x: torch.Tensor,
        *,
        iid: bool = False,
        compute_device: torch.device | str | None = None,
    ) -> torch.Tensor:
        x_f = x.float()
        if self.bias is not None:
            x_f = x_f - self.bias.to(x_f.device)
        direction = self.direction_param.to(x_f.device)
        if iid and self.covariance is not None:
            pinv_device = (
                _default_compute_device(x_f.device)
                if compute_device is None
                else torch.device(compute_device)
            )
            cov = self.covariance.to(pinv_device)
            inv = torch.linalg.pinv(cov, hermitian=True, atol=self.atol).to(x_f.device)
            return torch.sigmoid(x_f @ inv @ direction)
        return torch.sigmoid(x_f @ direction)

    def pred(
        self,
        x: torch.Tensor,
        *,
        iid: bool = False,
        compute_device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return self(x, iid=iid, compute_device=compute_device).round()

    @staticmethod
    def from_data(
        acts: torch.Tensor,
        labels: torch.Tensor,
        *,
        bias: bool = True,
        atol: float = 1e-3,
        compute_device: torch.device | str | None = None,
    ) -> MMProbe:
        acts_f, labels_f = _validate_binary_data(acts, labels)
        orig_device = acts_f.device
        target_device = (
            _default_compute_device(orig_device)
            if compute_device is None
            else torch.device(compute_device)
        )
        acts_d = acts_f.to(target_device)
        labels_d = labels_f.to(target_device)

        pos_acts = acts_d[labels_d == 1]
        neg_acts = acts_d[labels_d == 0]
        pos_mean = pos_acts.mean(dim=0)
        neg_mean = neg_acts.mean(dim=0)
        direction = pos_mean - neg_mean

        centered = torch.cat([pos_acts - pos_mean, neg_acts - neg_mean], dim=0)
        covariance = (centered.t() @ centered) / acts_d.size(0)
        midpoint = 0.5 * (pos_mean + neg_mean) if bias else None

        return MMProbe(
            direction,
            covariance=covariance,
            atol=atol,
            bias=midpoint,
        ).to(orig_device)


def _fit_logistic_regression_scipy(
    x_np: np.ndarray,
    y_np: np.ndarray,
    *,
    C: float,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit StandardScaler + L2 LogisticRegression(fit_intercept=False) via SciPy L-BFGS-B."""
    x64 = x_np.astype(np.float64, copy=False)
    y64 = y_np.astype(np.float64, copy=False)
    mean = x64.mean(axis=0)
    scale = x64.std(axis=0)
    # Match sklearn.preprocessing.StandardScaler: leave constant features unscaled.
    scale = np.where(scale == 0.0, 1.0, scale)
    x_scaled = (x64 - mean) / scale

    y_pm = 2.0 * y64 - 1.0  # {0, 1} -> {-1, +1}
    inv_c = 1.0 / C

    def objective_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        margins = y_pm * (x_scaled @ w)
        data_loss = float(np.logaddexp(0.0, -margins).sum())
        reg_loss = 0.5 * inv_c * float(np.dot(w, w))
        # d/dw sum(log(1 + exp(-y_pm * (X w)))) = -X^T (y_pm * sigmoid(-margins))
        grad = -(x_scaled.T @ (y_pm * expit(-margins))) + inv_c * w
        return data_loss + reg_loss, grad

    w0 = np.zeros(x_scaled.shape[1], dtype=np.float64)
    result = minimize(
        objective_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter},
    )
    return mean, scale, result.x


class LRProbe(nn.Module):
    """Standardized L2 Logistic Regression probe matching ARENA 1.3.1 / deception-detection.

    Uses scikit-learn when installed, and falls back to an exact SciPy L-BFGS-B solver
    so no extra dependencies are required in the base pavullmo environment.
    """

    def __init__(
        self,
        d_in: int,
        scaler_mean: torch.Tensor | None = None,
        scaler_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 1, bias=False), nn.Sigmoid())
        self.register_buffer("scaler_mean", scaler_mean)
        self.register_buffer("scaler_scale", scaler_scale)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.scaler_mean is not None and self.scaler_scale is not None:
            return (x - self.scaler_mean) / self.scaler_scale
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self._normalize(x.float())).squeeze(-1)

    def pred(self, x: torch.Tensor) -> torch.Tensor:
        return self(x).round()

    @property
    def direction(self) -> torch.Tensor:
        return self.net[0].weight.data[0]

    @staticmethod
    def from_data(
        acts: torch.Tensor,
        labels: torch.Tensor,
        *,
        C: float = 0.1,
        max_iter: int = 1000,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> LRProbe:
        if C <= 0.0:
            raise ValueError(f"C must be positive, got {C}")
        acts_f, labels_f = _validate_binary_data(acts, labels)
        x_np = acts_f.cpu().numpy()
        y_np = labels_f.cpu().numpy()

        if importlib.util.find_spec("sklearn") is not None:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x_np)
            lr_model = LogisticRegression(
                C=C,
                random_state=seed,
                fit_intercept=False,
                max_iter=max_iter,
            )
            lr_model.fit(x_scaled, y_np)
            mean_np = scaler.mean_
            scale_np = scaler.scale_
            coef_np = lr_model.coef_[0]
        else:
            mean_np, scale_np, coef_np = _fit_logistic_regression_scipy(
                x_np,
                y_np,
                C=C,
                max_iter=max_iter,
            )

        target_device = torch.device(device)
        scaler_mean = torch.tensor(mean_np, dtype=torch.float32)
        scaler_scale = torch.tensor(scale_np, dtype=torch.float32)
        probe = LRProbe(acts_f.size(-1), scaler_mean=scaler_mean, scaler_scale=scaler_scale).to(
            target_device
        )
        with torch.no_grad():
            probe.net[0].weight[0].copy_(
                torch.tensor(coef_np, dtype=torch.float32, device=target_device)
            )
        return probe


def layer_sweep_accuracy(
    acts_by_layer: Mapping[int, torch.Tensor],
    labels: torch.Tensor,
    *,
    layers: Sequence[int] | None = None,
    train_frac: float = 0.8,
    seed: int = 42,
    probe_kind: Literal["mm", "lr"] = "mm",
    lr_c: float = 0.1,
    center: bool = True,
) -> dict[str, list[Any]]:
    """Train and evaluate a probe on every layer using one shared deterministic split."""
    if probe_kind not in {"mm", "lr"}:
        raise ValueError(f"unsupported probe_kind {probe_kind!r}; expected 'mm' or 'lr'")
    layer_list = sorted(acts_by_layer.keys()) if layers is None else list(layers)
    if not layer_list:
        raise ValueError("no layers provided for layer sweep")

    train_accs: list[float] = []
    test_accs: list[float] = []
    for layer in layer_list:
        tr_acts, te_acts, tr_labels, te_labels = split_and_center(
            acts_by_layer[layer],
            labels,
            train_frac=train_frac,
            seed=seed,
            center=center,
        )
        probe: LinearProbe = (
            MMProbe.from_data(tr_acts, tr_labels)
            if probe_kind == "mm"
            else LRProbe.from_data(tr_acts, tr_labels, C=lr_c, seed=seed)
        )
        train_accs.append(float((probe.pred(tr_acts) == tr_labels).float().mean().item()))
        test_accs.append(float((probe.pred(te_acts) == te_labels).float().mean().item()))

    return {"layers": layer_list, "train_acc": train_accs, "test_acc": test_accs}


def compute_generalization_matrix(
    train_acts: Mapping[str, torch.Tensor],
    train_labels: Mapping[str, torch.Tensor],
    test_acts: Mapping[str, torch.Tensor],
    test_labels: Mapping[str, torch.Tensor],
    dataset_names: Sequence[str],
    probe_factory: Callable[[torch.Tensor, torch.Tensor], LinearProbe],
) -> tuple[torch.Tensor, dict[str, LinearProbe]]:
    """Compute [n_datasets, n_datasets] matrix where entry (i, j) trains on i and tests on j."""
    names = list(dataset_names)
    if not names:
        raise ValueError("dataset_names must be non-empty")
    n = len(names)
    matrix = torch.zeros((n, n), dtype=torch.float32)
    probes: dict[str, LinearProbe] = {}

    for i, train_name in enumerate(names):
        probe = probe_factory(train_acts[train_name], train_labels[train_name])
        probes[train_name] = probe
        for j, test_name in enumerate(names):
            preds = probe.pred(test_acts[test_name])
            acc = (preds == test_labels[test_name]).float().mean().item()
            matrix[i, j] = float(acc)
    return matrix, probes


def compute_direction_cosine_matrix(
    probes: Mapping[str, LinearProbe],
    dataset_names: Sequence[str],
) -> torch.Tensor:
    """Compute pairwise cosine similarities between unit-normalized probe directions."""
    names = list(dataset_names)
    if not names:
        raise ValueError("dataset_names must be non-empty")
    unit_dirs: list[torch.Tensor] = []
    for name in names:
        d = probes[name].direction.detach().float().cpu()
        norm = d.norm()
        if norm.item() == 0.0:
            unit_dirs.append(torch.zeros_like(d))
        else:
            unit_dirs.append(d / norm)
    stacked = torch.stack(unit_dirs, dim=0)
    return stacked @ stacked.t()
