"""Non-invasive linear probing and activation-caching tools for PavuLLMo."""

from .adapter import ActivationCache, BatchTokenizer, ProbingModel, get_act_name
from .probes import (
    LRProbe,
    LinearProbe,
    MMProbe,
    compute_direction_cosine_matrix,
    compute_generalization_matrix,
    get_pca_components,
    layer_sweep_accuracy,
    split_and_center,
)

__all__ = [
    "ActivationCache",
    "BatchTokenizer",
    "LRProbe",
    "LinearProbe",
    "MMProbe",
    "ProbingModel",
    "compute_direction_cosine_matrix",
    "compute_generalization_matrix",
    "get_act_name",
    "get_pca_components",
    "layer_sweep_accuracy",
    "split_and_center",
]
