"""Model parameter counts, training tokens, and FLOP budget accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from config import EvalModelConfig, ModelConfig
from model import DecoderTransformer

from .checkpoints import CheckpointInfo


@dataclass(frozen=True)
class ModelBudget:
    """Training scale and compute budget metadata for one evaluated model/checkpoint."""

    parameters_total: int = 0
    parameters_non_embedding: int = 0
    training_tokens: int = 0
    training_tokens_exact: bool = False
    italian_tokens: int = 0
    compute_flops_non_emb: float = 0.0
    compute_flops_total: float = 0.0
    compute_budget_note: str = ""
    citation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Published parameter counts, pretraining token budgets, and compute citations
# for open-source comparison baselines.
OPEN_MODEL_CATALOG: dict[str, ModelBudget] = {
    "sapienzanlp/minerva-350m-base-v1.0": ModelBudget(
        parameters_total=350_000_000,
        parameters_non_embedding=0,
        training_tokens=70_000_000_000,
        training_tokens_exact=True,
        italian_tokens=35_000_000_000,
        compute_flops_total=6.0 * 350_000_000 * 70_000_000_000,
        compute_budget_note="35B Italian + 35B English tokens (CINECA Leonardo)",
        citation="SapienzaNLP / FAIR / CINECA (Minerva v1.0)",
    ),
    "sapienzanlp/minerva-1b-base-v1.0": ModelBudget(
        parameters_total=1_000_000_000,
        parameters_non_embedding=0,
        training_tokens=200_000_000_000,
        training_tokens_exact=True,
        italian_tokens=100_000_000_000,
        compute_flops_total=6.0 * 1_000_000_000 * 200_000_000_000,
        compute_budget_note="100B Italian + 100B English tokens (CINECA Leonardo)",
        citation="SapienzaNLP / FAIR / CINECA (Minerva v1.0)",
    ),
    "qwen/qwen2.5-0.5b": ModelBudget(
        parameters_total=494_000_000,
        parameters_non_embedding=358_000_000,
        training_tokens=18_000_000_000_000,
        training_tokens_exact=False,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 358_000_000 * 18_000_000_000_000,
        compute_flops_total=6.0 * 494_000_000 * 18_000_000_000_000,
        compute_budget_note="Up to 18T multilingual/code/math tokens (published upper bound)",
        citation="Qwen Team (Qwen2.5 Technical Report, 2024)",
    ),
    "qwen/qwen2.5-1.5b": ModelBudget(
        parameters_total=1_540_000_000,
        parameters_non_embedding=1_310_000_000,
        training_tokens=18_000_000_000_000,
        training_tokens_exact=False,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 1_310_000_000 * 18_000_000_000_000,
        compute_flops_total=6.0 * 1_540_000_000 * 18_000_000_000_000,
        compute_budget_note="Up to 18T multilingual/code/math tokens (published upper bound)",
        citation="Qwen Team (Qwen2.5 Technical Report, 2024)",
    ),
    "huggingfacetb/smollm2-360m": ModelBudget(
        parameters_total=362_000_000,
        parameters_non_embedding=315_000_000,
        training_tokens=4_000_000_000_000,
        training_tokens_exact=True,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 315_000_000 * 4_000_000_000_000,
        compute_flops_total=6.0 * 362_000_000 * 4_000_000_000_000,
        compute_budget_note="4T curated English/code/math tokens",
        citation="Allal et al. (SmolLM2, 2025)",
    ),
    "huggingfacetb/smollm2-1.7b": ModelBudget(
        parameters_total=1_710_000_000,
        parameters_non_embedding=1_610_000_000,
        training_tokens=11_000_000_000_000,
        training_tokens_exact=True,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 1_610_000_000 * 11_000_000_000_000,
        compute_flops_total=6.0 * 1_710_000_000 * 11_000_000_000_000,
        compute_budget_note="11T tokens (~$250k GPU compute / ~1e23 FLOPs)",
        citation="Allal et al. (SmolLM2, 2025)",
    ),
    "qwen/qwen2.5-0.5b-instruct": ModelBudget(
        parameters_total=494_000_000,
        parameters_non_embedding=358_000_000,
        training_tokens=18_000_000_000_000,
        training_tokens_exact=False,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 358_000_000 * 18_000_000_000_000,
        compute_flops_total=6.0 * 494_000_000 * 18_000_000_000_000,
        compute_budget_note="Up to 18T pretrain + post-training (SFT/DPO/GRPO)",
        citation="Qwen Team (Qwen2.5 Technical Report, 2024)",
    ),
    "qwen/qwen2.5-1.5b-instruct": ModelBudget(
        parameters_total=1_540_000_000,
        parameters_non_embedding=1_310_000_000,
        training_tokens=18_000_000_000_000,
        training_tokens_exact=False,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 1_310_000_000 * 18_000_000_000_000,
        compute_flops_total=6.0 * 1_540_000_000 * 18_000_000_000_000,
        compute_budget_note="Up to 18T pretrain + post-training (SFT/DPO/GRPO)",
        citation="Qwen Team (Qwen2.5 Technical Report, 2024)",
    ),
    "huggingfacetb/smollm2-360m-instruct": ModelBudget(
        parameters_total=362_000_000,
        parameters_non_embedding=315_000_000,
        training_tokens=4_000_000_000_000,
        training_tokens_exact=True,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 315_000_000 * 4_000_000_000_000,
        compute_flops_total=6.0 * 362_000_000 * 4_000_000_000_000,
        compute_budget_note="4T pretrain + SmolTalk SFT + DPO",
        citation="Allal et al. (SmolLM2, 2025)",
    ),
    "huggingfacetb/smollm2-1.7b-instruct": ModelBudget(
        parameters_total=1_710_000_000,
        parameters_non_embedding=1_610_000_000,
        training_tokens=11_000_000_000_000,
        training_tokens_exact=True,
        italian_tokens=0,
        compute_flops_non_emb=6.0 * 1_610_000_000 * 11_000_000_000_000,
        compute_flops_total=6.0 * 1_710_000_000 * 11_000_000_000_000,
        compute_budget_note="11T pretrain + SmolTalk SFT + DPO",
        citation="Allal et al. (SmolLM2, 2025)",
    ),
}

_CATALOG_ALIASES: dict[str, str] = {
    "minerva-350m": "sapienzanlp/minerva-350m-base-v1.0",
    "minerva-350m-base": "sapienzanlp/minerva-350m-base-v1.0",
    "minerva-1b": "sapienzanlp/minerva-1b-base-v1.0",
    "minerva-1b-base": "sapienzanlp/minerva-1b-base-v1.0",
    "qwen2.5-0.5b": "qwen/qwen2.5-0.5b",
    "qwen2.5-0.5b-instruct": "qwen/qwen2.5-0.5b-instruct",
    "qwen2.5-1.5b": "qwen/qwen2.5-1.5b",
    "qwen2.5-1.5b-instruct": "qwen/qwen2.5-1.5b-instruct",
    "smollm2-360m": "huggingfacetb/smollm2-360m",
    "smollm2-360m-instruct": "huggingfacetb/smollm2-360m-instruct",
    "smollm2-1.7b": "huggingfacetb/smollm2-1.7b",
    "smollm2-1.7b-instruct": "huggingfacetb/smollm2-1.7b-instruct",
}


def count_pavullmo_parameters(model_config: ModelConfig) -> tuple[int, int]:
    """Return (total_params, non_embedding_params) for a DecoderTransformer config."""
    # Instantiate on meta device when supported so parameter counting allocates zero weights.
    try:
        import torch

        with torch.device("meta"):
            model = DecoderTransformer(model_config)
        total = sum(p.numel() for p in model.parameters())
        emb = model.embeddings.weight.numel()
        return total, total - emb
    except Exception:
        model = DecoderTransformer(model_config)
        total = sum(p.numel() for p in model.parameters())
        emb = model.embeddings.weight.numel()
        return total, total - emb


def _lookup_catalog(key: str) -> ModelBudget | None:
    normalized = key.strip().lower()
    if not normalized:
        return None
    canonical = _CATALOG_ALIASES.get(normalized, normalized)
    return OPEN_MODEL_CATALOG.get(canonical)


def resolve_model_budget(
    model_cfg: EvalModelConfig,
    checkpoint_info: CheckpointInfo | None = None,
) -> ModelBudget:
    """Resolve parameter counts, token budget, and estimated 6ND FLOPs."""
    base = _lookup_catalog(model_cfg.catalog_key) or _lookup_catalog(model_cfg.path)
    params_total = base.parameters_total if base else 0
    params_non_emb = base.parameters_non_embedding if base else 0
    training_tokens = base.training_tokens if base else 0
    training_tokens_exact = base.training_tokens_exact if base else False
    italian_tokens = base.italian_tokens if base else 0
    note = base.compute_budget_note if base else ""
    citation = base.citation if base else ""
    explicit_flops = 0.0

    if model_cfg.backend == "pavullmo" and checkpoint_info is not None:
        params_total, params_non_emb = count_pavullmo_parameters(
            checkpoint_info.model_config
        )
        if checkpoint_info.tokens_seen > 0:
            training_tokens = checkpoint_info.tokens_seen
            training_tokens_exact = checkpoint_info.tokens_seen_exact
            if not note:
                kind = "exact" if training_tokens_exact else "estimated"
                note = f"step {checkpoint_info.step} ({kind} tokens_seen)"
        if not citation:
            citation = f"PavuLLMo ({model_cfg.role})"

    override = model_cfg.metadata
    if override.parameters_total > 0:
        params_total = override.parameters_total
    if override.parameters_non_embedding > 0:
        params_non_emb = override.parameters_non_embedding
    if override.training_tokens > 0:
        training_tokens = override.training_tokens
        training_tokens_exact = True
    if override.italian_tokens > 0:
        italian_tokens = override.italian_tokens
    if override.compute_flops > 0.0:
        explicit_flops = override.compute_flops
    if override.compute_budget_note:
        note = override.compute_budget_note
    if override.citation:
        citation = override.citation

    flops_non_emb = (
        explicit_flops
        if explicit_flops > 0.0
        else (
            6.0 * params_non_emb * training_tokens
            if params_non_emb > 0 and training_tokens > 0
            else (base.compute_flops_non_emb if base else 0.0)
        )
    )
    flops_total = (
        explicit_flops
        if explicit_flops > 0.0
        else (
            6.0 * params_total * training_tokens
            if params_total > 0 and training_tokens > 0
            else (base.compute_flops_total if base else 0.0)
        )
    )

    return ModelBudget(
        parameters_total=params_total,
        parameters_non_embedding=params_non_emb,
        training_tokens=training_tokens,
        training_tokens_exact=training_tokens_exact,
        italian_tokens=italian_tokens,
        compute_flops_non_emb=flops_non_emb,
        compute_flops_total=flops_total,
        compute_budget_note=note,
        citation=citation,
    )


def format_tokens(count: int) -> str:
    """Format a token or parameter count compactly for tables and charts."""
    if count <= 0:
        return "-"
    if count >= 1_000_000_000_000:
        return f"{count / 1_000_000_000_000:.2f}T"
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.2f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def format_flops(flops: float) -> str:
    """Format FLOPs in scientific notation."""
    if flops <= 0.0:
        return "-"
    return f"{flops:.2e}"
