"""
models/model_registry.py
FedMed Automated Model Registry & Checkpoint Rollback Engine (100% Milestone).

Builds on top of `data/database.py` (SQLite `model_registry` table) without
modifying existing database schemas or model architectures:
  - Validates checkpoint file existence and state_dict compatibility
    (missing keys, unexpected keys, and tensor shapes) before mutating weights.
  - Supports both raw `state_dict` `.pt` files and wrapped `{"state_dict": ...}`
    checkpoint dicts.
  - Marks the restored checkpoint as `is_active = 1` only after weights are
    successfully loaded into `target_model`.
  - Works with any `torch.nn.Module` (2-feature or 8-feature ClinicalEncoder,
    Concat FusionClassifier, TransformerFusion, or future ViT variants).
"""
import os
from typing import Any

import torch
import torch.nn as nn

from data.database import (
    DEFAULT_DB_PATH,
    get_active_checkpoint,
    list_checkpoints,
    set_active_checkpoint,
)


SUPPORTED_METRICS = ("test_roc_auc", "test_accuracy", "test_sensitivity", "test_specificity")


def _find_checkpoint_record(version_id: str, db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    for record in list_checkpoints(db_path=db_path):
        if record.get("version_id") == version_id:
            return record
    raise KeyError(f"Checkpoint version_id not found in model_registry: {version_id}")


def extract_state_dict(checkpoint_obj: Any) -> dict[str, torch.Tensor]:
    """Extract a state_dict mapping from a raw or wrapped checkpoint object."""
    if not isinstance(checkpoint_obj, dict):
        raise ValueError(f"Expected checkpoint dict/state_dict, got {type(checkpoint_obj).__name__}.")

    candidate = checkpoint_obj.get("state_dict", checkpoint_obj)
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Checkpoint contains an empty or invalid state_dict.")

    for key, val in candidate.items():
        if not isinstance(key, str) or not isinstance(val, torch.Tensor):
            raise ValueError(f"Invalid state_dict entry for key '{key}': expected Tensor.")

    return candidate


def validate_checkpoint_state_dict(
    state_dict: dict[str, torch.Tensor],
    target_model: nn.Module,
) -> None:
    """
    Validate that `state_dict` matches `target_model`'s architecture and shapes.

    Raises ValueError with exact details on missing keys, unexpected keys, or
    tensor shape mismatches.
    """
    expected = target_model.state_dict()
    expected_keys = set(expected.keys())
    loaded_keys = set(state_dict.keys())

    missing = sorted(expected_keys - loaded_keys)
    unexpected = sorted(loaded_keys - expected_keys)
    shape_mismatches = []

    for key in sorted(expected_keys & loaded_keys):
        if tuple(expected[key].shape) != tuple(state_dict[key].shape):
            shape_mismatches.append(
                f"{key}: expected {tuple(expected[key].shape)}, got {tuple(state_dict[key].shape)}"
            )

    if missing or unexpected or shape_mismatches:
        details = []
        if missing:
            preview = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
            details.append(f"missing keys ({len(missing)}): [{preview}]")
        if unexpected:
            preview = ", ".join(unexpected[:5]) + (" ..." if len(unexpected) > 5 else "")
            details.append(f"unexpected keys ({len(unexpected)}): [{preview}]")
        if shape_mismatches:
            preview = "; ".join(shape_mismatches[:5]) + (" ..." if len(shape_mismatches) > 5 else "")
            details.append(f"shape mismatches ({len(shape_mismatches)}): [{preview}]")
        raise ValueError("Checkpoint state_dict incompatible with target_model: " + " | ".join(details))


def rollback_to_checkpoint(
    version_id: str,
    target_model: nn.Module,
    db_path: str = DEFAULT_DB_PATH,
    map_location: str = "cpu",
) -> nn.Module:
    """
    Restore `target_model` weights to a registered checkpoint version and mark
    that version active in `fedmed_registry.db`.

    Guarantees atomic behavior: if the record is missing, the `.pt` file does
    not exist, or the `state_dict` does not match `target_model`, neither
    `target_model` weights nor the database `is_active` flag are modified.
    """
    record = _find_checkpoint_record(version_id=version_id, db_path=db_path)
    ckpt_path = record.get("checkpoint_path")
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint file for version '{version_id}' does not exist: {ckpt_path}"
        )

    checkpoint_obj = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    state_dict = extract_state_dict(checkpoint_obj)
    validate_checkpoint_state_dict(state_dict, target_model)

    target_model.load_state_dict(state_dict, strict=True)
    set_active_checkpoint(version_id=version_id, db_path=db_path)
    return target_model


def rollback_to_best_checkpoint(
    target_model: nn.Module,
    metric: str = "test_roc_auc",
    aggregation_method: str | None = None,
    distribution_type: str | None = None,
    db_path: str = DEFAULT_DB_PATH,
    map_location: str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Select the highest-scoring registered checkpoint for `metric` (optionally
    filtered by `aggregation_method` and/or `distribution_type`) and roll back
    `target_model` to it.
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Choose from: {SUPPORTED_METRICS}")

    candidates = list_checkpoints(db_path=db_path)
    if aggregation_method is not None:
        candidates = [c for c in candidates if c.get("aggregation_method") == aggregation_method]
    if distribution_type is not None:
        candidates = [c for c in candidates if c.get("distribution_type") == distribution_type]

    scored = [c for c in candidates if c.get(metric) is not None]
    if not scored:
        raise LookupError(
            f"No matching checkpoints with metric '{metric}' found in model_registry."
        )

    best_record = max(scored, key=lambda r: (float(r[metric]), int(r.get("round_number") or 0)))
    rollback_to_checkpoint(
        version_id=best_record["version_id"],
        target_model=target_model,
        db_path=db_path,
        map_location=map_location,
    )
    return target_model, best_record


def list_registered_versions(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all registered model checkpoint records (newest first)."""
    return list_checkpoints(db_path=db_path)


def get_active_version(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Return metadata for the currently active model version, or None."""
    return get_active_checkpoint(db_path=db_path)

