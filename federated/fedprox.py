"""
federated/fedprox.py
FedProx Proximal Regularization & Client Scheduling — Member 3 (50% Milestone).

Implements:
  1. snapshot_global_parameters: Captures detached clones of trainable global
     weights w^t at round start without keeping a duplicate full model in memory.
  2. compute_proximal_loss: Computes (mu / 2) * ||w - w^t||_2^2 across trainable
     parameters to counter client drift under Non-IID hospital partitions.
  3. select_participating_clients: Dynamic per-round client scheduling for full
     or partial hospital participation.
"""
import random
from typing import Dict, List, Union

import torch
import torch.nn as nn


def _model_device(model: nn.Module) -> torch.device:
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def snapshot_global_parameters(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Capture detached clones of trainable parameters at the start of a round.

    Excludes non-parameter buffers (such as BatchNorm1d running_mean/var and
    num_batches_tracked) so FedProx proximal regularization only constrains
    learnable weights and biases.
    """
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def compute_proximal_loss(
    current_model: nn.Module,
    global_reference: Union[nn.Module, Dict[str, torch.Tensor]],
    mu: float = 0.01,
) -> torch.Tensor:
    """
    Compute the FedProx proximal regularization term:
        (mu / 2) * sum_i ||w_i - w_i^t||_2^2

    Args:
        current_model:    Local client model currently being optimized.
        global_reference: Frozen global model (nn.Module) or parameter snapshot
                          dict produced by ``snapshot_global_parameters``.
        mu:               Proximal penalty coefficient (default: 0.01).

    Returns:
        Scalar torch.Tensor on ``current_model``'s device.
    """
    if mu < 0.0:
        raise ValueError(f"Proximal coefficient mu must be non-negative, got {mu}.")

    device = _model_device(current_model)
    if mu == 0.0:
        return torch.zeros((), device=device, dtype=torch.float32)

    if isinstance(global_reference, nn.Module):
        ref_params = {
            name: param.detach()
            for name, param in global_reference.named_parameters()
            if param.requires_grad
        }
    elif isinstance(global_reference, dict):
        ref_params = global_reference
    else:
        raise TypeError(
            "global_reference must be an nn.Module or a parameter dict, "
            f"got {type(global_reference).__name__}."
        )

    prox_sum = torch.zeros((), device=device, dtype=torch.float32)
    matched = 0
    for name, w_curr in current_model.named_parameters():
        if not w_curr.requires_grad:
            continue
        if name not in ref_params:
            raise KeyError(
                f"Parameter '{name}' missing from global_reference during FedProx loss."
            )
        w_global = ref_params[name].to(device=w_curr.device, dtype=w_curr.dtype)
        if w_curr.shape != w_global.shape:
            raise ValueError(
                f"Shape mismatch for parameter '{name}': "
                f"local {tuple(w_curr.shape)} vs global {tuple(w_global.shape)}."
            )
        prox_sum = prox_sum + (w_curr - w_global.detach()).pow(2).sum()
        matched += 1

    if matched == 0:
        return torch.zeros((), device=device, dtype=torch.float32)

    return (mu / 2.0) * prox_sum


def select_participating_clients(
    client_ids: List[int],
    fraction: float = 1.0,
    seed: int | None = None,
    round_num: int = 1,
) -> List[int]:
    """
    Select participating hospital clients for a federated round.

    Args:
        client_ids: Ordered list of available client IDs (e.g. [1, 2, 3]).
        fraction:   Fraction of clients to sample in (0.0, 1.0].
        seed:       Optional base random seed for reproducible scheduling.
        round_num:  1-indexed communication round (mixed with seed).

    Returns:
        Sorted list of selected client IDs (at least 1 client).
    """
    if not client_ids:
        raise ValueError("client_ids must be non-empty.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0.0, 1.0], got {fraction}.")

    if fraction >= 1.0:
        return list(client_ids)

    num_selected = max(1, int(round(len(client_ids) * fraction)))
    num_selected = min(num_selected, len(client_ids))
    rng_seed = (seed + round_num) if seed is not None else None
    rng = random.Random(rng_seed)
    return sorted(rng.sample(list(client_ids), k=num_selected))
