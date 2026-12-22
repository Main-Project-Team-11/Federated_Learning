"""
federated/weight_logger.py
Weight Statistics Logger — Member 3 Deliverable.

Generates human-readable JSON files capturing per-layer weight statistics,
client-to-global divergence, pairwise client divergence, and a cross-round
comparison report. No raw tensors are written — only scalar statistics.

Output structure (cleared on every simulation run):
    weights/
    ├── run_metadata.json
    ├── round_1/
    │   ├── client_1_stats.json
    │   ├── client_2_stats.json
    │   ├── client_3_stats.json
    │   ├── server_aggregated_stats.json
    │   └── weight_delta.json
    ├── round_2/
    │   └── ...
    └── comparison_report.json
"""
import json
import os
import shutil
from datetime import datetime

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _tensor_stats(tensor: torch.Tensor) -> dict:
    """Scalar summary statistics for a single parameter tensor."""
    t = tensor.detach().float()
    return {
        "mean":      round(t.mean().item(), 8),
        "std":       round(t.std().item(), 8) if t.numel() > 1 else 0.0,
        "l2_norm":   round(t.norm(2).item(), 6),
        "min":       round(t.min().item(), 8),
        "max":       round(t.max().item(), 8),
        "shape":     list(tensor.shape),
        "num_params": tensor.numel(),
    }


def _flatten_state_dict(state_dict: dict) -> torch.Tensor:
    """Flatten all floating-point tensors in a state dict into one vector."""
    parts = [
        t.detach().float().flatten()
        for t in state_dict.values()
        if t.is_floating_point()
    ]
    return torch.cat(parts) if parts else torch.zeros(1)


def _state_dict_layer_stats(state_dict: dict) -> tuple[dict, int]:
    """Return (per-layer stats dict, total param count) for a state dict."""
    layers = {}
    total = 0
    for key, tensor in state_dict.items():
        if tensor.is_floating_point():
            layers[key] = _tensor_stats(tensor)
            total += tensor.numel()
    return layers, total


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_weights_dir(base_dir: str = "weights", config: dict | None = None) -> str:
    """
    Wipe and recreate the weights directory for a fresh simulation run.
    Writes run_metadata.json immediately.

    Args:
        base_dir: Path to the weights directory (relative to CWD).
        config:   Simulation config dict to embed in run_metadata.json.

    Returns:
        Absolute path to the weights directory.
    """
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
        print(f"  [WeightLog] Cleared previous weights directory: '{base_dir}/'")
    os.makedirs(base_dir)

    metadata = {
        "run_timestamp": datetime.now().isoformat(),
        "config": config or {},
    }
    _write_json(os.path.join(base_dir, "run_metadata.json"), metadata)
    print(f"  [WeightLog] Weights directory initialised: '{os.path.abspath(base_dir)}/'")
    return os.path.abspath(base_dir)


def save_client_stats(
    weights_dir: str,
    round_num: int,
    client_idx: int,
    state_dict: dict,
    local_loss: float,
    samples_trained: int,
) -> str:
    """
    Save per-layer weight statistics for a trained client model.

    Args:
        weights_dir:     Absolute path to the weights root directory.
        round_num:       Current communication round (1-indexed).
        client_idx:      Client index (1-indexed).
        state_dict:      Client model state dict after local training.
        local_loss:      Final local training loss for this client this round.
        samples_trained: Number of samples this client trained on.

    Returns:
        Path to the written JSON file.
    """
    round_dir = _round_dir(weights_dir, round_num)
    layers, total_params = _state_dict_layer_stats(state_dict)

    data = {
        "client_id":       client_idx,
        "round":           round_num,
        "samples_trained": samples_trained,
        "final_local_loss": round(local_loss, 6),
        "total_params":    total_params,
        "layers":          layers,
    }

    path = os.path.join(round_dir, f"client_{client_idx}_stats.json")
    _write_json(path, data)
    return path


def save_server_stats(
    weights_dir: str,
    round_num: int,
    state_dict: dict,
    val_loss: float,
    val_accuracy: float,
    client_sample_counts: list[int],
    aggregation: str = "FedAvg",
    distribution: str = "IID",
) -> str:
    """
    Save per-layer weight statistics for the aggregated global model.

    Returns:
        Path to the written JSON file.
    """
    round_dir = _round_dir(weights_dir, round_num)
    layers, total_params = _state_dict_layer_stats(state_dict)

    data = {
        "round":                round_num,
        "aggregation":          aggregation,
        "distribution":         distribution,
        "client_sample_counts": client_sample_counts,
        "val_loss":             round(val_loss, 6),
        "val_accuracy":         round(val_accuracy, 6),
        "total_params":         total_params,
        "layers":               layers,
    }

    path = os.path.join(round_dir, "server_aggregated_stats.json")
    _write_json(path, data)
    return path


def save_weight_delta(
    weights_dir: str,
    round_num: int,
    global_state_dict: dict,
    client_state_dicts: list[dict],
) -> str:
    """
    Compute and save weight divergence metrics:
      - Each client's L2 drift from the global model (before aggregation).
      - Cosine similarity of each client to the global model.
      - Per-layer drift highlighting the most changed layer.
      - Pairwise L2 distance between every pair of clients.

    Args:
        global_state_dict:   Global model weights BEFORE this round's FedAvg.
        client_state_dicts:  List of client state dicts after local training.

    Returns:
        Path to the written JSON file.
    """
    round_dir = _round_dir(weights_dir, round_num)
    global_vec = _flatten_state_dict(global_state_dict)

    # Per-client divergence from global
    client_deltas = {}
    for i, client_sd in enumerate(client_state_dicts, start=1):
        client_vec = _flatten_state_dict(client_sd)
        delta_vec  = client_vec - global_vec

        # Per-layer drift
        layer_drifts = {}
        for key in global_state_dict:
            if (
                global_state_dict[key].is_floating_point()
                and key in client_sd
            ):
                diff = client_sd[key].detach().float() - global_state_dict[key].detach().float()
                layer_drifts[key] = round(diff.norm(2).item(), 6)

        max_layer = max(layer_drifts, key=layer_drifts.get) if layer_drifts else ""

        cos_sim = F.cosine_similarity(
            client_vec.unsqueeze(0), global_vec.unsqueeze(0)
        ).item()

        client_deltas[f"client_{i}"] = {
            "l2_norm_total":       round(delta_vec.norm(2).item(), 6),
            "cosine_similarity_to_global": round(cos_sim, 6),
            "max_layer_drift":     max_layer,
            "max_layer_drift_l2":  round(layer_drifts.get(max_layer, 0.0), 6),
            "layer_drifts":        layer_drifts,
        }

    # Pairwise client divergence
    pairwise = {}
    n = len(client_state_dicts)
    for i in range(n):
        for j in range(i + 1, n):
            vi = _flatten_state_dict(client_state_dicts[i])
            vj = _flatten_state_dict(client_state_dicts[j])
            pairwise[f"client_{i+1}_vs_client_{j+1}"] = round((vi - vj).norm(2).item(), 6)

    data = {
        "round":                        round_num,
        "client_deltas_from_global":    client_deltas,
        "client_pairwise_divergence":   pairwise,
    }

    path = os.path.join(round_dir, "weight_delta.json")
    _write_json(path, data)
    return path


def save_comparison_report(
    weights_dir: str,
    config: dict,
    rounds_data: list[dict],
) -> str:
    """
    Write a cross-round summary report aggregating key metrics from all rounds.
    This is the primary file for human inspection of training progress.

    Args:
        config:      Simulation config (rounds, epochs, batch_size, etc.).
        rounds_data: List of per-round dicts (built up during simulation).

    Returns:
        Path to the written JSON file.
    """
    if not rounds_data:
        return ""

    # Best round by val loss
    best = min(rounds_data, key=lambda r: r["val_loss"])

    # Convergence trend: compare first vs last round val loss
    losses = [r["val_loss"] for r in rounds_data]
    if len(losses) >= 2:
        delta = losses[-1] - losses[0]
        if delta < -0.02:
            trend = "improving"
        elif delta > 0.02:
            trend = "diverging"
        else:
            trend = "flat"
    else:
        trend = "single_round"

    report = {
        "run_timestamp":      datetime.now().isoformat(),
        "config":             config,
        "rounds_summary":     rounds_data,
        "best_round":         best["round"],
        "best_val_loss":      best["val_loss"],
        "best_val_accuracy":  best["val_accuracy"],
        "convergence_trend":  trend,
        "val_loss_series":    losses,
        "total_samples_trained": sum(r.get("total_samples_trained", 0) for r in rounds_data),
    }

    path = os.path.join(weights_dir, "comparison_report.json")
    _write_json(path, report)
    return path


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _round_dir(weights_dir: str, round_num: int) -> str:
    """Return (and create if needed) the per-round subdirectory."""
    path = os.path.join(weights_dir, f"round_{round_num}")
    os.makedirs(path, exist_ok=True)
    return path


def _write_json(path: str, data: dict) -> None:
    """Serialise data to a pretty-printed JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
