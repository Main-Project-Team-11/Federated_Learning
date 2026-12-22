"""
federated/weight_inspector.py
Lightweight weight-transmission logging helpers for FedMed federated rounds.
"""
import torch


def _summarize_state_dict(weights: dict) -> tuple[int, float]:
    total_params = 0
    sq_norm = 0.0
    for tensor in weights.values():
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            total_params += tensor.numel()
            sq_norm += float(tensor.detach().float().pow(2).sum().item())
    return total_params, sq_norm ** 0.5


def print_server_broadcast(round_num: int, client_names: list[str], weights: dict) -> None:
    """Log global model broadcast from server to clients."""
    n_params, l2_norm = _summarize_state_dict(weights)
    print(
        f"  [Server -> Clients] Round {round_num}: Broadcasting {n_params:,} params "
        f"(L2={l2_norm:.2f}) to {len(client_names)} clients."
    )


def print_client_upload(
    client_name: str,
    client_idx: int,
    sample_count: int,
    total_samples: int,
    weights: dict,
) -> None:
    """Log local model upload from a hospital client to the server."""
    n_params, l2_norm = _summarize_state_dict(weights)
    weight_share = (sample_count / total_samples * 100.0) if total_samples else 0.0
    print(
        f"  [{client_name} (#{client_idx}) -> Server] Uploaded {n_params:,} params "
        f"(L2={l2_norm:.2f}) | Samples: {sample_count:,} ({weight_share:.1f}%)"
    )


def print_server_aggregation(
    client_names: list[str],
    client_sample_counts: list[int],
    client_weights_list: list[dict],
    aggregated_weights: dict,
    algorithm: str = "FedAvg",
) -> None:
    """Log server aggregation summary."""
    n_params, l2_norm = _summarize_state_dict(aggregated_weights)
    total_samples = sum(client_sample_counts)
    print(
        f"\n  [Server Aggregation] {algorithm} combined {len(client_weights_list)} clients "
        f"({total_samples:,} total samples) -> Global L2={l2_norm:.2f} ({n_params:,} params)."
    )

