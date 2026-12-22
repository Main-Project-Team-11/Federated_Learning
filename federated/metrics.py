"""
federated/metrics.py
Federated Learning Metrics Computation — Member 3 Deliverable.

Reads federated_training_log.json and weights/comparison_report.json
to compute and print structured evaluation metrics for the simulation run.

Usage:
    python -m federated.metrics
    python -m federated.metrics --log federated_training_log.json
"""
import argparse
import json
import os
import sys


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[Metrics] File not found: {path}", file=sys.stderr)
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_convergence_rate(losses: list[float]) -> float:
    """Average per-round reduction in val loss. Negative = improving."""
    if len(losses) < 2:
        return 0.0
    deltas = [losses[i + 1] - losses[i] for i in range(len(losses) - 1)]
    return round(sum(deltas) / len(deltas), 6)


def compute_client_divergence_trend(weights_dir: str, num_rounds: int) -> list[dict]:
    """
    Read weight_delta.json for each round and extract avg client L2 drift from global.
    """
    trend = []
    for r in range(1, num_rounds + 1):
        delta_path = os.path.join(weights_dir, f"round_{r}", "weight_delta.json")
        if not os.path.exists(delta_path):
            continue
        delta = load_json(delta_path)
        client_deltas = delta.get("client_deltas_from_global", {})
        l2_norms = [v["l2_norm_total"] for v in client_deltas.values()]
        pairwise = delta.get("client_pairwise_divergence", {})
        pairwise_vals = list(pairwise.values())
        trend.append({
            "round": r,
            "avg_client_drift_from_global": round(sum(l2_norms) / len(l2_norms), 4) if l2_norms else 0.0,
            "max_client_drift_from_global": round(max(l2_norms), 4) if l2_norms else 0.0,
            "avg_pairwise_client_divergence": round(sum(pairwise_vals) / len(pairwise_vals), 4) if pairwise_vals else 0.0,
            "client_l2_drifts": {k: round(v["l2_norm_total"], 4) for k, v in client_deltas.items()},
            "client_cosine_similarities": {k: round(v["cosine_similarity_to_global"], 6) for k, v in client_deltas.items()},
        })
    return trend


def compute_metrics(
    log_path: str = "federated_training_log.json",
    weights_dir: str = "weights",
) -> dict:
    """
    Compute full evaluation metrics from simulation artifacts.

    Returns:
        Dict with all computed metrics, suitable for display or downstream use.
    """
    log = load_json(log_path)
    report = load_json(os.path.join(weights_dir, "comparison_report.json"))

    if not log:
        return {}

    rounds          = log.get("rounds", [])
    val_losses      = log.get("global_val_loss", [])
    val_accuracies  = log.get("global_val_accuracy", [])
    client_losses   = log.get("client_train_losses", [])

    num_rounds = len(rounds)

    # --- Global convergence ---
    conv_rate    = compute_convergence_rate(val_losses)
    best_idx     = val_losses.index(min(val_losses)) if val_losses else 0
    best_round   = rounds[best_idx] if rounds else 0
    best_val_loss = round(min(val_losses), 6) if val_losses else None
    best_accuracy = round(val_accuracies[best_idx] * 100, 2) if val_accuracies else None

    # --- Per-round client loss stats ---
    per_round_client_stats = []
    for i, (r, c_losses) in enumerate(zip(rounds, client_losses)):
        per_round_client_stats.append({
            "round":            r,
            "client_losses":    [round(l, 4) for l in c_losses],
            "avg_client_loss":  round(sum(c_losses) / len(c_losses), 4),
            "min_client_loss":  round(min(c_losses), 4),
            "max_client_loss":  round(max(c_losses), 4),
            "client_spread":    round(max(c_losses) - min(c_losses), 4),
            "val_loss":         round(val_losses[i], 4),
            "val_accuracy_pct": round(val_accuracies[i] * 100, 2),
        })

    # --- Weight divergence trend (from weight_delta.json files) ---
    divergence_trend = compute_client_divergence_trend(weights_dir, num_rounds)

    # --- Overall trend label ---
    if num_rounds >= 2:
        delta = val_losses[-1] - val_losses[0]
        if delta < -0.02:
            trend_label = "IMPROVING"
        elif delta > 0.02:
            trend_label = "DIVERGING"
        else:
            trend_label = "FLAT"
    else:
        trend_label = "SINGLE ROUND"

    metrics = {
        "num_rounds":           num_rounds,
        "best_round":           best_round,
        "best_val_loss":        best_val_loss,
        "best_val_accuracy_pct": best_accuracy,
        "convergence_rate_per_round": conv_rate,
        "convergence_trend":    trend_label,
        "val_loss_series":      [round(l, 4) for l in val_losses],
        "val_accuracy_series":  [round(a * 100, 2) for a in val_accuracies],
        "per_round_client_stats": per_round_client_stats,
        "weight_divergence_trend": divergence_trend,
        "config":               report.get("config", {}),
    }

    return metrics


def print_metrics(metrics: dict) -> None:
    """Pretty-print the computed metrics to stdout."""
    if not metrics:
        print("[Metrics] No metrics to display.")
        return

    sep = "=" * 65
    print(f"\n{sep}")
    print("  FEDMED FEDERATED LEARNING - EVALUATION METRICS")
    print(sep)

    cfg = metrics.get("config", {})
    print(f"\n  Config: {cfg.get('rounds')} rounds | {cfg.get('local_epochs')} epoch(s) | "
          f"batch {cfg.get('batch_size')} | max_batches={cfg.get('max_batches')}")

    dash = "-" * 65
    print(f"\n{dash}")
    print("  GLOBAL CONVERGENCE")
    print(dash)
    print(f"  Best Round:          Round {metrics['best_round']}")
    print(f"  Best Val Loss:       {metrics['best_val_loss']}")
    print(f"  Best Val Accuracy:   {metrics['best_val_accuracy_pct']}%")
    print(f"  Avg Loss/Round:      {metrics['convergence_rate_per_round']} "
          f"({'improving' if metrics['convergence_rate_per_round'] < 0 else 'worsening'})")
    print(f"  Trend:               {metrics['convergence_trend']}")

    print(f"\n{dash}")
    print("  PER-ROUND BREAKDOWN")
    print(dash)
    print(f"  {'Round':<8} {'Val Loss':<12} {'Val Acc%':<12} "
          f"{'Avg Client Loss':<18} {'Client Spread'}")
    print(f"  {'-'*7} {'-'*11} {'-'*11} {'-'*17} {'-'*13}")
    for r in metrics["per_round_client_stats"]:
        print(f"  {r['round']:<8} {r['val_loss']:<12} {r['val_accuracy_pct']:<12} "
              f"{r['avg_client_loss']:<18} {r['client_spread']}")

    if metrics["weight_divergence_trend"]:
        print(f"\n{dash}")
        print("  CLIENT WEIGHT DIVERGENCE FROM GLOBAL (L2 norm)")
        print(dash)
        print(f"  {'Round':<8} {'Avg Drift':<14} {'Max Drift':<14} {'Avg Pairwise'}")
        print(f"  {'-'*7} {'-'*13} {'-'*13} {'-'*12}")
        for d in metrics["weight_divergence_trend"]:
            print(f"  {d['round']:<8} {d['avg_client_drift_from_global']:<14} "
                  f"{d['max_client_drift_from_global']:<14} "
                  f"{d['avg_pairwise_client_divergence']}")

    print(f"\n{sep}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedMed FL Metrics")
    parser.add_argument("--log",     default="federated_training_log.json")
    parser.add_argument("--weights", default="weights")
    args = parser.parse_args()

    m = compute_metrics(log_path=args.log, weights_dir=args.weights)
    print_metrics(m)
