"""
federated/compare_algorithms.py
Controlled FedAvg vs FedProx Non-IID Comparison Runner — Member 3 (50% Milestone).

Executes FedAvg and FedProx from the identical initial global checkpoint on
Aron's Stage 8 Non-IID Dirichlet partitions, records per-round validation metrics
and client parameter drift, and exports a comparison JSON and 2x2 plot for
Benito's 50% Streamlit dashboard.

Usage:
    python -m federated.compare_algorithms --rounds 5 --epochs 2
    python -m federated.compare_algorithms --rounds 3 --epochs 1 --max-batches 5 --no-pretrained
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from federated.metrics import compute_metrics
from federated.run_simulation import run_federated_simulation
from federated.visualize import plot_algorithm_comparison


def _summarize_run(name: str, history: dict, metrics: dict) -> dict:
    losses = history.get("global_val_loss", [])
    accs = history.get("global_val_accuracy", [])
    drift_trend = metrics.get("weight_divergence_trend", [])

    avg_drifts = [d["avg_client_drift_from_global"] for d in drift_trend]
    avg_pairwise = [d["avg_pairwise_client_divergence"] for d in drift_trend]
    loss_oscillation = (
        round(sum(abs(losses[i + 1] - losses[i]) for i in range(len(losses) - 1)) / (len(losses) - 1), 6)
        if len(losses) >= 2
        else 0.0
    )

    summary = {
        "algorithm": name,
        "rounds": history.get("rounds", []),
        "final_val_loss": round(losses[-1], 6) if losses else None,
        "best_val_loss": round(min(losses), 6) if losses else None,
        "final_val_accuracy": round(accs[-1], 6) if accs else None,
        "best_val_accuracy": round(max(accs), 6) if accs else None,
        "mean_round_loss_oscillation": loss_oscillation,
        "mean_client_drift_l2": round(sum(avg_drifts) / len(avg_drifts), 4) if avg_drifts else 0.0,
        "final_client_drift_l2": avg_drifts[-1] if avg_drifts else 0.0,
        "mean_pairwise_divergence_l2": round(sum(avg_pairwise) / len(avg_pairwise), 4) if avg_pairwise else 0.0,
        "final_pairwise_divergence_l2": avg_pairwise[-1] if avg_pairwise else 0.0,
        "per_round_drift": drift_trend,
    }
    if "global_val_roc_auc" in history and history["global_val_roc_auc"]:
        aucs = history["global_val_roc_auc"]
        summary["final_val_roc_auc"] = round(aucs[-1], 6)
        summary["best_val_roc_auc"] = round(max(aucs), 6)
    return summary


def run_comparison(
    num_rounds: int = 5,
    local_epochs: int = 2,
    batch_size: int = 32,
    max_batches: int | None = None,
    lr: float = 1e-4,
    mu: float = 0.01,
    fusion_type: str = "transformer",
    vit_variant: str = "vit_b_16",
    pretrained: bool = True,
    client_fraction: float = 1.0,
    seed: int = 42,
    compute_clinical: bool = False,
    output_dir: str = "outputs",
) -> dict:
    """Run controlled FedAvg vs FedProx comparison on Non-IID partitions."""
    os.makedirs(output_dir, exist_ok=True)
    shared_init = os.path.join(output_dir, "shared_init_model.pt")
    if os.path.exists(shared_init):
        os.remove(shared_init)

    fedavg_dir = os.path.join(output_dir, "fedavg_non_iid")
    fedprox_dir = os.path.join(output_dir, "fedprox_non_iid")

    fedavg_log_path = os.path.join(fedavg_dir, "federated_training_log.json")
    fedavg_model_path = os.path.join(fedavg_dir, "best_global_model.pt")
    fedavg_weights_dir = os.path.join(fedavg_dir, "weights")

    fedprox_log_path = os.path.join(fedprox_dir, "federated_training_log.json")
    fedprox_model_path = os.path.join(fedprox_dir, "best_global_model.pt")
    fedprox_weights_dir = os.path.join(fedprox_dir, "weights")

    print("\n" + "#" * 70)
    print("PHASE A: RUNNING FEDAVG ON NON-IID PARTITIONS")
    print("#" * 70)
    fedavg_history = run_federated_simulation(
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        max_batches=max_batches,
        lr=lr,
        output_log_path=fedavg_log_path,
        output_model_path=fedavg_model_path,
        weights_dir=fedavg_weights_dir,
        algorithm="fedavg",
        mu=0.0,
        non_iid=True,
        fusion_type=fusion_type,
        vit_variant=vit_variant,
        pretrained=pretrained,
        client_fraction=client_fraction,
        seed=seed,
        compute_clinical=compute_clinical,
        init_checkpoint_path=shared_init,
        reuse_init=False,
    )

    print("\n" + "#" * 70)
    print(f"PHASE B: RUNNING FEDPROX (mu={mu}) ON NON-IID PARTITIONS")
    print("#" * 70)
    fedprox_history = run_federated_simulation(
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        max_batches=max_batches,
        lr=lr,
        output_log_path=fedprox_log_path,
        output_model_path=fedprox_model_path,
        weights_dir=fedprox_weights_dir,
        algorithm="fedprox",
        mu=mu,
        non_iid=True,
        fusion_type=fusion_type,
        vit_variant=vit_variant,
        pretrained=pretrained,
        client_fraction=client_fraction,
        seed=seed,
        compute_clinical=compute_clinical,
        init_checkpoint_path=shared_init,
        reuse_init=True,
    )

    fedavg_metrics = compute_metrics(log_path=fedavg_log_path, weights_dir=fedavg_weights_dir)
    fedprox_metrics = compute_metrics(log_path=fedprox_log_path, weights_dir=fedprox_weights_dir)

    fedavg_summary = _summarize_run("FedAvg (Non-IID)", fedavg_history, fedavg_metrics)
    fedprox_summary = _summarize_run(f"FedProx (mu={mu}, Non-IID)", fedprox_history, fedprox_metrics)

    comparison = {
        "experiment": "FedAvg vs FedProx on Non-IID Dirichlet Partitions",
        "config": {
            "rounds": num_rounds,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "max_batches": max_batches,
            "lr": lr,
            "mu": mu,
            "fusion_type": fusion_type,
            "vit_variant": vit_variant,
            "pretrained": pretrained,
            "client_fraction": client_fraction,
            "seed": seed,
        },
        "fedavg": fedavg_summary,
        "fedprox": fedprox_summary,
        "deltas_fedprox_minus_fedavg": {
            "final_val_loss_delta": round(
                fedprox_summary["final_val_loss"] - fedavg_summary["final_val_loss"], 6
            ),
            "mean_client_drift_l2_delta": round(
                fedprox_summary["mean_client_drift_l2"] - fedavg_summary["mean_client_drift_l2"], 4
            ),
            "mean_pairwise_divergence_l2_delta": round(
                fedprox_summary["mean_pairwise_divergence_l2"] - fedavg_summary["mean_pairwise_divergence_l2"], 4
            ),
        },
    }

    comp_json_path = os.path.join(output_dir, "fedavg_vs_fedprox_comparison.json")
    with open(comp_json_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    comp_plot_path = os.path.join(output_dir, "fedavg_vs_fedprox_comparison.png")
    plot_algorithm_comparison(
        fedavg_log_path=fedavg_log_path,
        fedprox_log_path=fedprox_log_path,
        fedavg_weights_dir=fedavg_weights_dir,
        fedprox_weights_dir=fedprox_weights_dir,
        output_path=comp_plot_path,
    )

    print("\n" + "=" * 70)
    print("FEDAVG VS FEDPROX COMPARISON COMPLETE")
    print(f"  FedAvg  -> Final Val Loss: {fedavg_summary['final_val_loss']:.4f} | Mean Client Drift L2: {fedavg_summary['mean_client_drift_l2']:.4f}")
    print(f"  FedProx -> Final Val Loss: {fedprox_summary['final_val_loss']:.4f} | Mean Client Drift L2: {fedprox_summary['mean_client_drift_l2']:.4f}")
    print(f"  Comparison JSON: {os.path.abspath(comp_json_path)}")
    print(f"  Comparison Plot: {os.path.abspath(comp_plot_path)}")
    print("=" * 70)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedMed 50% FedAvg vs FedProx Non-IID Comparison")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--fusion-type", choices=["transformer", "concat"], default="transformer")
    parser.add_argument("--vit-variant", default="vit_b_16")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--client-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clinical-metrics", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    run_comparison(
        num_rounds=args.rounds,
        local_epochs=args.epochs,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        lr=args.lr,
        mu=args.mu,
        fusion_type=args.fusion_type,
        vit_variant=args.vit_variant,
        pretrained=not args.no_pretrained,
        client_fraction=args.client_fraction,
        seed=args.seed,
        compute_clinical=args.clinical_metrics,
        output_dir=args.output_dir,
    )
