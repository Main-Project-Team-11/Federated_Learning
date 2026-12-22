"""
federated/run_simulation.py
FedMed Federated Learning Simulation Orchestrator — Member 3 Deliverable (30% & 50%).

Simulates 3 hospital clients (C1, C2, C3) training locally on disjoint IID or
Non-IID Dirichlet data partitions, broadcasting parameters, aggregating local
updates via FedAvg or FedProx, logging layer-wise weight divergence, and
evaluating global validation performance across multiple communication rounds.
"""
import argparse
import copy
import gc
import json
import os
import sys
import torch

# Ensure parent directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.multimodal_dataset import get_client_loader, get_val_loader
from evaluation.metrics import evaluate_clinical_metrics
from models.clinical_encoder import ClinicalEncoder
from models.multimodal_net import MultimodalNet
from training.client_trainer import evaluate_model, train_client_local
from federated.fedprox import select_participating_clients, snapshot_global_parameters
from federated.metrics import compute_metrics, print_metrics
from federated.server import aggregate_updates
from federated.visualize import generate_visualizations
from federated.weight_inspector import (
    print_client_upload,
    print_server_aggregation,
    print_server_broadcast,
)
from federated.weight_logger import (
    save_client_stats,
    save_comparison_report,
    save_server_stats,
    save_weight_delta,
    setup_weights_dir,
)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def run_federated_simulation(
    num_rounds: int = 5,
    local_epochs: int = 2,
    batch_size: int = 32,
    max_batches: int | None = None,
    lr: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_log_path: str = "federated_training_log.json",
    output_model_path: str = "best_global_model.pt",
    show_weights: bool = True,
    weights_dir: str = "weights",
    algorithm: str = "fedavg",
    mu: float = 0.01,
    non_iid: bool = False,
    fusion_type: str = "transformer",
    vit_variant: str = "vit_b_16",
    pretrained: bool = True,
    client_fraction: float = 1.0,
    seed: int = 42,
    pos_weight_val: float = 18.60,
    compute_clinical: bool = False,
    init_checkpoint_path: str = "checkpoints/global_model_init.pt",
    reuse_init: bool = False,
    data_dir: str | None = None,
):
    """
    Executes the multi-round federated simulation loop across 3 hospital clients.
    Supports both FedAvg (30% IID / 50% Non-IID) and FedProx (50% Non-IID).
    """
    algo = algorithm.lower().strip()
    if algo not in {"fedavg", "fedprox"}:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected 'fedavg' or 'fedprox'.")

    effective_mu = float(mu) if algo == "fedprox" else 0.0
    algo_label = f"FedProx (mu={effective_mu})" if algo == "fedprox" else "FedAvg"
    dist_label = "Non-IID" if non_iid else "IID"

    print("=" * 70)
    print(f"STARTING FEDMED FEDERATED SIMULATION ({algo_label} | {dist_label})")
    print(
        f"Clients: 3 (fraction={client_fraction}) | Rounds: {num_rounds} | "
        f"Local Epochs: {local_epochs} | Fusion: {fusion_type} | Device: {device}"
    )
    if max_batches is not None:
        print(f"Max Batches per Epoch: {max_batches} (Fast Subsampled Mode)")
    print("=" * 70)

    # 1. Load DataLoaders
    print(f"\n[Data] Loading {dist_label} client partitions & global validation DataLoader...")
    loader_kwargs = {"batch_size": batch_size, "shuffle": True}
    val_kwargs = {"batch_size": batch_size, "shuffle": False}
    if data_dir is not None:
        loader_kwargs["data_dir"] = data_dir
        val_kwargs["data_dir"] = data_dir

    client_loaders = {
        cid: get_client_loader(cid, non_iid=non_iid, **loader_kwargs)
        for cid in (1, 2, 3)
    }
    val_loader = get_val_loader(**val_kwargs)
    total_training_samples = sum(len(l.dataset) for l in client_loaders.values())

    for cid, loader in client_loaders.items():
        print(f"  Client {cid} ({dist_label}) samples: {len(loader.dataset):,}")
    print(f"  Total Pooled Training samples: {total_training_samples:,}")
    print(f"  Validation samples: {len(val_loader.dataset):,}")

    # 2. Instantiate Initial Global Model (auto-detect 2 vs 8 clinical features)
    num_clinical_features = int(client_loaders[1].dataset.clinical_features.shape[1])
    print(
        f"\n[Model] Initializing MultimodalNet (vit={vit_variant}, pretrained={pretrained}, "
        f"fusion={fusion_type}, clinical_dim={num_clinical_features})..."
    )
    clinical_enc = ClinicalEncoder(input_dim=num_clinical_features, hidden_dim=32, output_dim=64)
    global_model = MultimodalNet(
        clinical_encoder_module=clinical_enc,
        num_clinical_features=num_clinical_features,
        vit_variant=vit_variant,
        pretrained=pretrained,
        fusion_type=fusion_type,
    ).to(device)

    if init_checkpoint_path:
        _ensure_parent_dir(init_checkpoint_path)
        if reuse_init and os.path.exists(init_checkpoint_path):
            state = torch.load(init_checkpoint_path, map_location=device, weights_only=True)
            global_model.load_state_dict(state)
            print(f"  [Checkpoint] Loaded shared init checkpoint -> '{init_checkpoint_path}'")
        elif not os.path.exists(init_checkpoint_path):
            torch.save(global_model.state_dict(), init_checkpoint_path)
            print(f"  [Checkpoint] Saved initial global model -> '{init_checkpoint_path}'")
        else:
            print(f"  [Checkpoint] Reusing existing init checkpoint path: '{init_checkpoint_path}'")

    # 3. Setup weights directory (clears previous run's files in target weights_dir)
    print("\n[Weights] Setting up weights directory...")
    sim_config = {
        "algorithm": algo,
        "mu": effective_mu,
        "distribution": dist_label,
        "non_iid": non_iid,
        "fusion_type": fusion_type,
        "vit_variant": vit_variant,
        "pretrained": pretrained,
        "num_clinical_features": num_clinical_features,
        "rounds": num_rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "max_batches": max_batches,
        "lr": lr,
        "client_fraction": client_fraction,
        "seed": seed,
        "pos_weight": pos_weight_val,
        "device": device,
    }
    resolved_weights_dir = setup_weights_dir(weights_dir, config=sim_config)

    best_val_loss = float("inf")
    history = {
        "config": sim_config,
        "rounds": [],
        "participating_clients": [],
        "client_train_losses": [],
        "global_val_loss": [],
        "global_val_accuracy": [],
    }
    if compute_clinical:
        history["global_val_roc_auc"] = []
        history["global_val_sensitivity"] = []
        history["global_val_specificity"] = []
        history["global_val_f1"] = []

    rounds_data = []

    # 4. Multi-Round Communication Loop
    for r in range(1, num_rounds + 1):
        selected_clients = select_participating_clients(
            list(client_loaders.keys()),
            fraction=client_fraction,
            seed=seed,
            round_num=r,
        )
        active_names = [f"Hospital Client {cid}" for cid in selected_clients]

        print("\n" + "=" * 70)
        print(f"COMMUNICATION ROUND {r}/{num_rounds} | {algo_label} | Clients: {selected_clients}")
        print("=" * 70)

        if show_weights:
            print_server_broadcast(r, active_names, global_model.state_dict())

        client_weights = []
        client_state_dicts = []
        client_sample_counts = []
        round_losses = []

        # Snapshot global weights BEFORE this round (for FedProx & divergence logging)
        pre_round_global_sd = copy.deepcopy(global_model.state_dict())
        global_params_ref = (
            snapshot_global_parameters(global_model)
            if algo == "fedprox" and effective_mu > 0.0
            else None
        )

        # Train at each selected hospital client
        for client_idx in selected_clients:
            loader = client_loaders[client_idx]
            client_name = f"Hospital Client {client_idx}"

            local_model = copy.deepcopy(global_model).to(device)

            updated_weights, epoch_losses = train_client_local(
                model=local_model,
                dataloader=loader,
                epochs=local_epochs,
                lr=lr,
                pos_weight_val=pos_weight_val,
                device=device,
                client_name=client_name,
                max_batches_per_epoch=max_batches,
                global_params=global_params_ref,
                mu=effective_mu,
            )

            client_weights.append(updated_weights)
            client_state_dicts.append(updated_weights)
            sample_count = len(loader.dataset)
            client_sample_counts.append(sample_count)
            final_local_loss = epoch_losses[-1]
            round_losses.append(final_local_loss)

            del local_model
            gc.collect()

            samples_trained = min(
                sample_count,
                (max_batches or len(loader)) * batch_size,
            )
            save_client_stats(
                weights_dir=resolved_weights_dir,
                round_num=r,
                client_idx=client_idx,
                state_dict=updated_weights,
                local_loss=final_local_loss,
                samples_trained=samples_trained,
            )

            if show_weights:
                print_client_upload(
                    client_name=client_name,
                    client_idx=client_idx,
                    sample_count=sample_count,
                    total_samples=total_training_samples,
                    weights=updated_weights,
                )
            else:
                print(
                    f"  {client_name}: Trained {samples_trained:,} samples | "
                    f"Final Local Loss: {final_local_loss:.4f}"
                )

        # 5. Server-Side Aggregation (FedAvg / FedProx)
        aggregated_weights = aggregate_updates(
            client_weights,
            client_sample_counts,
            algorithm=algo,
        )
        if show_weights:
            print_server_aggregation(
                client_names=active_names,
                client_sample_counts=client_sample_counts,
                client_weights_list=client_weights,
                aggregated_weights=aggregated_weights,
                algorithm=algo_label,
            )
        else:
            print(f"\n  [Server] Aggregated {len(selected_clients)} client updates via {algo_label}.")

        global_model.load_state_dict(aggregated_weights)

        # 6. Evaluate Aggregated Global Model on Holdout Validation Set
        if compute_clinical:
            val_metrics = evaluate_clinical_metrics(
                global_model,
                val_loader,
                device=device,
                max_batches=max_batches,
                desc=f"Val Round {r}",
            )
            val_loss = val_metrics["loss"]
            val_acc = val_metrics["accuracy"]
            print(
                f"\n  [Global Validation] Round {r}/{num_rounds} -> "
                f"Loss: {val_loss:.4f} | Acc: {val_acc * 100:.2f}% | "
                f"AUC: {val_metrics['roc_auc']:.4f} | Sens: {val_metrics['sensitivity']:.4f}"
            )
        else:
            val_metrics = evaluate_model(
                global_model,
                val_loader,
                device=device,
                desc=f"Val Round {r}",
                max_batches=max_batches,
            )
            val_loss = val_metrics["val_loss"]
            val_acc = val_metrics["val_accuracy"]
            print(
                f"\n  [Global Validation] Round {r}/{num_rounds} -> "
                f"Loss: {val_loss:.4f} | Accuracy: {val_acc * 100:.2f}%"
            )

        # 7. Log server aggregated stats & weight deltas
        save_server_stats(
            weights_dir=resolved_weights_dir,
            round_num=r,
            state_dict=aggregated_weights,
            val_loss=val_loss,
            val_accuracy=val_acc,
            client_sample_counts=client_sample_counts,
            aggregation=algo_label,
            distribution=dist_label,
        )
        save_weight_delta(
            weights_dir=resolved_weights_dir,
            round_num=r,
            global_state_dict=pre_round_global_sd,
            client_state_dicts=client_state_dicts,
        )
        del pre_round_global_sd, global_params_ref
        gc.collect()

        # 8. Record History
        history["rounds"].append(r)
        history["participating_clients"].append(selected_clients)
        history["client_train_losses"].append(round_losses)
        history["global_val_loss"].append(val_loss)
        history["global_val_accuracy"].append(val_acc)
        if compute_clinical:
            history["global_val_roc_auc"].append(val_metrics["roc_auc"])
            history["global_val_sensitivity"].append(val_metrics["sensitivity"])
            history["global_val_specificity"].append(val_metrics["specificity"])
            history["global_val_f1"].append(val_metrics["f1"])

        round_summary = {
            "round": r,
            "participating_clients": selected_clients,
            "client_losses": round_losses,
            "avg_client_loss": round(sum(round_losses) / len(round_losses), 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "total_samples_trained": sum(
                min(len(client_loaders[cid].dataset), (max_batches or len(client_loaders[cid])) * batch_size)
                for cid in selected_clients
            ),
        }
        if compute_clinical:
            round_summary["val_roc_auc"] = round(val_metrics["roc_auc"], 6)
            round_summary["val_sensitivity"] = round(val_metrics["sensitivity"], 6)
            round_summary["val_specificity"] = round(val_metrics["specificity"], 6)
            round_summary["val_f1"] = round(val_metrics["f1"], 6)
        rounds_data.append(round_summary)

        # Save checkpoint if best validation loss achieved
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _ensure_parent_dir(output_model_path)
            torch.save(global_model.state_dict(), output_model_path)
            print(f"  [Checkpoint] Saved best global model weights to '{output_model_path}'")

    # 9. Save Log History Artifact
    _ensure_parent_dir(output_log_path)
    with open(output_log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # 10. Save cross-round comparison report
    report_path = save_comparison_report(
        weights_dir=resolved_weights_dir,
        config=sim_config,
        rounds_data=rounds_data,
    )

    # 11. Auto-generate metrics report and plots
    print("\n[Metrics] Computing evaluation metrics...")
    metrics = compute_metrics(log_path=output_log_path, weights_dir=resolved_weights_dir)
    print_metrics(metrics)

    print("[Visualize] Generating plots...")
    plots_dir = generate_visualizations(log_path=output_log_path, weights_dir=resolved_weights_dir)

    print("\n" + "=" * 70)
    print("FEDERATED SIMULATION COMPLETE")
    print("Saved artifacts:")
    print(f"  - Training log:       {os.path.abspath(output_log_path)}")
    print(f"  - Best model:         {os.path.abspath(output_model_path)}")
    print(f"  - Weight stats:       {resolved_weights_dir}/")
    print(f"  - Comparison report:  {report_path}")
    print(f"  - Plots:              {plots_dir}/")
    print("=" * 70)

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedMed Federated Simulation (FedAvg & FedProx)")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated communication rounds")
    parser.add_argument("--epochs", type=int, default=2, help="Number of local client training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for DataLoaders")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for fast CPU testing")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--algo", "--algorithm", dest="algorithm",
        choices=["fedavg", "fedprox"], default="fedavg",
        help="Federated optimization algorithm: fedavg or fedprox",
    )
    parser.add_argument("--mu", type=float, default=0.01, help="FedProx proximal penalty coefficient")
    parser.add_argument("--non-iid", action="store_true", help="Use Stage 8 Non-IID Dirichlet client partitions")
    parser.add_argument(
        "--fusion-type", choices=["transformer", "concat"], default="transformer",
        help="Multimodal fusion module (50% transformer vs 30% concat)",
    )
    parser.add_argument("--vit-variant", default="vit_b_16", help="Torchvision ViT backbone variant")
    parser.add_argument("--no-pretrained", action="store_true", help="Initialize ViT without ImageNet weights")
    parser.add_argument("--client-fraction", type=float, default=1.0, help="Fraction of clients sampled per round")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for client scheduling")
    parser.add_argument("--pos-weight", type=float, default=18.60, help="Positive class weight for BCEWithLogitsLoss")
    parser.add_argument("--clinical-metrics", action="store_true", help="Compute AUC/Sensitivity/Specificity/F1 per round")
    parser.add_argument("--weights-dir", default="weights", help="Directory for weight statistics and plots")
    parser.add_argument("--hide-weights", action="store_true", help="Suppress verbose weight transmission output")
    parser.add_argument("--output-model-path", default="best_global_model.pt", help="Path to save best global model")
    parser.add_argument("--output-log-path", default="federated_training_log.json", help="Path to save training log")
    args = parser.parse_args()

    run_federated_simulation(
        num_rounds=args.rounds,
        local_epochs=args.epochs,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        lr=args.lr,
        output_log_path=args.output_log_path,
        output_model_path=args.output_model_path,
        show_weights=not args.hide_weights,
        weights_dir=args.weights_dir,
        algorithm=args.algorithm,
        mu=args.mu,
        non_iid=args.non_iid,
        fusion_type=args.fusion_type,
        vit_variant=args.vit_variant,
        pretrained=not args.no_pretrained,
        client_fraction=args.client_fraction,
        seed=args.seed,
        pos_weight_val=args.pos_weight,
        compute_clinical=args.clinical_metrics,
    )
