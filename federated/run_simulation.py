"""
federated/run_simulation.py
FedMed Federated Learning Simulation Orchestrator — Member 3 Deliverable.

Simulates 3 hospital clients (C1, C2, C3) training locally on disjoint data partitions,
broadcasting parameters, aggregating local updates via FedAvg, and evaluating
global validation performance across multiple communication rounds.
"""
import argparse
import json
import os
import sys
import torch

# Ensure parent directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.multimodal_dataset import get_client_loader, get_val_loader
from models.multimodal_net import MultimodalNet
from models.clinical_encoder import ClinicalEncoder
from training.client_trainer import train_client_local, evaluate_model
from federated.server import federated_averaging
from federated.weight_inspector import (
    print_client_upload,
    print_server_aggregation,
    print_server_broadcast,
)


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
):
    """
    Executes the multi-round federated simulation loop across 3 hospital clients.
    """
    print("=" * 70)
    print(f"STARTING FEDMED 30% FEDERATED SIMULATION")
    print(f"Clients: 3 | Communication Rounds: {num_rounds} | Local Epochs: {local_epochs} | Device: {device}")
    if max_batches is not None:
        print(f"Max Batches per Epoch: {max_batches} (Fast Subsampled Mode)")
    print("=" * 70)

    # 1. Load DataLoaders
    print("\n[Data] Loading client partitions & global validation DataLoader...")
    client_loaders = [
        get_client_loader(1, batch_size=batch_size, shuffle=True),
        get_client_loader(2, batch_size=batch_size, shuffle=True),
        get_client_loader(3, batch_size=batch_size, shuffle=True),
    ]
    val_loader = get_val_loader(batch_size=batch_size, shuffle=False)
    client_names = [f"Hospital Client {i}" for i in range(1, 4)]
    total_training_samples = sum(len(l.dataset) for l in client_loaders)

    print(f"  Client 1 samples: {len(client_loaders[0].dataset):,}")
    print(f"  Client 2 samples: {len(client_loaders[1].dataset):,}")
    print(f"  Client 3 samples: {len(client_loaders[2].dataset):,}")
    print(f"  Total Pooled Training samples: {total_training_samples:,}")
    print(f"  Validation samples: {len(val_loader.dataset):,}")

    # 2. Instantiate Initial Global Model (auto-detect 2 vs 8 clinical features)
    num_clinical_features = int(client_loaders[0].dataset.clinical_features.shape[1])
    print(f"  Clinical feature dim: {num_clinical_features}")
    clinical_enc = ClinicalEncoder(input_dim=num_clinical_features, hidden_dim=32, output_dim=64)
    global_model = MultimodalNet(
        clinical_encoder_module=clinical_enc,
        num_clinical_features=num_clinical_features,
    ).to(device)

    best_val_loss = float("inf")
    history = {
        "rounds": [],
        "client_train_losses": [],
        "global_val_loss": [],
        "global_val_accuracy": [],
    }

    # 3. Multi-Round Communication Loop
    for r in range(1, num_rounds + 1):
        print(f"\n" + "=" * 70)
        print(f"COMMUNICATION ROUND {r}/{num_rounds}")
        print("=" * 70)

        # Broadcast global model to clients at start of round
        if show_weights:
            print_server_broadcast(r, client_names, global_model.state_dict())

        client_weights = []
        client_sample_counts = []
        round_losses = []

        # Train at each simulated hospital client
        for client_idx, loader in enumerate(client_loaders, start=1):
            client_name = f"Hospital Client {client_idx}"
            # Create local client model initialized with current global weights
            local_clinical_enc = ClinicalEncoder(input_dim=num_clinical_features, hidden_dim=32, output_dim=64)
            local_model = MultimodalNet(
                clinical_encoder_module=local_clinical_enc,
                num_clinical_features=num_clinical_features,
            ).to(device)
            local_model.load_state_dict(global_model.state_dict())

            # Perform local client training for E epochs
            updated_weights, epoch_losses = train_client_local(
                model=local_model,
                dataloader=loader,
                epochs=local_epochs,
                lr=lr,
                device=device,
                client_name=client_name,
                max_batches_per_epoch=max_batches,
            )

            client_weights.append(updated_weights)
            sample_count = len(loader.dataset)
            client_sample_counts.append(sample_count)
            final_local_loss = epoch_losses[-1]
            round_losses.append(final_local_loss)

            # Print transparent weight upload from client to server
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
                    f"  {client_name}: Trained | Final Local Loss: {final_local_loss:.4f}"
                )

        # 4. FedAvg Aggregation on Server
        aggregated_weights = federated_averaging(client_weights, client_sample_counts)
        if show_weights:
            print_server_aggregation(
                client_names=client_names,
                client_sample_counts=client_sample_counts,
                client_weights_list=client_weights,
                aggregated_weights=aggregated_weights,
            )
        else:
            print(f"\n  [Server] Aggregated local client updates via FedAvg.")

        global_model.load_state_dict(aggregated_weights)

        # 5. Evaluate Aggregated Global Model on Holdout Validation Set
        val_metrics = evaluate_model(global_model, val_loader, device=device, desc=f"Val Round {r}", max_batches=max_batches)
        val_loss = val_metrics["val_loss"]
        val_acc = val_metrics["val_accuracy"]

        print(
            f"\n  [Global Validation] Round {r}/{num_rounds} -> "
            f"Loss: {val_loss:.4f} | Accuracy: {val_acc * 100:.2f}%"
        )

        # 6. Record History
        history["rounds"].append(r)
        history["client_train_losses"].append(round_losses)
        history["global_val_loss"].append(val_loss)
        history["global_val_accuracy"].append(val_acc)

        # Save checkpoint if best validation loss achieved
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(global_model.state_dict(), output_model_path)
            print(f"  [Checkpoint] Saved best global model weights to '{output_model_path}'")

    # 7. Save Log History Artifact
    with open(output_log_path, "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 70)
    print(f"FEDERATED SIMULATION COMPLETE")
    print(f"Saved artifacts:")
    print(f"  - Training log: {os.path.abspath(output_log_path)}")
    print(f"  - Best model checkpoint: {os.path.abspath(output_model_path)}")
    print("=" * 70)

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedMed 30% Federated Simulation")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated communication rounds")
    parser.add_argument("--epochs", type=int, default=2, help="Number of local client training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for DataLoaders")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for fast CPU testing")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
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
    )
