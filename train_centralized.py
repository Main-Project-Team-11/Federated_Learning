"""
train_centralized.py
Centralized Pooled-Data Training Baseline & Benchmark Comparison — Member 4 Deliverable.

Trains the identical MultimodalNet architecture on the pooled data from all 3 clients
(or train partition) using class-balanced BCEWithLogitsLoss (pos_weight = 18.60).
Evaluates each epoch on the holdout validation set, saves the best checkpoint to
'best_centralized_model.pt', logs metrics to 'centralized_training_log.json',
and optionally compares performance directly against the federated 'best_global_model.pt'.
"""
import argparse
import json
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data.multimodal_dataset import get_client_loader, get_val_loader, get_test_loader
from models.multimodal_net import MultimodalNet
from models.clinical_encoder import ClinicalEncoder
from evaluation.metrics import evaluate_clinical_metrics


def train_centralized(
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    pos_weight_val: float = 18.60,
    max_batches: int | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_model_path: str = "best_centralized_model.pt",
    output_log_path: str = "centralized_training_log.json",
    compare_with_global: bool = True,
    global_model_path: str = "best_global_model.pt",
):
    print("=" * 72)
    print("STARTING CENTRALIZED POOLED-DATA BASELINE TRAINING")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | Learning Rate: {lr} | Device: {device}")
    if max_batches is not None:
        print(f"Max Batches per Epoch: {max_batches} (Fast Subsampled Mode)")
    print("=" * 72)

    # 1. Load DataLoaders
    print("\n[Data] Loading client partitions (pooled) & validation DataLoader...")
    train_loaders = [
        get_client_loader(1, batch_size=batch_size, shuffle=True),
        get_client_loader(2, batch_size=batch_size, shuffle=True),
        get_client_loader(3, batch_size=batch_size, shuffle=True),
    ]
    val_loader = get_val_loader(batch_size=batch_size, shuffle=False)
    test_loader = get_test_loader(batch_size=batch_size, shuffle=False)

    total_train_samples = sum(len(l.dataset) for l in train_loaders)
    print(f"  Pooled Client 1 samples: {len(train_loaders[0].dataset):,}")
    print(f"  Pooled Client 2 samples: {len(train_loaders[1].dataset):,}")
    print(f"  Pooled Client 3 samples: {len(train_loaders[2].dataset):,}")
    print(f"  Total Pooled Training samples: {total_train_samples:,}")
    print(f"  Validation samples: {len(val_loader.dataset):,}")
    print(f"  Test samples: {len(test_loader.dataset):,}")

    # 2. Instantiate Model (auto-detect 2 vs 8 clinical features)
    num_clinical_features = int(train_loaders[0].dataset.clinical_features.shape[1])
    print(f"  Clinical feature dim: {num_clinical_features}")
    clinical_enc = ClinicalEncoder(input_dim=num_clinical_features, hidden_dim=32, output_dim=64)
    model = MultimodalNet(
        clinical_encoder_module=clinical_enc,
        num_clinical_features=num_clinical_features,
    ).to(device)

    # 3. Setup Loss and Optimizer
    pos_weight = torch.tensor([pos_weight_val], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_sensitivity": [],
        "val_specificity": [],
        "val_roc_auc": [],
    }

    best_val_loss = float("inf")

    # 4. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        print(f"\n--- Epoch {epoch}/{epochs} (Centralized Training) ---")
        for client_idx, loader in enumerate(train_loaders, start=1):
            total_b = len(loader) if max_batches is None else min(len(loader), max_batches)
            pbar = tqdm(loader, total=total_b, desc=f"  [Partition {client_idx}/3]", leave=False)

            for b_idx, batch in enumerate(pbar):
                if max_batches is not None and b_idx >= max_batches:
                    break

                images = batch["image"].to(device)
                clinical = batch["clinical"].to(device)
                labels = batch["label"].to(device, dtype=torch.float32)

                optimizer.zero_grad(set_to_none=True)
                logits = model(images, clinical).reshape(-1)
                labels = labels.reshape(-1)

                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                batch_size_cur = labels.numel()
                running_loss += loss.item() * batch_size_cur
                total_samples += batch_size_cur

                pbar.set_postfix(loss=f"{running_loss / max(total_samples, 1):.4f}")

        epoch_loss = running_loss / max(total_samples, 1)

        # Validation evaluation
        val_metrics = evaluate_clinical_metrics(
            model, val_loader, device=device, max_batches=max_batches, desc=f"Val Epoch {epoch}"
        )

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} -> "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy'] * 100:.2f}% | "
            f"Val AUC: {val_metrics['roc_auc']:.4f}"
        )

        history["epochs"].append(epoch)
        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_sensitivity"].append(val_metrics["sensitivity"])
        history["val_specificity"].append(val_metrics["specificity"])
        history["val_roc_auc"].append(val_metrics["roc_auc"])

        # Checkpoint if best
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), output_model_path)
            print(f"  [Checkpoint] Saved best centralized model to '{output_model_path}'")

    # 5. Save Training History
    with open(output_log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n[Artifact] Saved training log to: {os.path.abspath(output_log_path)}")

    # 6. Benchmark Comparison against Federated Model
    if compare_with_global and os.path.exists(global_model_path):
        print("\n" + "=" * 72)
        print("RUNNING FINAL BENCHMARK COMPARISON ON HELD-OUT TEST PARTITION")
        print("=" * 72)

        # Load best centralized model
        best_cent = MultimodalNet(
            clinical_encoder_module=ClinicalEncoder(input_dim=num_clinical_features, hidden_dim=32, output_dim=64),
            num_clinical_features=num_clinical_features,
        ).to(device)
        best_cent.load_state_dict(torch.load(output_model_path, map_location=device))

        # Load best global federated model
        best_fed = MultimodalNet(
            clinical_encoder_module=ClinicalEncoder(input_dim=num_clinical_features, hidden_dim=32, output_dim=64),
            num_clinical_features=num_clinical_features,
        ).to(device)
        best_fed.load_state_dict(torch.load(global_model_path, map_location=device))

        print(f"  Evaluating Centralized Baseline on Test Set...")
        cent_test_metrics = evaluate_clinical_metrics(
            best_cent, test_loader, device=device, max_batches=max_batches, desc="Test Centralized"
        )

        print(f"  Evaluating Federated (FedAvg) Model on Test Set...")
        fed_test_metrics = evaluate_clinical_metrics(
            best_fed, test_loader, device=device, max_batches=max_batches, desc="Test Federated"
        )

        # Print comparison table
        print()
        print("=" * 78)
        print(f"{'Clinical Metric':<28} | {'Centralized Baseline':<22} | {'Federated (FedAvg)':<20}")
        print("-" * 78)
        print(f"{'Test Accuracy':<28} | {cent_test_metrics['accuracy']:<22.2%} | {fed_test_metrics['accuracy']:<20.2%}")
        print(f"{'ROC-AUC':<28} | {cent_test_metrics['roc_auc']:<22.4f} | {fed_test_metrics['roc_auc']:<20.4f}")
        print(f"{'Sensitivity (Recall)':<28} | {cent_test_metrics['sensitivity']:<22.2%} | {fed_test_metrics['sensitivity']:<20.2%}")
        print(f"{'Specificity':<28} | {cent_test_metrics['specificity']:<22.2%} | {fed_test_metrics['specificity']:<20.2%}")
        print(f"{'Precision':<28} | {cent_test_metrics['precision']:<22.2%} | {fed_test_metrics['precision']:<20.2%}")
        print(f"{'F1-Score':<28} | {cent_test_metrics['f1']:<22.4f} | {fed_test_metrics['f1']:<20.4f}")
        print(f"{'Test BCE Loss':<28} | {cent_test_metrics['loss']:<22.4f} | {fed_test_metrics['loss']:<20.4f}")
        print("=" * 78)

        # Save comparison JSON
        comp = {
            "centralized": cent_test_metrics,
            "federated": fed_test_metrics,
        }
        with open("benchmark_comparison.json", "w") as f:
            json.dump(comp, f, indent=2)
        print(f"[Artifact] Saved comparison report to: {os.path.abspath('benchmark_comparison.json')}")

    print("\nCentralized baseline training & evaluation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedMed Centralized Baseline Training")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="DataLoader batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--max-batches", type=int, default=None, help="Batch limit per epoch for fast CPU testing")
    parser.add_argument("--no-compare", action="store_true", help="Skip benchmark comparison against global model")
    parser.add_argument("--output-model-path", default="best_centralized_model.pt", help="Path to save best centralized model")
    parser.add_argument("--output-log-path", default="centralized_training_log.json", help="Path to save training log")
    parser.add_argument("--global-model-path", default="best_global_model.pt", help="Path to federated global model for comparison")
    args = parser.parse_args()

    train_centralized(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_batches=args.max_batches,
        output_model_path=args.output_model_path,
        output_log_path=args.output_log_path,
        compare_with_global=not args.no_compare,
        global_model_path=args.global_model_path,
    )