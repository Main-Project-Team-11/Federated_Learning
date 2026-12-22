"""
tests/test_federated.py
Member 3 Unit Tests — FedAvg Server Aggregation & Federated Pipeline Verification.

Tests:
  1. Mathematical correctness of weighted FedAvg aggregation.
  2. state_dict layer key compatibility across ViT, Clinical, and Fusion modules.
  3. Local client training loop (train_client_local) return structure and loss tracking.
  4. Global model validation evaluation (evaluate_model) dictionary contract.
"""
import copy
import os
import sys
import unittest
import torch
import torch.nn as nn

# Ensure parent directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from federated.fedprox import (
    compute_proximal_loss,
    select_participating_clients,
    snapshot_global_parameters,
)
from federated.server import aggregate_updates, federated_averaging
from models.multimodal_net import MultimodalNet
from models.clinical_encoder import ClinicalEncoder
from training.client_trainer import train_client_local, evaluate_model


def test_fedavg_mathematical_precision() -> None:
    """Verify FedAvg weighted average math: w_global = sum((n_k/N) * w_k)."""
    # Create simple mock state dicts
    w1 = {"weight": torch.full((2, 2), 1.0), "bias": torch.full((2,), 2.0), "count": torch.tensor(10)}
    w2 = {"weight": torch.full((2, 2), 5.0), "bias": torch.full((2,), 6.0), "count": torch.tensor(20)}

    client_weights = [w1, w2]
    sample_counts = [100, 300]  # Total N = 400. Weight factors: C1 = 0.25, C2 = 0.75

    aggregated = federated_averaging(client_weights, sample_counts)

    # Expected weight: 0.25 * 1.0 + 0.75 * 5.0 = 0.25 + 3.75 = 4.0
    # Expected bias:   0.25 * 2.0 + 0.75 * 6.0 = 0.50 + 4.50 = 5.0
    expected_weight = torch.full((2, 2), 4.0)
    expected_bias = torch.full((2,), 5.0)

    assert torch.allclose(aggregated["weight"], expected_weight), (
        f"FedAvg weight calculation incorrect. Got {aggregated['weight']}, expected {expected_weight}"
    )
    assert torch.allclose(aggregated["bias"], expected_bias), (
        f"FedAvg bias calculation incorrect. Got {aggregated['bias']}, expected {expected_bias}"
    )
    assert aggregated["count"].item() == 10, "Non-floating point buffer corrupted during aggregation"

    print("[PASS] Test 1 — FedAvg mathematical precision verified.")


def test_multimodal_fedavg_round_trip() -> None:
    """Verify FedAvg aggregation across 3 full MultimodalNet state dicts."""
    clin_enc1 = ClinicalEncoder(input_dim=2, hidden_dim=32, output_dim=64)
    model1 = MultimodalNet(clinical_encoder_module=clin_enc1, num_clinical_features=2, pretrained=False)

    clin_enc2 = ClinicalEncoder(input_dim=2, hidden_dim=32, output_dim=64)
    model2 = MultimodalNet(clinical_encoder_module=clin_enc2, num_clinical_features=2, pretrained=False)

    clin_enc3 = ClinicalEncoder(input_dim=2, hidden_dim=32, output_dim=64)
    model3 = MultimodalNet(clinical_encoder_module=clin_enc3, num_clinical_features=2, pretrained=False)

    client_weights = [model1.state_dict(), model2.state_dict(), model3.state_dict()]
    sample_counts = [1000, 1000, 1000]

    aggregated = federated_averaging(client_weights, sample_counts)

    # Create global model and load aggregated state dict
    global_model = MultimodalNet(num_clinical_features=2, pretrained=False)
    load_res = global_model.load_state_dict(aggregated)

    assert len(load_res.missing_keys) == 0, f"Missing keys during FedAvg load: {load_res.missing_keys}"
    assert len(load_res.unexpected_keys) == 0, f"Unexpected keys during FedAvg load: {load_res.unexpected_keys}"

    print("[PASS] Test 2 — MultimodalNet state_dict FedAvg aggregation round-trip verified.")


def test_local_trainer_and_eval() -> None:
    """Verify train_client_local and evaluate_model execution with synthetic batch DataLoader."""
    model = MultimodalNet(num_clinical_features=2, pretrained=False)

    # Create mock dataloader yielding 2 synthetic batches
    mock_batch = {
        "image": torch.randn(4, 3, 224, 224),
        "clinical": torch.randn(4, 2),
        "label": torch.tensor([[1.0], [0.0], [0.0], [1.0]]),
        "patient_id": ["p1", "p2", "p3", "p4"]
    }
    mock_loader = [mock_batch, mock_batch]

    # Test local training
    updated_state, epoch_losses = train_client_local(
        model=model,
        dataloader=mock_loader,
        epochs=2,
        lr=1e-4,
        device="cpu"
    )

    assert isinstance(updated_state, dict), "train_client_local did not return a state_dict"
    assert len(epoch_losses) == 2, f"Expected 2 epoch losses, got {len(epoch_losses)}"
    assert all(loss > 0.0 for loss in epoch_losses), "Loss should be positive"

    # Test evaluation
    eval_metrics = evaluate_model(model, mock_loader, device="cpu")

    assert "val_loss" in eval_metrics and "val_accuracy" in eval_metrics, "Missing evaluation metric keys"
    assert 0.0 <= eval_metrics["val_accuracy"] <= 1.0, f"Invalid accuracy: {eval_metrics['val_accuracy']}"

    print("[PASS] Test 3 — Local client training and evaluation routines verified.")


def test_fedprox_proximal_loss_math() -> None:
    """Verify FedProx proximal penalty: (mu / 2) * ||w - w^t||_2^2."""
    global_model = nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        global_model.weight.fill_(1.0)
        global_model.bias.fill_(0.5)

    local_model = copy.deepcopy(global_model)
    with torch.no_grad():
        local_model.weight.fill_(3.0)  # delta = 2.0 across 2 elements -> sq sum = 8.0
        local_model.bias.fill_(1.5)    # delta = 1.0 across 1 element  -> sq sum = 1.0
    # Total ||w - w^t||_2^2 = 9.0; with mu = 0.2 -> (0.2 / 2) * 9.0 = 0.9

    loss_from_module = compute_proximal_loss(local_model, global_model, mu=0.2)
    snapshot = snapshot_global_parameters(global_model)
    loss_from_snapshot = compute_proximal_loss(local_model, snapshot, mu=0.2)
    loss_zero_mu = compute_proximal_loss(local_model, snapshot, mu=0.0)

    assert torch.isclose(loss_from_module, torch.tensor(0.9)), f"Expected 0.9, got {loss_from_module.item()}"
    assert torch.isclose(loss_from_snapshot, torch.tensor(0.9)), f"Snapshot mismatch: {loss_from_snapshot.item()}"
    assert torch.isclose(loss_zero_mu, torch.tensor(0.0)), f"Zero mu should return 0.0, got {loss_zero_mu.item()}"
    print("[PASS] Test 4 — FedProx proximal loss mathematics verified.")


def test_fedprox_reduces_client_drift() -> None:
    """Verify FedProx constrains local weights closer to w^t than FedAvg."""
    torch.manual_seed(0)
    base_model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    # Wrap to match MultimodalNet(images, clinical) signature
    class _TinyMulti(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
        def forward(self, images, clinical):
            return self.net(clinical)

    w0_model = _TinyMulti(base_model)
    global_snapshot = snapshot_global_parameters(w0_model)

    loader = [
        {
            "image": torch.zeros(4, 3, 4, 4),
            "clinical": torch.randn(4, 4),
            "label": torch.tensor([[1.0], [1.0], [0.0], [1.0]]),
        }
    ]

    m_avg = copy.deepcopy(w0_model)
    sd_avg, _ = train_client_local(m_avg, loader, epochs=3, lr=1e-2, device="cpu", global_params=None, mu=0.0)

    m_prox = copy.deepcopy(w0_model)
    sd_prox, _ = train_client_local(m_prox, loader, epochs=3, lr=1e-2, device="cpu", global_params=global_snapshot, mu=2.0)

    drift_avg = sum((sd_avg[k] - global_snapshot[k]).pow(2).sum().item() for k in global_snapshot) ** 0.5
    drift_prox = sum((sd_prox[k] - global_snapshot[k]).pow(2).sum().item() for k in global_snapshot) ** 0.5

    assert drift_prox < drift_avg, f"Expected FedProx drift ({drift_prox:.4f}) < FedAvg drift ({drift_avg:.4f})"
    print(f"[PASS] Test 5 — FedProx reduced client drift ({drift_avg:.4f} -> {drift_prox:.4f}).")


def test_client_selection_scheduling() -> None:
    """Verify dynamic per-round client scheduling."""
    assert select_participating_clients([1, 2, 3], fraction=1.0, seed=42, round_num=1) == [1, 2, 3]
    sub1 = select_participating_clients([1, 2, 3], fraction=0.67, seed=42, round_num=1)
    sub2 = select_participating_clients([1, 2, 3], fraction=0.67, seed=42, round_num=1)
    assert len(sub1) == 2 and sub1 == sub2
    assert set(sub1).issubset({1, 2, 3})
    print("[PASS] Test 6 — Dynamic client selection scheduling verified.")


def test_multimodal_8dim_fedprox_and_server_dispatch() -> None:
    """Verify 8-feature MIMIC TransformerFusion compatibility with FedProx & aggregate_updates."""
    clin_enc = ClinicalEncoder(input_dim=8, hidden_dim=32, output_dim=64)
    model = MultimodalNet(
        clinical_encoder_module=clin_enc,
        num_clinical_features=8,
        fusion_type="transformer",
        pretrained=False,
    )
    global_snapshot = snapshot_global_parameters(model)
    mock_loader = [
        {
            "image": torch.randn(2, 3, 224, 224),
            "clinical": torch.randn(2, 8),
            "label": torch.tensor([[1.0], [0.0]]),
        }
    ]
    sd1, losses1 = train_client_local(
        copy.deepcopy(model), mock_loader, epochs=1, lr=1e-4, device="cpu", global_params=global_snapshot, mu=0.01
    )
    sd2, _ = train_client_local(
        copy.deepcopy(model), mock_loader, epochs=1, lr=1e-4, device="cpu", global_params=global_snapshot, mu=0.01
    )
    assert len(losses1) == 1 and losses1[0] > 0.0

    agg = aggregate_updates([sd1, sd2], [100, 200], algorithm="fedprox")
    res = model.load_state_dict(agg)
    assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0
    print("[PASS] Test 7 — 8-dim TransformerFusion FedProx & server dispatch verified.")


class TestFederatedPipeline(unittest.TestCase):
    """Unittest discovery wrapper for Member 3 (30% & 50%) tests."""

    def test_fedavg_mathematical_precision(self) -> None:
        test_fedavg_mathematical_precision()

    def test_multimodal_fedavg_round_trip(self) -> None:
        test_multimodal_fedavg_round_trip()

    def test_local_trainer_and_eval(self) -> None:
        test_local_trainer_and_eval()

    def test_fedprox_proximal_loss_math(self) -> None:
        test_fedprox_proximal_loss_math()

    def test_fedprox_reduces_client_drift(self) -> None:
        test_fedprox_reduces_client_drift()

    def test_client_selection_scheduling(self) -> None:
        test_client_selection_scheduling()

    def test_multimodal_8dim_fedprox_and_server_dispatch(self) -> None:
        test_multimodal_8dim_fedprox_and_server_dispatch()


if __name__ == "__main__":
    unittest.main(verbosity=2)
