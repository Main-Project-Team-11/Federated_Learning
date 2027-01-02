"""
scripts/benchmark_vit_variants.py
Controlled Vision Transformer Benchmarking Suite — Akash's 75% Milestone (Phase 4).

Compares FedMed MultimodalNet across ViT backbones:
  - vit_b_16 (baseline default)
  - vit_b_32
  - vit_s_16 (custom lightweight)
  - vit_t_16 (custom lightweight)

Modes:
  - efficiency : Footprint, latency, peak GPU memory, and theoretical FL comm overhead.
  - pilot      : Controlled subsampled federated run + FULL val/test diagnostic eval.
  - full       : Controlled full-data federated run + FULL val/test diagnostic eval.

Reuses existing FedMed modules:
  - models.MultimodalNet (pretrained=False for fair architecture comparison)
  - federated.run_simulation.run_federated_simulation
  - evaluation.metrics.compute_clinical_metrics (preserves roc_auc=None on single class)
  - data.multimodal_dataset loaders

Never overwrites root checkpoints, training logs, weights/, Phase 3 smoke tests,
or SQLite experiment registry records.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
from datetime import datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import data.multimodal_dataset as mm_data
from evaluation.metrics import compute_clinical_metrics
from federated.run_simulation import run_federated_simulation
from models import LIGHTWEIGHT_VIT_CONFIGS, MultimodalNet


DEFAULT_VARIANTS = ["vit_b_16", "vit_b_32", "vit_s_16", "vit_t_16"]
BYTES_PER_MIB = 1024 * 1024
VITAL_COLS = ["spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"]


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_pos_weight_from_labels(labels: Any) -> tuple[float, int, int]:
    """
    Compute pos_weight = num_negative / num_positive strictly from training labels.

    Returns:
        (pos_weight, num_positive, num_negative)
    """
    arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot compute pos_weight from empty label array.")
    num_pos = int(np.sum(arr == 1.0))
    num_neg = int(np.sum(arr == 0.0))
    if num_pos == 0:
        raise ValueError("Cannot compute pos_weight when positive sample count is zero.")
    return float(num_neg / num_pos), num_pos, num_neg


def bytes_to_mib(num_bytes: int | float) -> float:
    """Convert byte count to binary mebibytes (MiB)."""
    return float(num_bytes) / BYTES_PER_MIB


def pct_reduction(value: float, baseline: float) -> float | None:
    """Return percentage reduction relative to baseline (positive = smaller than baseline)."""
    if baseline <= 0:
        return None
    return float((1.0 - (value / baseline)) * 100.0)


def resolve_mode_output_dir(
    base_output_dir: str,
    mode: str,
    seed: int,
    variant: str | None = None,
) -> str:
    """Return isolated output path separated by mode, seed, and optional variant."""
    if mode not in {"efficiency", "pilot", "full"}:
        raise ValueError(f"Unsupported mode '{mode}'. Expected efficiency, pilot, or full.")
    path = os.path.join(base_output_dir, mode, f"seed_{int(seed)}")
    if variant is not None:
        path = os.path.join(path, variant)
    return path


def measure_model_footprint(model: nn.Module) -> dict[str, Any]:
    """
    Measure parameter counts, raw state_dict payload bytes, and actual serialized
    .pt checkpoint size (in a temporary directory; never touches repo checkpoints).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    state_dict = model.state_dict()
    raw_state_dict_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "model_footprint.pt")
        torch.save(state_dict, ckpt_path)
        serialized_ckpt_bytes = os.path.getsize(ckpt_path)

    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "param_bytes": int(param_bytes),
        "buffer_bytes": int(buffer_bytes),
        "raw_state_dict_bytes": int(raw_state_dict_bytes),
        "raw_state_dict_mib": round(bytes_to_mib(raw_state_dict_bytes), 4),
        "serialized_checkpoint_bytes": int(serialized_ckpt_bytes),
        "serialized_checkpoint_mib": round(bytes_to_mib(serialized_ckpt_bytes), 4),
    }


def estimate_communication_overhead(
    raw_state_dict_bytes: int,
    num_clients: int = 3,
    num_rounds: int = 1,
    baseline_bytes_per_round: int | None = None,
) -> dict[str, Any]:
    """
    Calculate theoretical FL communication payload bytes from raw state_dict size.

    In FedMed's FedAvg/FedProx protocol, each participating client receives the full
    global state_dict (broadcast) and sends back its full local state_dict (upload).
    """
    if raw_state_dict_bytes < 0 or num_clients < 1 or num_rounds < 1:
        raise ValueError("Communication parameters must be positive (bytes >= 0).")

    broadcast_per_round = int(num_clients) * int(raw_state_dict_bytes)
    upload_per_round = int(num_clients) * int(raw_state_dict_bytes)
    combined_per_round = broadcast_per_round + upload_per_round
    total_over_rounds = combined_per_round * int(num_rounds)

    reduction = (
        round(pct_reduction(combined_per_round, baseline_bytes_per_round), 2)
        if baseline_bytes_per_round
        else None
    )

    return {
        "num_clients": int(num_clients),
        "num_rounds_assumed": int(num_rounds),
        "raw_model_payload_bytes": int(raw_state_dict_bytes),
        "broadcast_bytes_per_round": broadcast_per_round,
        "broadcast_mib_per_round": round(bytes_to_mib(broadcast_per_round), 4),
        "upload_bytes_per_round": upload_per_round,
        "upload_mib_per_round": round(bytes_to_mib(upload_per_round), 4),
        "combined_bytes_per_round": combined_per_round,
        "combined_mib_per_round": round(bytes_to_mib(combined_per_round), 4),
        "total_bytes_over_rounds": total_over_rounds,
        "total_mib_over_rounds": round(bytes_to_mib(total_over_rounds), 4),
        "reduction_vs_vit_b_16_pct": reduction,
        "note": (
            "Theoretical raw tensor payload bytes only (parameters + buffers). "
            "Excludes serialization/protocol headers and real network bandwidth/latency; "
            "FedMed simulates FL locally."
        ),
    }


def _summarize_timings_ms(samples_ms: list[float]) -> dict[str, float]:
    """Compute mean, median, std, min, max, and p95 in milliseconds."""
    if not samples_ms:
        raise ValueError("No timing samples collected.")
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "std_ms": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


# ---------------------------------------------------------------------------
# Dataset verification & full split evaluation
# ---------------------------------------------------------------------------

def _configure_image_root(image_root: str | None) -> str:
    """Configure dataset module's image root consistently without editing source."""
    resolved = image_root or ""
    if resolved:
        os.environ["FEDMED_IMAGE_ROOT"] = resolved
        mm_data.FEDMED_IMAGE_ROOT = resolved
    return resolved


def _load_split_df(data_dir: str, stem: str) -> pd.DataFrame:
    pq = os.path.join(data_dir, f"{stem}.parquet")
    cs = os.path.join(data_dir, f"{stem}.csv")
    if os.path.exists(pq):
        return pd.read_parquet(pq)
    if os.path.exists(cs):
        return pd.read_csv(cs)
    raise FileNotFoundError(f"Split '{stem}' not found in {data_dir}.")


def verify_dataset_stats(data_dir: str, image_root: str | None = None) -> dict[str, Any]:
    """Verify split counts, patient isolation, Non-IID partitions, images, and pos_weight."""
    _configure_image_root(image_root)

    train_df = _load_split_df(data_dir, "train")
    val_df = _load_split_df(data_dir, "val")
    test_df = _load_split_df(data_dir, "test")

    c_dfs = [_load_split_df(data_dir, f"client_{cid}_non_iid") for cid in (1, 2, 3)]

    def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
        pos = int((df["binary_label"] == 1).sum())
        neg = int((df["binary_label"] == 0).sum())
        total = int(len(df))
        missing_imgs = sum(
            1 for p in df["image_path"] if not os.path.exists(mm_data._resolve_image_path(p))
        )
        return {
            "num_samples": total,
            "unique_patients": int(df["patient_id"].nunique()),
            "num_positive": pos,
            "num_negative": neg,
            "pneumonia_prevalence_pct": round(100.0 * pos / max(total, 1), 2),
            "majority_class_baseline_acc": round(max(pos, neg) / max(total, 1), 4),
            "missing_images": int(missing_imgs),
        }

    tr_pts, va_pts, te_pts = (set(d["patient_id"]) for d in (train_df, val_df, test_df))
    c_pts = [set(d["patient_id"]) for d in c_dfs]

    pos_weight, tr_pos, tr_neg = compute_pos_weight_from_labels(train_df["binary_label"].values)
    clinical_cols_present = [c for c in ["age", "sex", *VITAL_COLS] if c in train_df.columns]
    num_clinical_features = 8 if all(c in train_df.columns for c in VITAL_COLS) else 2

    stats_path = os.path.join(data_dir, "clinical_stats.json")
    clinical_stats = None
    if os.path.isfile(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            clinical_stats = json.load(f)

    missing_clinical_train = {
        c: int(train_df[c].isna().sum()) for c in clinical_cols_present
    }

    return {
        "data_dir": data_dir,
        "image_root": image_root or "",
        "num_clinical_features": num_clinical_features,
        "clinical_columns": clinical_cols_present,
        "clinical_stats_loaded": clinical_stats is not None,
        "clinical_stats": clinical_stats,
        "missing_clinical_counts_train": missing_clinical_train,
        "missing_value_policy": "z-score then np.nan_to_num(..., nan=0.0) (train-mean imputation)",
        "pos_weight_train_neg_over_pos": round(pos_weight, 6),
        "train_pos": tr_pos,
        "train_neg": tr_neg,
        "splits": {
            "train": _split_summary(train_df),
            "val": _split_summary(val_df),
            "test": _split_summary(test_df),
        },
        "non_iid_clients": {
            f"client_{cid}": _split_summary(cdf) for cid, cdf in enumerate(c_dfs, start=1)
        },
        "patient_overlap": {
            "train_val": len(tr_pts & va_pts),
            "train_test": len(tr_pts & te_pts),
            "val_test": len(va_pts & te_pts),
            "client_1_2": len(c_pts[0] & c_pts[1]),
            "client_1_3": len(c_pts[0] & c_pts[2]),
            "client_2_3": len(c_pts[1] & c_pts[2]),
            "non_iid_sum_matches_train": (sum(len(d) for d in c_dfs) == len(train_df)),
        },
    }


def evaluate_full_split(
    model: nn.Module,
    loader,
    device: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Evaluate model on a full DataLoader using compute_clinical_metrics (preserving
    roc_auc=None when single-class) plus unweighted BCE loss and majority baseline.
    """
    model = model.to(device)
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            clinical = batch["clinical"].to(device)
            labels = batch["label"].to(device, dtype=torch.float32).reshape(-1)
            logits = model(images, clinical).reshape(-1)
            loss = criterion(logits, labels)
            bs = labels.numel()
            total_loss += float(loss.item()) * bs
            total_samples += bs

    metrics, targets, _ = compute_clinical_metrics(
        model, loader, device=device, threshold=threshold
    )
    arr_t = np.asarray(targets, dtype=np.float64)
    n_pos = int(np.sum(arr_t == 1.0))
    n_neg = int(np.sum(arr_t == 0.0))
    total = int(arr_t.size)

    raw_auc = metrics["roc_auc"]
    # sklearn >=1.4 returns NaN (with UndefinedMetricWarning) instead of raising ValueError
    # when only one class is present; normalize undefined/non-finite AUC strictly to None.
    has_both_classes = (n_pos > 0 and n_neg > 0)
    valid_auc = (
        float(raw_auc)
        if has_both_classes and raw_auc is not None and math.isfinite(float(raw_auc))
        else None
    )

    return {
        "loss": round(total_loss / max(total_samples, 1), 6),
        "roc_auc": round(valid_auc, 6) if valid_auc is not None else None,
        "roc_auc_undefined": valid_auc is None,
        "accuracy": round(float(metrics["accuracy"]), 6),
        "sensitivity": round(float(metrics["sensitivity_recall"]), 6),
        "specificity": round(float(metrics["specificity"]), 6),
        "precision": round(float(metrics["precision"]), 6),
        "f1": round(float(metrics["f1_score"]), 6),
        "tp": int(metrics["tp"]),
        "fp": int(metrics["fp"]),
        "tn": int(metrics["tn"]),
        "fn": int(metrics["fn"]),
        "threshold": float(threshold),
        "num_samples": int(metrics["num_samples"]),
        "num_positive": n_pos,
        "num_negative": n_neg,
        "pneumonia_prevalence_pct": round(100.0 * n_pos / max(total, 1), 2),
        "majority_class_baseline_acc": round(max(n_pos, n_neg) / max(total, 1), 6),
    }


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_mem(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mib(device: str) -> float | None:
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(bytes_to_mib(torch.cuda.max_memory_allocated()), 2)
    return None


def get_hardware_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device_requested": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "dtype": "torch.float32",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_total_memory_mib"] = round(bytes_to_mib(props.total_memory), 2)
    return info


# ---------------------------------------------------------------------------
# Phase 4A: Efficiency benchmarking per variant
# ---------------------------------------------------------------------------

def benchmark_variant_efficiency(
    variant: str,
    num_clinical_features: int,
    fusion_type: str,
    batch_size: int,
    device: str,
    pos_weight: float,
    lr: float,
    warmup_iters: int,
    timing_iters: int,
    seed: int,
    num_clients: int,
    num_rounds_for_comm: int,
) -> dict[str, Any]:
    """Measure footprint, latency, throughput, CUDA peak memory, and comm overhead."""
    seed_everything(seed)
    model = None
    result: dict[str, Any] = {
        "variant": variant,
        "status": "ok",
        "error": None,
        "is_lightweight_custom": variant in LIGHTWEIGHT_VIT_CONFIGS,
        "pretrained_requested": False,
        "is_pretrained": False,
    }

    try:
        model = MultimodalNet(
            num_clinical_features=num_clinical_features,
            vit_variant=variant,
            pretrained=False,
            fusion_type=fusion_type,
        ).to(device)
        result["is_pretrained"] = bool(model.image_encoder.is_pretrained)
        result["footprint"] = measure_model_footprint(model)

        # Dummy tensors for pure compute/memory benchmarking (constant shapes, float32)
        images_b = torch.randn(batch_size, 3, 224, 224, device=device, dtype=torch.float32)
        clin_b = torch.randn(batch_size, num_clinical_features, device=device, dtype=torch.float32)
        labels_b = torch.randint(0, 2, (batch_size,), device=device).to(torch.float32)
        images_1 = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float32)
        clin_1 = torch.randn(1, num_clinical_features, device=device, dtype=torch.float32)

        # 1. Batch inference latency & throughput (return_attention=False)
        model.eval()
        _reset_peak_mem(device)
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = model(images_b, clin_b)
            _sync_device(device)
            fwd_samples = []
            for _ in range(timing_iters):
                _sync_device(device)
                t0 = time.perf_counter()
                _ = model(images_b, clin_b)
                _sync_device(device)
                fwd_samples.append((time.perf_counter() - t0) * 1000.0)
        inf_peak_mib = _peak_mem_mib(device)
        fwd_stats = _summarize_timings_ms(fwd_samples)
        throughput = (batch_size / (fwd_stats["median_ms"] / 1000.0)) if fwd_stats["median_ms"] > 0 else None

        # 2. Single-sample inference latency (B=1)
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = model(images_1, clin_1)
            _sync_device(device)
            single_samples = []
            for _ in range(timing_iters):
                _sync_device(device)
                t0 = time.perf_counter()
                _ = model(images_1, clin_1)
                _sync_device(device)
                single_samples.append((time.perf_counter() - t0) * 1000.0)
        single_stats = _summarize_timings_ms(single_samples)

        # 3. Attention-enabled inference latency (B=1, return_attention=True)
        with torch.no_grad():
            for _ in range(warmup_iters):
                _, _ = model(images_1, clin_1, return_attention=True)
            _sync_device(device)
            attn_samples = []
            for _ in range(timing_iters):
                _sync_device(device)
                t0 = time.perf_counter()
                _, _ = model(images_1, clin_1, return_attention=True)
                _sync_device(device)
                attn_samples.append((time.perf_counter() - t0) * 1000.0)
        attn_stats = _summarize_timings_ms(attn_samples)

        # 4. Batch forward + backward + optimizer step latency
        model.train()
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        _reset_peak_mem(device)
        for _ in range(warmup_iters):
            optimizer.zero_grad(set_to_none=True)
            logits = model(images_b, clin_b).reshape(-1)
            loss = criterion(logits, labels_b)
            loss.backward()
            optimizer.step()
        _sync_device(device)
        train_samples = []
        for _ in range(timing_iters):
            _sync_device(device)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(images_b, clin_b).reshape(-1)
            loss = criterion(logits, labels_b)
            loss.backward()
            optimizer.step()
            _sync_device(device)
            train_samples.append((time.perf_counter() - t0) * 1000.0)
        train_peak_mib = _peak_mem_mib(device)
        train_stats = _summarize_timings_ms(train_samples)

        result["efficiency"] = {
            "batch_size": batch_size,
            "warmup_iters": warmup_iters,
            "timing_iters": timing_iters,
            "batch_forward": fwd_stats,
            "batch_inference_throughput_samples_per_sec": round(throughput, 2) if throughput else None,
            "single_sample_inference": single_stats,
            "attention_single_sample_inference": attn_stats,
            "batch_train_step": train_stats,
            "peak_cuda_mem_inference_mib": inf_peak_mib,
            "peak_cuda_mem_training_mib": train_peak_mib,
        }
        result["communication"] = estimate_communication_overhead(
            raw_state_dict_bytes=result["footprint"]["raw_state_dict_bytes"],
            num_clients=num_clients,
            num_rounds=num_rounds_for_comm,
        )

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["error"] = f"CUDA OutOfMemoryError: {exc}"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if model is not None:
            del model
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


# ---------------------------------------------------------------------------
# Phase 4B/C: Controlled federated benchmarking (pilot / full)
# ---------------------------------------------------------------------------

def benchmark_variant_federated(
    variant: str,
    mode: str,
    data_dir: str,
    image_root: str | None,
    base_output_dir: str,
    device: str,
    seed: int,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    eval_batch_size: int,
    max_batches: int | None,
    lr: float,
    mu: float,
    pos_weight: float,
    fusion_type: str,
    threshold: float,
    num_clients: int,
) -> dict[str, Any]:
    """Run controlled FedProx Non-IID training and FULL val/test evaluation."""
    _configure_image_root(image_root)
    variant_dir = resolve_mode_output_dir(base_output_dir, mode, seed, variant)
    os.makedirs(variant_dir, exist_ok=True)

    init_ckpt = os.path.join(variant_dir, "global_model_init.pt")
    best_ckpt = os.path.join(variant_dir, "best_global_model.pt")
    log_path = os.path.join(variant_dir, "federated_training_log.json")
    weights_dir = os.path.join(variant_dir, "weights")

    # Remove stale init checkpoint so seeding is reproducible per run
    if os.path.exists(init_ckpt):
        os.remove(init_ckpt)

    result: dict[str, Any] = {
        "variant": variant,
        "mode": mode,
        "status": "ok",
        "error": None,
        "output_dir": variant_dir,
        "run_config": {
            "data_dir": data_dir,
            "seed": seed,
            "rounds": num_rounds,
            "epochs": local_epochs,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "max_batches": max_batches,
            "lr": lr,
            "mu": mu,
            "pos_weight": round(float(pos_weight), 6),
            "fusion_type": fusion_type,
            "threshold": threshold,
            "num_clients": num_clients,
            "pretrained": False,
        },
        "pretrained_requested": False,
        "is_pretrained": False,
        "checkpoint_selection_criterion": "lowest_val_loss (existing run_federated_simulation behavior)",
        "per_round_validation_truncated": max_batches is not None,
    }

    eval_model = None
    try:
        seed_everything(seed)
        _reset_peak_mem(device)
        t_start = time.perf_counter()

        history = run_federated_simulation(
            num_rounds=num_rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            max_batches=max_batches,
            lr=lr,
            device=device,
            output_log_path=log_path,
            output_model_path=best_ckpt,
            show_weights=False,
            weights_dir=weights_dir,
            algorithm="fedprox",
            mu=mu,
            non_iid=True,
            fusion_type=fusion_type,
            vit_variant=variant,
            pretrained=False,
            client_fraction=1.0,
            seed=seed,
            pos_weight_val=pos_weight,
            compute_clinical=True,
            init_checkpoint_path=init_ckpt,
            reuse_init=False,
            data_dir=data_dir,
        )
        _sync_device(device)
        total_train_sec = time.perf_counter() - t_start
        train_peak_mib = _peak_mem_mib(device)

        val_loader = mm_data.get_val_loader(batch_size=eval_batch_size, shuffle=False, data_dir=data_dir)
        test_loader = mm_data.get_test_loader(batch_size=eval_batch_size, shuffle=False, data_dir=data_dir)
        num_clinical_features = int(val_loader.dataset.clinical_features.shape[1])

        eval_model = MultimodalNet(
            num_clinical_features=num_clinical_features,
            vit_variant=variant,
            pretrained=False,
            fusion_type=fusion_type,
        ).to(device)
        state = torch.load(best_ckpt, map_location=device, weights_only=True)
        eval_model.load_state_dict(state, strict=True)

        result["is_pretrained"] = bool(eval_model.image_encoder.is_pretrained)
        result["footprint"] = measure_model_footprint(eval_model)
        result["communication"] = estimate_communication_overhead(
            raw_state_dict_bytes=result["footprint"]["raw_state_dict_bytes"],
            num_clients=num_clients,
            num_rounds=num_rounds,
        )
        result["training_timing"] = {
            "total_federated_time_sec": round(total_train_sec, 3),
            "avg_round_duration_sec": round(total_train_sec / max(num_rounds, 1), 3),
            "peak_cuda_mem_training_mib": train_peak_mib,
        }
        result["training_history_summary"] = {
            "rounds_completed": len(history.get("rounds", [])),
            "best_round_val_loss_logged": round(min(history["global_val_loss"]), 6) if history.get("global_val_loss") else None,
            "final_val_loss_logged": round(history["global_val_loss"][-1], 6) if history.get("global_val_loss") else None,
            "final_val_roc_auc_logged": round(history["global_val_roc_auc"][-1], 6) if history.get("global_val_roc_auc") else None,
        }

        # FULL validation and test evaluation (never truncated by max_batches)
        result["full_val_metrics"] = evaluate_full_split(eval_model, val_loader, device=device, threshold=threshold)
        result["full_test_metrics"] = evaluate_full_split(eval_model, test_loader, device=device, threshold=threshold)

        with open(os.path.join(variant_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    except torch.cuda.OutOfMemoryError as exc:
        result["status"] = "oom"
        result["error"] = f"CUDA OutOfMemoryError: {exc}"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if eval_model is not None:
            del eval_model
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


# ---------------------------------------------------------------------------
# Baseline relative deltas, reporting, and visualizations
# ---------------------------------------------------------------------------

def attach_relative_reductions(results: list[dict[str, Any]]) -> None:
    """Populate % reductions relative to vit_b_16 when vit_b_16 succeeded."""
    base = next((r for r in results if r.get("variant") == "vit_b_16" and r.get("status") == "ok"), None)
    if base is None or "footprint" not in base:
        return

    b_params = base["footprint"]["total_params"]
    b_ckpt = base["footprint"]["serialized_checkpoint_bytes"]
    b_comm = base.get("communication", {}).get("combined_bytes_per_round")

    for r in results:
        if r.get("status") != "ok" or "footprint" not in r:
            continue
        r["footprint"]["param_reduction_vs_vit_b_16_pct"] = round(
            pct_reduction(r["footprint"]["total_params"], b_params), 2
        )
        r["footprint"]["checkpoint_reduction_vs_vit_b_16_pct"] = round(
            pct_reduction(r["footprint"]["serialized_checkpoint_bytes"], b_ckpt), 2
        )
        if b_comm and "communication" in r:
            r["communication"]["reduction_vs_vit_b_16_pct"] = round(
                pct_reduction(r["communication"]["combined_bytes_per_round"], b_comm), 2
            )


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def write_reports(summary: dict[str, Any], out_dir: str) -> dict[str, str]:
    """Write JSON, CSV, and Markdown benchmark reports into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "benchmark_summary.json")
    csv_path = os.path.join(out_dir, "benchmark_summary.csv")
    md_path = os.path.join(out_dir, "benchmark_summary.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fieldnames = [
        "variant",
        "status",
        "error",
        "total_params",
        "trainable_params",
        "param_reduction_vs_vit_b_16_pct",
        "raw_state_dict_bytes",
        "raw_state_dict_mib",
        "serialized_checkpoint_bytes",
        "serialized_checkpoint_mib",
        "checkpoint_reduction_vs_vit_b_16_pct",
        "batch_forward_median_ms",
        "batch_inference_throughput_samples_per_sec",
        "single_sample_inf_median_ms",
        "attn_single_sample_inf_median_ms",
        "batch_train_step_median_ms",
        "peak_cuda_mem_inference_mib",
        "peak_cuda_mem_training_mib",
        "comm_combined_mib_per_round",
        "comm_total_mib_over_rounds",
        "comm_reduction_vs_vit_b_16_pct",
        "avg_round_duration_sec",
        "total_federated_time_sec",
        "full_val_loss",
        "full_val_roc_auc",
        "full_test_loss",
        "full_test_roc_auc",
        "full_test_accuracy",
        "full_test_sensitivity",
        "full_test_specificity",
        "full_test_precision",
        "full_test_f1",
        "full_test_num_samples",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary.get("variants", []):
            fp = r.get("footprint") or {}
            ef = r.get("efficiency") or {}
            cm = r.get("communication") or {}
            tt = r.get("training_timing") or {}
            vm = r.get("full_val_metrics") or {}
            tm = r.get("full_test_metrics") or {}
            writer.writerow(
                {
                    "variant": r.get("variant"),
                    "status": r.get("status"),
                    "error": r.get("error") or "",
                    "total_params": fp.get("total_params"),
                    "trainable_params": fp.get("trainable_params"),
                    "param_reduction_vs_vit_b_16_pct": fp.get("param_reduction_vs_vit_b_16_pct"),
                    "raw_state_dict_bytes": fp.get("raw_state_dict_bytes"),
                    "raw_state_dict_mib": fp.get("raw_state_dict_mib"),
                    "serialized_checkpoint_bytes": fp.get("serialized_checkpoint_bytes"),
                    "serialized_checkpoint_mib": fp.get("serialized_checkpoint_mib"),
                    "checkpoint_reduction_vs_vit_b_16_pct": fp.get("checkpoint_reduction_vs_vit_b_16_pct"),
                    "batch_forward_median_ms": (ef.get("batch_forward") or {}).get("median_ms"),
                    "batch_inference_throughput_samples_per_sec": ef.get("batch_inference_throughput_samples_per_sec"),
                    "single_sample_inf_median_ms": (ef.get("single_sample_inference") or {}).get("median_ms"),
                    "attn_single_sample_inf_median_ms": (ef.get("attention_single_sample_inference") or {}).get("median_ms"),
                    "batch_train_step_median_ms": (ef.get("batch_train_step") or {}).get("median_ms"),
                    "peak_cuda_mem_inference_mib": ef.get("peak_cuda_mem_inference_mib"),
                    "peak_cuda_mem_training_mib": ef.get("peak_cuda_mem_training_mib") or tt.get("peak_cuda_mem_training_mib"),
                    "comm_combined_mib_per_round": cm.get("combined_mib_per_round"),
                    "comm_total_mib_over_rounds": cm.get("total_mib_over_rounds"),
                    "comm_reduction_vs_vit_b_16_pct": cm.get("reduction_vs_vit_b_16_pct"),
                    "avg_round_duration_sec": tt.get("avg_round_duration_sec"),
                    "total_federated_time_sec": tt.get("total_federated_time_sec"),
                    "full_val_loss": vm.get("loss"),
                    "full_val_roc_auc": vm.get("roc_auc"),
                    "full_test_loss": tm.get("loss"),
                    "full_test_roc_auc": tm.get("roc_auc"),
                    "full_test_accuracy": tm.get("accuracy"),
                    "full_test_sensitivity": tm.get("sensitivity"),
                    "full_test_specificity": tm.get("specificity"),
                    "full_test_precision": tm.get("precision"),
                    "full_test_f1": tm.get("f1"),
                    "full_test_num_samples": tm.get("num_samples"),
                }
            )

    mode = summary.get("mode", "unknown").upper()
    cfg = summary.get("config", {})
    hw = summary.get("hardware", {})
    ds = summary.get("dataset_stats") or {}

    lines = [
        f"# FedMed ViT Benchmark Report — Mode: `{mode}`",
        "",
        f"- **Generated:** `{summary.get('generated_at')}`",
        f"- **Device:** `{hw.get('gpu_name') or hw.get('device_requested')}` | **PyTorch:** `{hw.get('torch_version')}` | **Torchvision:** `{hw.get('torchvision_version')}` | **Precision:** `{hw.get('dtype')}`",
        f"- **Config:** `rounds={cfg.get('rounds')}`, `epochs={cfg.get('epochs')}`, `batch_size={cfg.get('batch_size')}`, `max_batches={cfg.get('max_batches')}`, `lr={cfg.get('lr')}`, `mu={cfg.get('mu')}`, `pos_weight={cfg.get('pos_weight')}`, `seed={cfg.get('seed')}`, `pretrained=False`",
        "",
    ]

    if mode == "PILOT":
        lines.extend([
            "> **PILOT NOTICE:** Training was subsampled (`max_batches` limited) for quick comparative feasibility. "
            "Do NOT treat pilot diagnostic scores as final full-dataset benchmarks.",
            "",
        ])

    if ds:
        tr = ds["splits"]["train"]
        va = ds["splits"]["val"]
        te = ds["splits"]["test"]
        lines.extend([
            "## Dataset Summary",
            f"- **Train:** {tr['num_samples']:,} samples / {tr['unique_patients']:,} patients ({tr['pneumonia_prevalence_pct']}% Pneumonia, majority baseline {tr['majority_class_baseline_acc']:.4f})",
            f"- **Val:** {va['num_samples']:,} samples / {va['unique_patients']:,} patients ({va['pneumonia_prevalence_pct']}% Pneumonia, majority baseline {va['majority_class_baseline_acc']:.4f})",
            f"- **Test:** {te['num_samples']:,} samples / {te['unique_patients']:,} patients ({te['pneumonia_prevalence_pct']}% Pneumonia, majority baseline {te['majority_class_baseline_acc']:.4f})",
            f"- **Derived `pos_weight` (train neg/pos):** `{ds['pos_weight_train_neg_over_pos']:.6f}`",
            "",
        ])

    lines.extend([
        "## Model Footprint & Theoretical Communication Overhead (3 Clients)",
        "| Variant | Status | Total Params | Param Red. | Raw Payload (MiB) | Serialized `.pt` (MiB) | Comm / Round (MiB) | Total Comm (MiB) | Comm Red. |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary.get("variants", []):
        fp = r.get("footprint") or {}
        cm = r.get("communication") or {}
        lines.append(
            f"| `{r['variant']}` | {r['status']} | {_fmt(fp.get('total_params'))} | "
            f"{_fmt(fp.get('param_reduction_vs_vit_b_16_pct'), 2)}% | "
            f"{_fmt(fp.get('raw_state_dict_mib'), 2)} | "
            f"{_fmt(fp.get('serialized_checkpoint_mib'), 2)} | "
            f"{_fmt(cm.get('combined_mib_per_round'), 2)} | "
            f"{_fmt(cm.get('total_mib_over_rounds'), 2)} | "
            f"{_fmt(cm.get('reduction_vs_vit_b_16_pct'), 2)}% |"
        )

    if any(r.get("efficiency") for r in summary.get("variants", [])):
        lines.extend([
            "",
            "## Computational Efficiency (median ms ± std ms)",
            "| Variant | Batch Fwd | B=1 Inf | B=1 Inf (Attn) | Batch Train Step | Inf Throughput (img/s) | Peak Inf VRAM (MiB) | Peak Train VRAM (MiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in summary.get("variants", []):
            ef = r.get("efficiency") or {}
            bf = ef.get("batch_forward") or {}
            si = ef.get("single_sample_inference") or {}
            ai = ef.get("attention_single_sample_inference") or {}
            ts = ef.get("batch_train_step") or {}
            lines.append(
                f"| `{r['variant']}` | "
                f"{_fmt(bf.get('median_ms'), 2)} ± {_fmt(bf.get('std_ms'), 2)} | "
                f"{_fmt(si.get('median_ms'), 2)} ± {_fmt(si.get('std_ms'), 2)} | "
                f"{_fmt(ai.get('median_ms'), 2)} ± {_fmt(ai.get('std_ms'), 2)} | "
                f"{_fmt(ts.get('median_ms'), 2)} ± {_fmt(ts.get('std_ms'), 2)} | "
                f"{_fmt(ef.get('batch_inference_throughput_samples_per_sec'), 2)} | "
                f"{_fmt(ef.get('peak_cuda_mem_inference_mib'), 1)} | "
                f"{_fmt(ef.get('peak_cuda_mem_training_mib'), 1)} |"
            )

    if any(r.get("full_test_metrics") for r in summary.get("variants", [])):
        lines.extend([
            "",
            f"## Full Validation & Test Diagnostic Evaluation (`mode={mode}`)",
            "| Variant | Round Time (s) | Total Time (s) | Val Loss | Val AUC | Test Loss | Test AUC | Test Acc | Sens | Spec | Prec | F1 | N Test |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in summary.get("variants", []):
            tt = r.get("training_timing") or {}
            vm = r.get("full_val_metrics") or {}
            tm = r.get("full_test_metrics") or {}
            lines.append(
                f"| `{r['variant']}` | {_fmt(tt.get('avg_round_duration_sec'), 2)} | "
                f"{_fmt(tt.get('total_federated_time_sec'), 2)} | "
                f"{_fmt(vm.get('loss'))} | {_fmt(vm.get('roc_auc'))} | "
                f"{_fmt(tm.get('loss'))} | {_fmt(tm.get('roc_auc'))} | "
                f"{_fmt(tm.get('accuracy'))} | {_fmt(tm.get('sensitivity'))} | "
                f"{_fmt(tm.get('specificity'))} | {_fmt(tm.get('precision'))} | "
                f"{_fmt(tm.get('f1'))} | {_fmt(tm.get('num_samples'))} |"
            )

    lines.extend([
        "",
        "## Limitations & Notes",
        "- All variants trained/timed with `pretrained=False` to isolate architectural trade-offs.",
        "- Communication overhead is theoretical raw tensor payload bytes (parameters + buffers), not real measured network bandwidth.",
        "- Results are academic research benchmarks and do not imply clinical readiness.",
    ])

    failed = [r for r in summary.get("variants", []) if r.get("status") != "ok"]
    if failed:
        lines.extend(["", "## Failed / Incomplete Variants"])
        for r in failed:
            lines.append(f"- `{r['variant']}` ({r['status']}): {r.get('error')}")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def _bar_plot(labels: list[str], values: list[float], title: str, ylabel: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(labels, values, color="#2563eb")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_plots(summary: dict[str, Any], plots_dir: str) -> list[str]:
    """Generate comparison plots, skipping missing/failed entries (never plotting 0 for missing)."""
    os.makedirs(plots_dir, exist_ok=True)
    saved: list[str] = []
    ok = [r for r in summary.get("variants", []) if r.get("status") == "ok"]
    if not ok:
        return saved

    # 1. Parameter count
    items = [(r["variant"], r["footprint"]["total_params"] / 1e6) for r in ok if r.get("footprint")]
    if items:
        p = os.path.join(plots_dir, "parameter_count.png")
        _bar_plot([x[0] for x in items], [x[1] for x in items], "FedMed MultimodalNet Parameters", "Parameters (Millions)", p)
        saved.append(p)

    # 2. Checkpoint size
    items = [(r["variant"], r["footprint"]["serialized_checkpoint_mib"]) for r in ok if r.get("footprint")]
    if items:
        p = os.path.join(plots_dir, "checkpoint_size.png")
        _bar_plot([x[0] for x in items], [x[1] for x in items], "Serialized Checkpoint Size", "Size (MiB)", p)
        saved.append(p)

    # 3. Training latency
    items = [
        (r["variant"], r["efficiency"]["batch_train_step"]["median_ms"])
        for r in ok
        if r.get("efficiency") and r["efficiency"].get("batch_train_step")
    ]
    if items:
        p = os.path.join(plots_dir, "training_latency.png")
        _bar_plot([x[0] for x in items], [x[1] for x in items], "Batch Training Step Latency (Median)", "Latency (ms)", p)
        saved.append(p)

    # 4. Inference latency (standard vs attention-enabled)
    inf_rows = [r for r in ok if r.get("efficiency")]
    if inf_rows:
        labels = [r["variant"] for r in inf_rows]
        std_vals = [r["efficiency"]["single_sample_inference"]["median_ms"] for r in inf_rows]
        attn_vals = [r["efficiency"]["attention_single_sample_inference"]["median_ms"] for r in inf_rows]
        x = np.arange(len(labels))
        w = 0.35
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(x - w / 2, std_vals, w, label="Standard (B=1)")
        ax.bar(x + w / 2, attn_vals, w, label="With Attention (B=1)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title("Single-Sample Inference Latency (Median)")
        ax.set_ylabel("Latency (ms)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = os.path.join(plots_dir, "inference_latency.png")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 5. Peak GPU memory
    mem_rows = [
        r for r in ok
        if (r.get("efficiency") or {}).get("peak_cuda_mem_training_mib") is not None
        or (r.get("training_timing") or {}).get("peak_cuda_mem_training_mib") is not None
    ]
    if mem_rows:
        labels = [r["variant"] for r in mem_rows]
        inf_m = [(r.get("efficiency") or {}).get("peak_cuda_mem_inference_mib") for r in mem_rows]
        trn_m = [
            (r.get("efficiency") or {}).get("peak_cuda_mem_training_mib")
            if (r.get("efficiency") or {}).get("peak_cuda_mem_training_mib") is not None
            else (r.get("training_timing") or {}).get("peak_cuda_mem_training_mib")
            for r in mem_rows
        ]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(labels))
        if all(v is not None for v in inf_m):
            w = 0.35
            ax.bar(x - w / 2, inf_m, w, label="Inference Peak")
            ax.bar(x + w / 2, trn_m, w, label="Training Peak")
            ax.legend()
        else:
            ax.bar(x, trn_m, label="Training Peak")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title("Peak Allocated CUDA Memory")
        ax.set_ylabel("Memory (MiB)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = os.path.join(plots_dir, "peak_gpu_memory.png")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 6. Communication overhead per round
    items = [(r["variant"], r["communication"]["combined_mib_per_round"]) for r in ok if r.get("communication")]
    if items:
        p = os.path.join(plots_dir, "communication_overhead.png")
        _bar_plot([x[0] for x in items], [x[1] for x in items], "Theoretical FL Communication / Round (3 Clients)", "Payload (MiB)", p)
        saved.append(p)

    # 7 & 8. ROC-AUC vs training time / model size (valid finite ROC-AUC only)
    auc_rows = [
        r for r in ok
        if (r.get("full_test_metrics") or {}).get("roc_auc") is not None
    ]
    if auc_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for r in auc_rows:
            t = r["training_timing"]["total_federated_time_sec"]
            a = r["full_test_metrics"]["roc_auc"]
            ax.scatter(t, a, s=90)
            ax.annotate(r["variant"], (t, a), textcoords="offset points", xytext=(6, 6))
        ax.set_title(f"Test ROC-AUC vs. Federated Training Time ({summary.get('mode', '').upper()})")
        ax.set_xlabel("Total Federated Training Time (s)")
        ax.set_ylabel("Test ROC-AUC")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = os.path.join(plots_dir, "roc_auc_vs_training_time.png")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for r in auc_rows:
            s = r["footprint"]["serialized_checkpoint_mib"]
            a = r["full_test_metrics"]["roc_auc"]
            ax.scatter(s, a, s=90)
            ax.annotate(r["variant"], (s, a), textcoords="offset points", xytext=(6, 6))
        ax.set_title(f"Test ROC-AUC vs. Checkpoint Size ({summary.get('mode', '').upper()})")
        ax.set_xlabel("Serialized Checkpoint Size (MiB)")
        ax.set_ylabel("Test ROC-AUC")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = os.path.join(plots_dir, "roc_auc_vs_model_size.png")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

        # 9. Sensitivity, Specificity, F1
        labels = [r["variant"] for r in auc_rows]
        sens = [r["full_test_metrics"]["sensitivity"] for r in auc_rows]
        spec = [r["full_test_metrics"]["specificity"] for r in auc_rows]
        f1s = [r["full_test_metrics"]["f1"] for r in auc_rows]
        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.bar(x - w, sens, w, label="Sensitivity")
        ax.bar(x, spec, w, label="Specificity")
        ax.bar(x + w, f1s, w, label="F1-Score")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f"Test Sensitivity, Specificity & F1 ({summary.get('mode', '').upper()})")
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p = os.path.join(plots_dir, "diagnostic_metrics_comparison.png")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    return saved


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FedMed Phase 4 Controlled ViT Performance Benchmarking Suite"
    )
    parser.add_argument(
        "--mode",
        choices=["efficiency", "pilot", "full"],
        default="efficiency",
        help="Benchmark mode: efficiency, pilot (subsampled), or full.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        help="ViT variants to benchmark (default: vit_b_16 vit_b_32 vit_s_16 vit_t_16).",
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed/mimic_stage9",
        help="Dataset directory containing train/val/test and Non-IID client splits.",
    )
    parser.add_argument(
        "--image-root",
        default="data/FedMed_Data",
        help="Root directory for image resolution (FEDMED_IMAGE_ROOT).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/vit_benchmark",
        help="Isolated root output directory for reports, plots, and checkpoints.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device ('cuda' or 'cpu').",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--rounds", type=int, default=None, help="Federated rounds (default: 2 pilot, 5 full/efficiency).")
    parser.add_argument("--epochs", type=int, default=None, help="Local epochs per round (default: 1 pilot, 2 full).")
    parser.add_argument("--batch-size", type=int, default=4, help="Training/timing batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Validation/test evaluation batch size.")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Max training batches per client per epoch (pilot default: 10, full default: None).",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--mu", type=float, default=0.01, help="FedProx proximal coefficient.")
    parser.add_argument("--num-clients", type=int, default=3, help="Number of participating clients for comm estimates.")
    parser.add_argument("--fusion-type", choices=["transformer", "concat"], default="transformer")
    parser.add_argument("--warmup-iters", type=int, default=5, help="Warm-up iterations before timing.")
    parser.add_argument("--timing-iters", type=int, default=20, help="Measured timing iterations.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary classification decision threshold.")
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=None,
        help="Override positive class weight (default: auto-computed from training split).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    mode = args.mode
    rounds = args.rounds if args.rounds is not None else (2 if mode == "pilot" else 5)
    epochs = args.epochs if args.epochs is not None else (1 if mode == "pilot" else 2)
    max_batches = args.max_batches if args.max_batches is not None else (10 if mode == "pilot" else None)
    eval_batch_size = args.eval_batch_size if args.eval_batch_size is not None else args.batch_size

    if rounds < 1 or epochs < 1 or args.batch_size < 2:
        raise ValueError("rounds and epochs must be >= 1; batch-size must be >= 2 (ClinicalEncoder uses BatchNorm1d).")
    if mode == "full" and args.max_batches is not None:
        print("[Benchmark] WARNING: --max-batches specified in full mode; results will be subsampled!")

    dataset_stats = None
    pos_weight = args.pos_weight
    num_clinical_features = 8
    if os.path.isdir(args.data_dir):
        dataset_stats = verify_dataset_stats(args.data_dir, args.image_root)
        num_clinical_features = int(dataset_stats["num_clinical_features"])
        if pos_weight is None:
            pos_weight = float(dataset_stats["pos_weight_train_neg_over_pos"])
    elif mode != "efficiency":
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")
    elif pos_weight is None:
        raise ValueError("Provide --pos-weight when running efficiency mode without --data-dir.")

    mode_out_dir = resolve_mode_output_dir(args.output_dir, mode, args.seed)
    os.makedirs(mode_out_dir, exist_ok=True)

    results: list[dict[str, Any]] = []
    for variant in args.variants:
        print("=" * 72)
        print(f"[Benchmark | mode={mode}] Running variant: {variant}")
        print("=" * 72)
        if mode == "efficiency":
            res = benchmark_variant_efficiency(
                variant=variant,
                num_clinical_features=num_clinical_features,
                fusion_type=args.fusion_type,
                batch_size=args.batch_size,
                device=args.device,
                pos_weight=pos_weight,
                lr=args.lr,
                warmup_iters=args.warmup_iters,
                timing_iters=args.timing_iters,
                seed=args.seed,
                num_clients=args.num_clients,
                num_rounds_for_comm=rounds,
            )
        else:
            res = benchmark_variant_federated(
                variant=variant,
                mode=mode,
                data_dir=args.data_dir,
                image_root=args.image_root,
                base_output_dir=args.output_dir,
                device=args.device,
                seed=args.seed,
                num_rounds=rounds,
                local_epochs=epochs,
                batch_size=args.batch_size,
                eval_batch_size=eval_batch_size,
                max_batches=max_batches,
                lr=args.lr,
                mu=args.mu,
                pos_weight=pos_weight,
                fusion_type=args.fusion_type,
                threshold=args.threshold,
                num_clients=args.num_clients,
            )
        results.append(res)
        print(f"[Benchmark] {variant} -> status={res['status']}" + (f" ({res['error']})" if res.get("error") else ""))

    # For pilot/full, merge previously completed variant result.json files ONLY when
    # their recorded run_config matches the current invocation (prevents silent mixing).
    if mode in {"pilot", "full"}:
        current_run_cfg = {
            "data_dir": args.data_dir,
            "seed": args.seed,
            "rounds": rounds,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": eval_batch_size,
            "max_batches": max_batches,
            "lr": args.lr,
            "mu": args.mu,
            "pos_weight": round(float(pos_weight), 6),
            "fusion_type": args.fusion_type,
            "threshold": args.threshold,
            "num_clients": args.num_clients,
            "pretrained": False,
        }
        existing_map = {r["variant"]: r for r in results}
        for entry in sorted(os.listdir(mode_out_dir)):
            cand = os.path.join(mode_out_dir, entry, "result.json")
            if entry not in existing_map and os.path.isfile(cand):
                with open(cand, "r", encoding="utf-8") as f:
                    prev = json.load(f)
                prev_cfg = prev.get("run_config")
                if prev_cfg == current_run_cfg:
                    existing_map[entry] = prev
                else:
                    print(
                        f"[Benchmark] WARNING: Skipping stale/incompatible result for "
                        f"'{entry}' in {cand} (run_config differs from current run)."
                    )
        ordered_keys = [v for v in DEFAULT_VARIANTS if v in existing_map]
        ordered_keys.extend(sorted(k for k in existing_map if k not in ordered_keys))
        results = [existing_map[k] for k in ordered_keys]

    attach_relative_reductions(results)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "hardware": get_hardware_info(args.device),
        "config": {
            "variants": args.variants,
            "data_dir": args.data_dir,
            "image_root": args.image_root,
            "device": args.device,
            "seed": args.seed,
            "rounds": rounds,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": eval_batch_size,
            "max_batches": max_batches,
            "lr": args.lr,
            "mu": args.mu,
            "num_clients": args.num_clients,
            "fusion_type": args.fusion_type,
            "num_clinical_features": num_clinical_features,
            "pos_weight": round(float(pos_weight), 6),
            "threshold": args.threshold,
            "warmup_iters": args.warmup_iters,
            "timing_iters": args.timing_iters,
            "pretrained": False,
        },
        "dataset_stats": dataset_stats,
        "variants": results,
    }

    report_paths = write_reports(summary, mode_out_dir)
    plot_paths = generate_plots(summary, os.path.join(mode_out_dir, "plots"))

    print("\n" + "=" * 72)
    print(f"BENCHMARK COMPLETE (mode={mode})")
    for k, v in report_paths.items():
        print(f"  - {k}: {os.path.abspath(v)}")
    print(f"  - plots ({len(plot_paths)}): {os.path.abspath(os.path.join(mode_out_dir, 'plots'))}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
