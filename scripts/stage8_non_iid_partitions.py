"""
scripts/stage8_non_iid_partitions.py
Stage 8 Non-IID Dirichlet Client Partitioning (50% Milestone).

Partitions training data (train.parquet) across 3 simulated hospital clients
using a Dirichlet distribution Dir(alpha) to introduce realistic label skew
while preserving strict patient-level isolation (zero patient overlap).

Outputs (written to data_dir, defaulting to FEDMED_DATA_DIR or ../data_prep):
  client_1_non_iid.parquet & client_1_non_iid.csv
  client_2_non_iid.parquet & client_2_non_iid.csv
  client_3_non_iid.parquet & client_3_non_iid.csv
  stage8_non_iid_report.json
"""
import argparse
import json
import os
import pathlib
import sys
import numpy as np
import pandas as pd


_DEFAULT_DATA_DIR = os.environ.get(
    "FEDMED_DATA_DIR",
    str(pathlib.Path(__file__).resolve().parent.parent / "data_prep"),
)


def _split_by_dirichlet(patients: np.ndarray, alpha: float, num_clients: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Randomly permute patients and split according to a Dirichlet(alpha) draw."""
    shuffled = rng.permutation(patients)
    proportions = rng.dirichlet([alpha] * num_clients)
    counts = (proportions * len(shuffled)).astype(int)
    remainder = len(shuffled) - int(counts.sum())
    if remainder > 0:
        for idx in rng.choice(num_clients, size=remainder, replace=True):
            counts[idx] += 1

    splits = []
    start = 0
    for c in counts:
        splits.append(shuffled[start : start + c])
        start += c
    return splits


def generate_non_iid_partitions(
    data_dir: str = _DEFAULT_DATA_DIR,
    alpha: float = 0.5,
    num_clients: int = 3,
    seed: int = 42,
) -> dict:
    """Create patient-isolated Non-IID client partitions using Dir(alpha)."""
    train_parquet = os.path.join(data_dir, "train.parquet")
    train_csv = os.path.join(data_dir, "train.csv")
    if os.path.exists(train_parquet):
        train_df = pd.read_parquet(train_parquet)
    elif os.path.exists(train_csv):
        train_df = pd.read_csv(train_csv)
    else:
        raise FileNotFoundError(f"Training split not found in {data_dir}")

    patient_labels = train_df.groupby("patient_id")["binary_label"].max()
    pos_patients = patient_labels[patient_labels == 1].index.to_numpy()
    neg_patients = patient_labels[patient_labels == 0].index.to_numpy()

    rng = np.random.default_rng(seed)

    for _ in range(50):
        pos_splits = _split_by_dirichlet(pos_patients, alpha, num_clients, rng)
        neg_splits = _split_by_dirichlet(neg_patients, alpha, num_clients, rng)
        client_patient_sets = [set(p) | set(n) for p, n in zip(pos_splits, neg_splits)]
        if all(len(s) > 0 for s in client_patient_sets):
            break
    else:
        raise RuntimeError("Failed to generate non-empty Dirichlet client partitions.")

    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            overlap = client_patient_sets[i] & client_patient_sets[j]
            assert len(overlap) == 0, f"Patient leakage detected between client {i + 1} and {j + 1}: {len(overlap)}"

    report_clients = {}
    for cid in range(1, num_clients + 1):
        pts = client_patient_sets[cid - 1]
        cdf = train_df[train_df["patient_id"].isin(pts)].reset_index(drop=True)

        pq_path = os.path.join(data_dir, f"client_{cid}_non_iid.parquet")
        csv_path = os.path.join(data_dir, f"client_{cid}_non_iid.csv")
        cdf.to_parquet(pq_path, index=False)
        cdf.to_csv(csv_path, index=False)

        n_pos = int((cdf["binary_label"] == 1).sum())
        n_neg = int((cdf["binary_label"] == 0).sum())
        total = len(cdf)
        report_clients[f"client_{cid}"] = {
            "total_samples": total,
            "unique_patients": len(pts),
            "positive_samples": n_pos,
            "negative_samples": n_neg,
            "pneumonia_prevalence_pct": round(100.0 * n_pos / max(total, 1), 2),
        }

    report = {
        "alpha": alpha,
        "num_clients": num_clients,
        "seed": seed,
        "zero_patient_overlap_verified": True,
        "total_train_samples": int(len(train_df)),
        "clients": report_clients,
    }
    report_path = os.path.join(data_dir, "stage8_non_iid_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 8: Non-IID Dirichlet Client Partitioning")
    parser.add_argument("--data-dir", default=_DEFAULT_DATA_DIR, help="Path to data_prep directory")
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration parameter")
    parser.add_argument("--num-clients", type=int, default=3, help="Number of hospital clients")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("=" * 60)
    print(f"STAGE 8: NON-IID DIRICHLET PARTITIONING (alpha={args.alpha})")
    print("=" * 60)

    report = generate_non_iid_partitions(
        data_dir=args.data_dir,
        alpha=args.alpha,
        num_clients=args.num_clients,
        seed=args.seed,
    )
    for cname, stats in report["clients"].items():
        print(
            f"  {cname}: {stats['total_samples']:,} samples | "
            f"{stats['unique_patients']:,} patients | "
            f"Pneumonia={stats['pneumonia_prevalence_pct']}%"
        )
    print("Zero patient overlap verified. Report saved to stage8_non_iid_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

