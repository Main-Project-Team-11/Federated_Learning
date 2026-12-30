"""
scripts/stage9_prepare_mimic_splits.py
Stage 9 MIMIC-CXR + MIMIC-IV/ED 8-Parameter Splitting & Partitioning (75% Milestone).

Takes a harmonized MIMIC CSV (e.g., mimic_icu_ed_cohort.csv or mimic_icu_cohort.csv),
optionally verifies downloaded images exist in --image-dir, creates zero-leakage
patient-level 70/15/15 splits, fits clinical_stats.json strictly on train, and
generates both IID (client_1..3) and Non-IID (Stage 8 Dirichlet) partitions.
"""
import argparse
import json
import os
import pathlib
import sys
import numpy as np
import pandas as pd

_PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.stage8_non_iid_partitions import generate_non_iid_partitions


NUMERIC_CLINICAL_COLS = ["age", "spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"]


def _split_70_15_15(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(arr)
    n_tr = int(0.70 * n)
    n_va = int(0.15 * n)
    return arr[:n_tr], arr[n_tr : n_tr + n_va], arr[n_tr + n_va :]


def _discover_images(image_dir: str) -> dict[str, str]:
    """
    Recursively index .jpg images under image_dir (searching all mimic_part_*
    subdirectories when present, or image_dir recursively otherwise).

    Returns a dictionary mapping image stem (sample_id) -> absolute file path.
    Raises ValueError on invalid directory, duplicate stems, or zero images found.
    """
    if not image_dir or not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image root directory does not exist or is not a directory: {image_dir}")

    root = pathlib.Path(image_dir).resolve()
    part_dirs = sorted(p for p in root.glob("mimic_part_*") if p.is_dir())
    search_roots = part_dirs if part_dirs else [root]

    image_index: dict[str, str] = {}
    for search_root in search_roots:
        for dirpath, _, filenames in os.walk(search_root):
            for fname in filenames:
                if not fname.lower().endswith(".jpg"):
                    continue
                stem = os.path.splitext(fname)[0]
                abs_path = os.path.abspath(os.path.join(dirpath, fname))
                if stem in image_index:
                    raise ValueError(
                        f"Duplicate image stem '{stem}' found at '{abs_path}' "
                        f"(already indexed at '{image_index[stem]}')."
                    )
                image_index[stem] = abs_path

    if not image_index:
        raise ValueError(f"No .jpg images found under image root: {root}")

    return image_index


def prepare_mimic_splits(
    input_csv: str,
    output_dir: str,
    image_dir: str | None = None,
    alpha: float = 0.5,
    seed: int = 42,
) -> dict:
    """Split MIMIC 8-parameter cohort into train/val/test, IID clients, and Non-IID clients."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_csv)
    csv_total_records = int(len(df))

    # Require complete vital presence (spo2 + heart_rate) and valid age/sex
    df = df[df["spo2"].notna() & df["heart_rate"].notna()].copy()
    df = df[df["age"].between(1, 105) & df["sex"].isin(["M", "F"])].copy()
    after_clinical_records = int(len(df))

    image_stats = {
        "csv_total_records": csv_total_records,
        "after_clinical_filter": after_clinical_records,
        "indexed_images": 0,
        "matched_records": after_clinical_records,
        "missing_records": 0,
        "retained_records": after_clinical_records,
    }

    if image_dir is not None:
        image_index = _discover_images(image_dir)
        sample_ids = df["sample_id"].astype(str)
        matched_paths = sample_ids.map(image_index)
        matched_mask = matched_paths.notna()

        matched_count = int(matched_mask.sum())
        missing_count = int((~matched_mask).sum())

        df = df[matched_mask].copy()
        df["image_path"] = matched_paths[matched_mask].to_numpy()

        image_stats.update(
            {
                "indexed_images": len(image_index),
                "matched_records": matched_count,
                "missing_records": missing_count,
                "retained_records": int(len(df)),
            }
        )
        print(
            f"[Image Discovery] Indexed: {len(image_index):,} | "
            f"Matched: {matched_count:,} | Missing: {missing_count:,} | "
            f"Retained: {len(df):,}"
        )

    if len(df) == 0:
        raise ValueError("No valid MIMIC records remain after filtering.")

    patients = df.groupby("patient_id")["binary_label"].max()
    pos_pts = patients[patients == 1].index.to_numpy()
    neg_pts = patients[patients == 0].index.to_numpy()

    rng = np.random.default_rng(seed)
    rng.shuffle(pos_pts)
    rng.shuffle(neg_pts)

    p_tr, p_va, p_te = _split_70_15_15(pos_pts)
    n_tr, n_va, n_te = _split_70_15_15(neg_pts)

    train_pts = set(p_tr) | set(n_tr)
    val_pts = set(p_va) | set(n_va)
    test_pts = set(p_te) | set(n_te)

    assert len(train_pts & val_pts) == 0
    assert len(train_pts & test_pts) == 0
    assert len(val_pts & test_pts) == 0

    train_df = df[df["patient_id"].isin(train_pts)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_pts)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_pts)].reset_index(drop=True)

    # Fit z-score statistics strictly on TRAIN (zero leakage)
    stats = {}
    for col in NUMERIC_CLINICAL_COLS:
        if col in train_df.columns:
            col_vals = pd.to_numeric(train_df[col], errors="coerce").dropna()
            mean_val = float(col_vals.mean()) if len(col_vals) else 0.0
            std_val = float(col_vals.std()) if len(col_vals) and col_vals.std() > 0 else 1.0
            stats[col] = {"mean": mean_val, "std": std_val}

    with open(os.path.join(output_dir, "clinical_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_df.to_parquet(os.path.join(output_dir, f"{split_name}.parquet"), index=False)
        split_df.to_csv(os.path.join(output_dir, f"{split_name}.csv"), index=False)

    # 3 IID Hospital Clients from train_df
    c_pos = np.array_split(p_tr, 3)
    c_neg = np.array_split(n_tr, 3)
    iid_summary = {}
    for cid in range(1, 4):
        c_pts = set(c_pos[cid - 1]) | set(c_neg[cid - 1])
        cdf = train_df[train_df["patient_id"].isin(c_pts)].reset_index(drop=True)
        cdf.to_parquet(os.path.join(output_dir, f"client_{cid}.parquet"), index=False)
        cdf.to_csv(os.path.join(output_dir, f"client_{cid}.csv"), index=False)
        n_pos = int((cdf["binary_label"] == 1).sum())
        iid_summary[f"client_{cid}"] = {
            "total_samples": int(len(cdf)),
            "unique_patients": len(c_pts),
            "positive_samples": n_pos,
            "negative_samples": int(len(cdf) - n_pos),
            "pneumonia_prevalence_pct": round(100.0 * n_pos / max(len(cdf), 1), 2),
        }

    # 3 Non-IID Dirichlet Hospital Clients (reuses Stage 8)
    non_iid_report = generate_non_iid_partitions(data_dir=output_dir, alpha=alpha, num_clients=3, seed=seed)

    report = {
        "total_records": int(len(df)),
        "unique_patients": int(len(patients)),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "zero_leakage_verified": True,
        "clinical_features": ["age", "sex", "spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"],
        "image_discovery": image_stats,
        "iid_summary": iid_summary,
        "non_iid_summary": non_iid_report["clients"],
    }
    with open(os.path.join(output_dir, "stage9_mimic_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 9: MIMIC 8-Parameter Split & Partition Builder")
    parser.add_argument("--input-csv", required=True, help="Path to mimic_icu_ed_cohort.csv or mimic_icu_cohort.csv")
    parser.add_argument("--output-dir", required=True, help="Output directory for splits & parquets")
    parser.add_argument("--image-dir", default=None, help="Optional directory containing <sample_id>.jpg files")
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha for Non-IID partitions")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    report = prepare_mimic_splits(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        image_dir=args.image_dir,
        alpha=args.alpha,
        seed=args.seed,
    )
    print("=" * 60)
    print("STAGE 9: MIMIC 8-PARAMETER SPLITS COMPLETE")
    print("=" * 60)
    print(f"Total: {report['total_records']:,} | Train: {report['train_samples']:,} | Val: {report['val_samples']:,} | Test: {report['test_samples']:,}")
    for cname, stats in report["non_iid_summary"].items():
        print(f"  Non-IID {cname}: {stats['total_samples']:,} samples | Pneumonia={stats['pneumonia_prevalence_pct']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

