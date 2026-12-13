"""
tests/test_aron_50_75.py
Unit & integration tests for Aron's 50% (Non-IID Dirichlet + DataLoader)
and 75% (MIMIC 8-parameter splits + SQLite fedmed_registry.db) deliverables.
"""
import os
import tempfile
import unittest
import numpy as np
import pandas as pd
from PIL import Image

from data.database import (
    get_active_checkpoint,
    get_client_metrics,
    get_rounds_history,
    init_db,
    list_checkpoints,
    log_client_metric,
    log_round,
    register_checkpoint,
    set_active_checkpoint,
)
from data.multimodal_dataset import MultimodalDataset, get_client_loader, get_test_loader, get_val_loader
from scripts.stage8_non_iid_partitions import generate_non_iid_partitions
from scripts.stage9_prepare_mimic_splits import prepare_mimic_splits


def _make_synthetic_mimic_df(n_patients: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n_patients):
        pid = f"mimic_{1000 + i}"
        label = 1 if i < (n_patients // 3) else 0
        for scan in range(2):
            sid = f"mimic_img_{i}_{scan}"
            rows.append(
                {
                    "sample_id": sid,
                    "dataset_source": "mimic_cxr",
                    "patient_id": pid,
                    "study_id": f"s{i}",
                    "image_path": f"{sid}.jpg",
                    "age": float(rng.integers(25, 85)),
                    "sex": "F" if i % 2 == 0 else "M",
                    "view_type": "Frontal",
                    "projection": "AP",
                    "raw_label_info": str(float(label)),
                    "binary_label": label,
                    "spo2": float(rng.normal(95.0, 2.5)),
                    "resp_rate": float(rng.normal(20.0, 3.0)),
                    "heart_rate": float(rng.normal(86.0, 12.0)),
                    "temp_c": float(rng.normal(37.2, 0.6)),
                    "sbp": float(rng.normal(118.0, 15.0)),
                    "dbp": float(rng.normal(68.0, 10.0)),
                }
            )
    return pd.DataFrame(rows)


class TestAron50And75(unittest.TestCase):
    def test_50pct_non_iid_and_2dim_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = _make_synthetic_mimic_df(60).drop(
                columns=["spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"]
            )
            df.to_parquet(os.path.join(tmpdir, "train.parquet"), index=False)

            report = generate_non_iid_partitions(data_dir=tmpdir, alpha=0.5, num_clients=3, seed=42)
            self.assertTrue(report["zero_patient_overlap_verified"])

            patient_sets = []
            for cid in (1, 2, 3):
                loader = get_client_loader(cid, batch_size=8, shuffle=False, data_dir=tmpdir, non_iid=True)
                batch = next(iter(loader))
                self.assertEqual(batch["image"].shape[1:], (3, 224, 224))
                self.assertEqual(batch["clinical"].shape[1], 2)
                cdf = pd.read_parquet(os.path.join(tmpdir, f"client_{cid}_non_iid.parquet"))
                patient_sets.append(set(cdf["patient_id"]))

            self.assertEqual(len(patient_sets[0] & patient_sets[1]), 0)
            self.assertEqual(len(patient_sets[0] & patient_sets[2]), 0)
            self.assertEqual(len(patient_sets[1] & patient_sets[2]), 0)

    def test_75pct_mimic_splits_and_8dim_loaders(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "imgs")
            out_dir = os.path.join(tmpdir, "prep")
            os.makedirs(img_dir, exist_ok=True)

            df = _make_synthetic_mimic_df(60)
            for sid in df["sample_id"]:
                Image.new("RGB", (32, 32), color=(120, 120, 120)).save(os.path.join(img_dir, f"{sid}.jpg"))

            csv_path = os.path.join(tmpdir, "mimic_icu_ed_cohort.csv")
            df.to_csv(csv_path, index=False)

            report = prepare_mimic_splits(input_csv=csv_path, output_dir=out_dir, image_dir=img_dir, alpha=0.5, seed=42)
            self.assertTrue(report["zero_leakage_verified"])
            self.assertTrue(os.path.exists(os.path.join(out_dir, "clinical_stats.json")))

            for loader in [
                get_client_loader(1, batch_size=4, data_dir=out_dir, non_iid=False),
                get_client_loader(1, batch_size=4, data_dir=out_dir, non_iid=True),
                get_val_loader(batch_size=4, data_dir=out_dir),
                get_test_loader(batch_size=4, data_dir=out_dir),
            ]:
                batch = next(iter(loader))
                self.assertEqual(batch["image"].shape[1:], (3, 224, 224))
                self.assertEqual(batch["clinical"].shape[1], 8)
                self.assertFalse(batch["clinical"].isnan().any())

    def test_75pct_sqlite_database(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "fedmed_registry.db")
            init_db(db_path)

            log_round(1, global_loss=0.62, global_accuracy=0.76, aggregation_method="FedProx", distribution_type="Non-IID", db_path=db_path)
            log_client_metric(1, round_number=1, local_loss=0.58, sample_count=1200, db_path=db_path)
            register_checkpoint(
                version_id="v1_r1",
                round_number=1,
                aggregation_method="FedProx",
                distribution_type="Non-IID",
                test_accuracy=0.76,
                test_roc_auc=0.82,
                test_sensitivity=0.74,
                test_specificity=0.78,
                checkpoint_path="best_global_model.pt",
                is_active=True,
                db_path=db_path,
            )
            register_checkpoint(
                version_id="v2_r2",
                round_number=2,
                aggregation_method="FedProx",
                distribution_type="Non-IID",
                test_accuracy=0.79,
                test_roc_auc=0.85,
                test_sensitivity=0.77,
                test_specificity=0.81,
                checkpoint_path="best_global_r2.pt",
                is_active=False,
                db_path=db_path,
            )

            self.assertEqual(len(get_rounds_history(db_path)), 1)
            self.assertEqual(len(get_client_metrics(db_path)), 1)
            self.assertEqual(len(list_checkpoints(db_path)), 2)
            self.assertEqual(get_active_checkpoint(db_path)["version_id"], "v1_r1")

            set_active_checkpoint("v2_r2", db_path=db_path)
            self.assertEqual(get_active_checkpoint(db_path)["version_id"], "v2_r2")


if __name__ == "__main__":
    unittest.main(verbosity=2)

