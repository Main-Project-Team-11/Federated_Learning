"""
tests/test_model_registry.py
Unit & integration tests for Aron's 100% milestone deliverables:
  - models/model_registry.py (rollback engine + validation + atomic DB sync)
  - scripts/stage10_dataset_audit_trail.py (multi-dataset audit trail generator)
"""
import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn

from data.database import register_checkpoint
from models.clinical_encoder import ClinicalEncoder
from models.model_registry import (
    get_active_version,
    list_registered_versions,
    rollback_to_best_checkpoint,
    rollback_to_checkpoint,
)
from scripts.stage10_dataset_audit_trail import generate_audit_trail


class TestModelRegistryRollback(unittest.TestCase):
    def _save_encoder(self, path: str, input_dim: int, fill_value: float, wrap: bool = False) -> dict:
        model = ClinicalEncoder(input_dim=input_dim, hidden_dim=32, output_dim=64)
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(fill_value)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        payload = {"state_dict": state, "meta": "test"} if wrap else state
        torch.save(payload, path)
        return state

    def test_rollback_restores_weights_and_active_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "fedmed_registry.db")
            v1_path = os.path.join(tmpdir, "v1.pt")
            v2_path = os.path.join(tmpdir, "v2.pt")

            v1_state = self._save_encoder(v1_path, input_dim=8, fill_value=0.25, wrap=False)
            v2_state = self._save_encoder(v2_path, input_dim=8, fill_value=0.75, wrap=True)

            register_checkpoint(
                "v1_r1", 1, "FedAvg", "IID", 0.72, 0.78, 0.80, 0.68, v1_path, is_active=False, db_path=db_path
            )
            register_checkpoint(
                "v2_r2", 2, "FedProx", "Non-IID", 0.75, 0.82, 0.83, 0.70, v2_path, is_active=True, db_path=db_path
            )

            target = ClinicalEncoder(input_dim=8, hidden_dim=32, output_dim=64)
            target.load_state_dict(v2_state)

            # Roll back to v1 (raw state_dict)
            rollback_to_checkpoint("v1_r1", target, db_path=db_path)
            self.assertEqual(get_active_version(db_path=db_path)["version_id"], "v1_r1")
            for k, expected in v1_state.items():
                self.assertTrue(torch.allclose(target.state_dict()[k], expected))

            # Roll back to best checkpoint by ROC-AUC (v2, wrapped {"state_dict": ...})
            _, best = rollback_to_best_checkpoint(target, metric="test_roc_auc", db_path=db_path)
            self.assertEqual(best["version_id"], "v2_r2")
            self.assertEqual(get_active_version(db_path=db_path)["version_id"], "v2_r2")
            for k, expected in v2_state.items():
                self.assertTrue(torch.allclose(target.state_dict()[k], expected))
            self.assertEqual(len(list_registered_versions(db_path=db_path)), 2)

    def test_rollback_missing_version_raises_key_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "fedmed_registry.db")
            target = ClinicalEncoder(input_dim=2, hidden_dim=32, output_dim=64)
            with self.assertRaises(KeyError):
                rollback_to_checkpoint("does_not_exist", target, db_path=db_path)

    def test_rollback_missing_file_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "fedmed_registry.db")
            v1_path = os.path.join(tmpdir, "v1.pt")
            missing_path = os.path.join(tmpdir, "deleted.pt")

            v1_state = self._save_encoder(v1_path, input_dim=2, fill_value=0.5)
            register_checkpoint(
                "v1_active", 1, "FedAvg", "IID", 0.70, 0.75, 0.76, 0.65, v1_path, is_active=True, db_path=db_path
            )
            register_checkpoint(
                "v2_missing", 2, "FedAvg", "IID", 0.80, 0.85, 0.86, 0.75, missing_path, is_active=False, db_path=db_path
            )

            target = ClinicalEncoder(input_dim=2, hidden_dim=32, output_dim=64)
            target.load_state_dict(v1_state)

            with self.assertRaises(FileNotFoundError):
                rollback_to_checkpoint("v2_missing", target, db_path=db_path)

            # Active flag and weights must remain unchanged
            self.assertEqual(get_active_version(db_path=db_path)["version_id"], "v1_active")
            for k, expected in v1_state.items():
                self.assertTrue(torch.allclose(target.state_dict()[k], expected))

    def test_rollback_shape_mismatch_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "fedmed_registry.db")
            v2_path = os.path.join(tmpdir, "v2_2dim.pt")
            v8_path = os.path.join(tmpdir, "v8_8dim.pt")

            v2_state = self._save_encoder(v2_path, input_dim=2, fill_value=0.1)
            self._save_encoder(v8_path, input_dim=8, fill_value=0.9)

            register_checkpoint(
                "v2_dim", 1, "FedAvg", "IID", 0.70, 0.74, 0.72, 0.68, v2_path, is_active=True, db_path=db_path
            )
            register_checkpoint(
                "v8_dim", 2, "FedProx", "Non-IID", 0.75, 0.80, 0.82, 0.70, v8_path, is_active=False, db_path=db_path
            )

            target = ClinicalEncoder(input_dim=2, hidden_dim=32, output_dim=64)
            target.load_state_dict(v2_state)

            with self.assertRaises(ValueError):
                rollback_to_checkpoint("v8_dim", target, db_path=db_path)

            # Active flag and weights must remain unchanged
            self.assertEqual(get_active_version(db_path=db_path)["version_id"], "v2_dim")
            for k, expected in v2_state.items():
                self.assertTrue(torch.allclose(target.state_dict()[k], expected))

    def test_rollback_works_with_arbitrary_module(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "fedmed_registry.db")
            ckpt_path = os.path.join(tmpdir, "lin.pt")
            model_a = nn.Linear(4, 2)
            with torch.no_grad():
                model_a.weight.fill_(1.5)
                model_a.bias.fill_(-0.5)
            torch.save(model_a.state_dict(), ckpt_path)

            register_checkpoint(
                "lin_v1", 1, "FedAvg", "IID", 0.9, 0.9, 0.9, 0.9, ckpt_path, is_active=False, db_path=db_path
            )
            model_b = nn.Linear(4, 2)
            rollback_to_checkpoint("lin_v1", model_b, db_path=db_path)
            self.assertTrue(torch.allclose(model_b.weight, model_a.weight))
            self.assertTrue(torch.allclose(model_b.bias, model_a.bias))

    def test_stage10_audit_trail_with_mimic_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mimic_report_path = os.path.join(tmpdir, "stage9_mimic_report.json")
            with open(mimic_report_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "total_records": 12624,
                        "unique_patients": 5000,
                        "train_samples": 8784,
                        "val_samples": 1881,
                        "test_samples": 1959,
                        "zero_leakage_verified": True,
                        "clinical_features": ["age", "sex", "spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"],
                        "non_iid_summary": {
                            "client_1": {
                                "total_samples": 3000,
                                "unique_patients": 1200,
                                "positive_samples": 1000,
                                "negative_samples": 2000,
                                "pneumonia_prevalence_pct": 33.33,
                            }
                        },
                    },
                    f,
                )

            json_path, md_path, audit = generate_audit_trail(
                data_dir="data_prep",
                output_dir=tmpdir,
                mimic_report_path=mimic_report_path,
            )
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            self.assertEqual(audit["cohorts"]["nih_chexpert_2param"]["overall"]["total_valid_records"], 118654)
            self.assertEqual(audit["cohorts"]["mimic_8param"]["total_records"], 12624)
            self.assertEqual(audit["total_clean_records_across_available_cohorts"], 118654 + 12624)


if __name__ == "__main__":
    unittest.main()

