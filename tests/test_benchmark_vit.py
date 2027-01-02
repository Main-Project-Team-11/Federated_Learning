"""
tests/test_benchmark_vit.py
Focused unit tests for Phase 4 benchmarking utilities (scripts/benchmark_vit_variants.py).

Uses tiny synthetic modules/data and temporary directories to keep RAM/VRAM low
and never overwrite repository checkpoints or outputs.
"""
import csv
import json
import os
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.benchmark_vit_variants import (
    BYTES_PER_MIB,
    attach_relative_reductions,
    build_arg_parser,
    bytes_to_mib,
    compute_pos_weight_from_labels,
    estimate_communication_overhead,
    evaluate_full_split,
    generate_plots,
    main as benchmark_main,
    measure_model_footprint,
    pct_reduction,
    resolve_mode_output_dir,
    seed_everything,
    write_reports,
)


class _TinyMultimodal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 1)

    def forward(self, images: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        return self.proj(clinical[:, :4])


class TestBenchmarkViT(unittest.TestCase):
    def test_01_parameter_counting_and_byte_mib_calculations(self) -> None:
        model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
        fp = measure_model_footprint(model)

        expected_params = (4 * 3 + 3) + (3 + 3)  # weights + biases + BN affine
        self.assertEqual(fp["total_params"], expected_params)
        self.assertEqual(fp["trainable_params"], expected_params)
        self.assertEqual(fp["raw_state_dict_bytes"], fp["param_bytes"] + fp["buffer_bytes"])
        self.assertAlmostEqual(fp["raw_state_dict_mib"], fp["raw_state_dict_bytes"] / BYTES_PER_MIB, places=4)
        self.assertGreater(fp["serialized_checkpoint_bytes"], 0)
        self.assertAlmostEqual(bytes_to_mib(BYTES_PER_MIB), 1.0, places=6)
        self.assertAlmostEqual(pct_reduction(25.0, 100.0), 75.0, places=6)

    def test_02_communication_overhead_calculations(self) -> None:
        payload = 1024 * 1024  # exactly 1 MiB
        comm = estimate_communication_overhead(
            raw_state_dict_bytes=payload,
            num_clients=3,
            num_rounds=5,
            baseline_bytes_per_round=12 * payload,
        )
        self.assertEqual(comm["broadcast_bytes_per_round"], 3 * payload)
        self.assertEqual(comm["upload_bytes_per_round"], 3 * payload)
        self.assertEqual(comm["combined_bytes_per_round"], 6 * payload)
        self.assertEqual(comm["total_bytes_over_rounds"], 30 * payload)
        self.assertAlmostEqual(comm["combined_mib_per_round"], 6.0, places=4)
        self.assertAlmostEqual(comm["reduction_vs_vit_b_16_pct"], 50.0, places=2)

    def test_03_class_weight_calculation(self) -> None:
        pos_w, n_pos, n_neg = compute_pos_weight_from_labels([0, 0, 0, 1, 1])
        self.assertEqual(n_pos, 2)
        self.assertEqual(n_neg, 3)
        self.assertAlmostEqual(pos_w, 1.5, places=6)

        with self.assertRaises(ValueError):
            compute_pos_weight_from_labels([0, 0, 0])
        with self.assertRaises(ValueError):
            compute_pos_weight_from_labels([])

    def test_04_config_validation_and_output_dir_isolation(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--mode", "pilot", "--seed", "7", "--rounds", "2"])
        self.assertEqual(args.mode, "pilot")
        self.assertEqual(args.seed, 7)

        d_eff = resolve_mode_output_dir("outputs/vit_benchmark", "efficiency", 42)
        d_pil_s = resolve_mode_output_dir("outputs/vit_benchmark", "pilot", 42, "vit_s_16")
        d_full_t = resolve_mode_output_dir("outputs/vit_benchmark", "full", 99, "vit_t_16")
        self.assertIn(os.path.join("efficiency", "seed_42"), d_eff)
        self.assertIn(os.path.join("pilot", "seed_42", "vit_s_16"), d_pil_s)
        self.assertIn(os.path.join("full", "seed_99", "vit_t_16"), d_full_t)
        self.assertNotEqual(d_pil_s, d_full_t)

        with self.assertRaises(ValueError):
            resolve_mode_output_dir("outputs/vit_benchmark", "invalid", 42)

    def test_05_single_class_undefined_roc_auc_handling(self) -> None:
        model = _TinyMultimodal()
        single_class_loader = [
            {
                "image": torch.zeros(4, 3, 4, 4),
                "clinical": torch.randn(4, 4),
                "label": torch.zeros(4, 1),
            }
        ]
        metrics = evaluate_full_split(model, single_class_loader, device="cpu", threshold=0.5)
        self.assertIsNone(metrics["roc_auc"])
        self.assertTrue(metrics["roc_auc_undefined"])
        self.assertEqual(metrics["num_samples"], 4)
        self.assertAlmostEqual(metrics["majority_class_baseline_acc"], 1.0, places=6)

    def test_06_json_csv_markdown_reports_and_missing_entry_handling(self) -> None:
        summary = {
            "generated_at": "2027-01-02T00:00:00",
            "mode": "efficiency",
            "hardware": {"device_requested": "cpu", "torch_version": "test", "torchvision_version": "test", "dtype": "torch.float32"},
            "config": {"rounds": 2, "epochs": 1, "batch_size": 4, "max_batches": None, "lr": 1e-4, "mu": 0.01, "pos_weight": 2.06, "seed": 42},
            "dataset_stats": None,
            "variants": [
                {
                    "variant": "vit_b_16",
                    "status": "ok",
                    "error": None,
                    "footprint": {"total_params": 1000, "trainable_params": 1000, "raw_state_dict_bytes": 4000, "raw_state_dict_mib": 0.0038, "serialized_checkpoint_bytes": 4500, "serialized_checkpoint_mib": 0.0043},
                    "communication": {"combined_bytes_per_round": 24000, "combined_mib_per_round": 0.0229, "total_mib_over_rounds": 0.0458},
                    "efficiency": {
                        "batch_forward": {"median_ms": 10.0, "std_ms": 0.5},
                        "single_sample_inference": {"median_ms": 5.0, "std_ms": 0.2},
                        "attention_single_sample_inference": {"median_ms": 6.0, "std_ms": 0.2},
                        "batch_train_step": {"median_ms": 20.0, "std_ms": 1.0},
                        "batch_inference_throughput_samples_per_sec": 400.0,
                        "peak_cuda_mem_inference_mib": None,
                        "peak_cuda_mem_training_mib": None,
                    },
                },
                {
                    "variant": "vit_failed",
                    "status": "oom",
                    "error": "CUDA OutOfMemoryError: simulated",
                },
            ],
        }
        attach_relative_reductions(summary["variants"])
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = write_reports(summary, tmpdir)
            plots = generate_plots(summary, os.path.join(tmpdir, "plots"))

            with open(paths["json"], "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(len(loaded["variants"]), 2)
            self.assertEqual(loaded["variants"][1]["status"], "oom")

            with open(paths["csv"], "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["status"], "oom")
            self.assertEqual(rows[1]["total_params"], "")

            with open(paths["markdown"], "r", encoding="utf-8") as f:
                md = f.read()
            self.assertIn("Failed / Incomplete Variants", md)
            self.assertIn("vit_failed", md)
            self.assertGreaterEqual(len(plots), 4)

    def test_07_deterministic_seeding(self) -> None:
        seed_everything(123)
        a = torch.randn(5)
        seed_everything(123)
        b = torch.randn(5)
        self.assertTrue(torch.equal(a, b))

    def test_08_cli_smoke_efficiency_cpu_tiny(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = benchmark_main([
                "--mode", "efficiency",
                "--variants", "vit_t_16",
                "--data-dir", "nonexistent_dir_for_smoke",
                "--pos-weight", "2.062762",
                "--output-dir", tmpdir,
                "--device", "cpu",
                "--batch-size", "2",
                "--warmup-iters", "1",
                "--timing-iters", "1",
            ])
            self.assertEqual(rc, 0)
            out_dir = resolve_mode_output_dir(tmpdir, "efficiency", 42)
            json_path = os.path.join(out_dir, "benchmark_summary.json")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "benchmark_summary.csv")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "benchmark_summary.md")))
            with open(json_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["variants"][0]["status"], "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
