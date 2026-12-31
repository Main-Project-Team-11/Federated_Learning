"""
scripts/stage10_dataset_audit_trail.py
Stage 10 Complete Multi-Dataset Audit Trail Generator (100% Milestone).

Aggregates verified JSON reports across:
  - NIH ChestX-ray14 + CheXpert (2-parameter clinical schema: Age, Sex)
    from `stage5_dataset_statistics.json`, `stage6_split_report.json`,
    `client_partition_report.json`, and `stage8_non_iid_report.json`.
  - Optional MIMIC-CXR + MIMIC-IV (8-parameter clinical schema: Age, Sex + 6 vitals)
    from `--mimic-report` (e.g. `stage9_mimic_report.json`) and optional
    `--mimic-benchmark` (e.g. `benchmark_comparison.json`).

Writes both JSON and Markdown audit reports:
  - `<output_dir>/stage10_audit_trail.json`
  - `<output_dir>/stage10_audit_trail.md`
"""
import argparse
import datetime
import json
import os
import pathlib
import sys
from typing import Any


_DEFAULT_DATA_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "data_prep")


def _load_json(path: str | None) -> dict[str, Any] | None:
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_audit_trail(
    data_dir: str = _DEFAULT_DATA_DIR,
    mimic_report_path: str | None = None,
    mimic_benchmark_path: str | None = None,
) -> dict[str, Any]:
    """Build a structured multi-dataset audit trail dictionary from real report files."""
    stage5 = _load_json(os.path.join(data_dir, "stage5_dataset_statistics.json"))
    stage6 = _load_json(os.path.join(data_dir, "stage6_split_report.json"))
    stage7 = _load_json(os.path.join(data_dir, "client_partition_report.json"))
    stage8 = _load_json(os.path.join(data_dir, "stage8_non_iid_report.json"))

    if mimic_report_path is None:
        candidate = os.path.join(data_dir, "stage9_mimic_report.json")
        if os.path.isfile(candidate):
            mimic_report_path = candidate
    stage9 = _load_json(mimic_report_path)
    mimic_benchmark = _load_json(mimic_benchmark_path)

    audit: dict[str, Any] = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "cohorts": {
            "nih_chexpert_2param": None,
            "mimic_8param": None,
        },
        "total_clean_records_across_available_cohorts": 0,
        "total_unique_patients_across_available_cohorts": 0,
    }

    if stage5 or stage6 or stage7 or stage8:
        nih_chexpert: dict[str, Any] = {
            "clinical_features": ["age", "sex"],
            "overall": stage5.get("overall") if stage5 else None,
            "class_distribution": stage5.get("class_distribution") if stage5 else None,
            "source_breakdown": stage5.get("source_breakdown") if stage5 else None,
            "demographics": stage5.get("demographics") if stage5 else None,
            "splits_70_15_15": stage6.get("partitions") if stage6 else None,
            "split_leakage_check": stage6.get("leakage_verification") if stage6 else None,
            "iid_clients": stage7.get("clients") if stage7 else None,
            "iid_overlap_check": stage7.get("overlap_check") if stage7 else None,
            "non_iid_dirichlet": stage8 if stage8 else None,
        }
        audit["cohorts"]["nih_chexpert_2param"] = nih_chexpert
        if stage5 and "overall" in stage5:
            audit["total_clean_records_across_available_cohorts"] += int(stage5["overall"].get("total_valid_records", 0))
            audit["total_unique_patients_across_available_cohorts"] += int(stage5["overall"].get("total_unique_patients", 0))

    if stage9:
        mimic_entry: dict[str, Any] = {
            "clinical_features": stage9.get(
                "clinical_features",
                ["age", "sex", "spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"],
            ),
            "total_records": stage9.get("total_records"),
            "unique_patients": stage9.get("unique_patients"),
            "train_samples": stage9.get("train_samples"),
            "val_samples": stage9.get("val_samples"),
            "test_samples": stage9.get("test_samples"),
            "zero_leakage_verified": stage9.get("zero_leakage_verified"),
            "image_discovery": stage9.get("image_discovery"),
            "iid_summary": stage9.get("iid_summary"),
            "non_iid_summary": stage9.get("non_iid_summary"),
            "benchmark_comparison": mimic_benchmark,
        }
        audit["cohorts"]["mimic_8param"] = mimic_entry
        audit["total_clean_records_across_available_cohorts"] += int(stage9.get("total_records") or 0)
        audit["total_unique_patients_across_available_cohorts"] += int(stage9.get("unique_patients") or 0)

    return audit


def render_audit_markdown(audit: dict[str, Any]) -> str:
    """Render the multi-dataset audit trail as GitHub-Flavored Markdown."""
    lines = [
        "# FedMed Multi-Dataset Audit Trail (100% Milestone)",
        "",
        f"*Generated:* `{audit['generated_at']}`",
        "",
        "## Combined Summary (Available Local Reports)",
        "",
        f"- **Total clean records:** `{audit['total_clean_records_across_available_cohorts']:,}`",
        f"- **Total unique patients:** `{audit['total_unique_patients_across_available_cohorts']:,}`",
        "",
        "---",
        "",
    ]

    nc = audit["cohorts"].get("nih_chexpert_2param")
    if nc:
        lines.append("## 1. NIH ChestX-ray14 + CheXpert Cohort (2 Clinical Parameters: `age`, `sex`)")
        lines.append("")
        if nc.get("overall"):
            ov = nc["overall"]
            lines.append(
                f"- Raw records: **{ov['total_raw_records']:,}** | Clean model-ready: "
                f"**{ov['total_valid_records']:,}** | Excluded: **{ov['total_excluded_records']:,}** | "
                f"Unique patients: **{ov['total_unique_patients']:,}**"
            )
        if nc.get("class_distribution"):
            cd = nc["class_distribution"]
            lines.append(
                f"- Pneumonia: **{cd['pneumonia_count']:,}** ({cd['pneumonia_pct']}%) | "
                f"Non-Pneumonia: **{cd['non_pneumonia_count']:,}** ({cd['non_pneumonia_pct']}%) | "
                f"Imbalance ratio: **{cd['imbalance_ratio']}:1**"
            )
        lines.append("")

        if nc.get("source_breakdown"):
            lines.append("### Source Breakdown")
            lines.append("| Source | Records | Unique Patients | Pneumonia | Pneumonia % | Mean Age |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for src_name, info in nc["source_breakdown"].items():
                lines.append(
                    f"| {src_name} | {info['total_records']:,} | {info['unique_patients']:,} | "
                    f"{info['pneumonia_count']:,} | {info['pneumonia_pct']}% | {info['age_mean']} |"
                )
            lines.append("")

        if nc.get("splits_70_15_15"):
            lines.append("### Patient-Level Splits (70 / 15 / 15)")
            lines.append("| Split | Samples | % | Unique Patients | Pneumonia | Pneumonia % |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for sp in nc["splits_70_15_15"].values():
                lines.append(
                    f"| {sp['name']} | {sp['sample_count']:,} | {sp['sample_pct']}% | "
                    f"{sp['unique_patients']:,} | {sp['pneumonia_count']:,} | {sp['pneumonia_pct']}% |"
                )
            if nc.get("split_leakage_check"):
                lines.append(f"\n- **Leakage check:** `{nc['split_leakage_check']['status']}`")
            lines.append("")

        if nc.get("iid_clients"):
            lines.append("### IID Hospital Clients (Stage 7)")
            lines.append("| Client | Samples | Unique Patients | Pneumonia | Pneumonia % |")
            lines.append("|---|---:|---:|---:|---:|")
            for c in nc["iid_clients"]:
                lines.append(
                    f"| {c['client_id']} | {c['sample_count']:,} | {c['unique_patients']:,} | "
                    f"{c['pneumonia_count']:,} | {c['pneumonia_pct']}% |"
                )
            if nc.get("iid_overlap_check"):
                lines.append(f"\n- **Overlap check:** `{nc['iid_overlap_check']['status']}`")
            lines.append("")

        if nc.get("non_iid_dirichlet"):
            nd = nc["non_iid_dirichlet"]
            lines.append(f"### Non-IID Dirichlet Hospital Clients (Stage 8, alpha={nd.get('alpha')}, seed={nd.get('seed')})")
            lines.append("| Client | Samples | Unique Patients | Positive | Negative | Pneumonia % |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for cname, cinfo in nd.get("clients", {}).items():
                lines.append(
                    f"| {cname} | {cinfo['total_samples']:,} | {cinfo['unique_patients']:,} | "
                    f"{cinfo['positive_samples']:,} | {cinfo['negative_samples']:,} | "
                    f"{cinfo['pneumonia_prevalence_pct']}% |"
                )
            lines.append(f"\n- **Zero patient overlap verified:** `{nd.get('zero_patient_overlap_verified')}`")
            lines.append("")
    else:
        lines.append("_No NIH/CheXpert reports found in data_dir._\n")

    lines.append("---")
    lines.append("")
    mm = audit["cohorts"].get("mimic_8param")
    if mm:
        lines.append("## 2. MIMIC-CXR + MIMIC-IV Cohort (8 Clinical Parameters)")
        lines.append("")
        lines.append(f"- **Features:** `{', '.join(mm['clinical_features'])}`")
        lines.append(
            f"- **Records:** `{mm['total_records']:,}` | **Unique patients:** `{mm['unique_patients']:,}` | "
            f"**Train:** `{mm['train_samples']:,}` | **Val:** `{mm['val_samples']:,}` | "
            f"**Test:** `{mm['test_samples']:,}`"
        )
        lines.append(f"- **Zero leakage verified:** `{mm['zero_leakage_verified']}`")
        lines.append("")
        if mm.get("iid_summary"):
            lines.append("### MIMIC IID Hospital Clients")
            lines.append("| Client | Samples | Unique Patients | Positive | Negative | Pneumonia % |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for cname, cinfo in mm["iid_summary"].items():
                lines.append(
                    f"| {cname} | {cinfo['total_samples']:,} | {cinfo['unique_patients']:,} | "
                    f"{cinfo['positive_samples']:,} | {cinfo['negative_samples']:,} | "
                    f"{cinfo['pneumonia_prevalence_pct']}% |"
                )
            lines.append("")
        if mm.get("non_iid_summary"):
            lines.append("### MIMIC Non-IID Hospital Clients")
            lines.append("| Client | Samples | Unique Patients | Positive | Negative | Pneumonia % |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for cname, cinfo in mm["non_iid_summary"].items():
                lines.append(
                    f"| {cname} | {cinfo['total_samples']:,} | {cinfo['unique_patients']:,} | "
                    f"{cinfo['positive_samples']:,} | {cinfo['negative_samples']:,} | "
                    f"{cinfo['pneumonia_prevalence_pct']}% |"
                )
            lines.append("")
        if mm.get("benchmark_comparison"):
            bc = mm["benchmark_comparison"]
            lines.append("### MIMIC Benchmark Comparison")
            lines.append("| Model | Accuracy | ROC-AUC | Sensitivity | Specificity | F1 | Loss |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for label in ("centralized", "federated"):
                if label in bc:
                    m = bc[label]
                    lines.append(
                        f"| {label.title()} | {m['accuracy']:.4f} | {m['roc_auc']:.4f} | "
                        f"{m['sensitivity']:.4f} | {m['specificity']:.4f} | {m['f1']:.4f} | {m['loss']:.4f} |"
                    )
            lines.append("")
    else:
        lines.append("## 2. MIMIC-CXR + MIMIC-IV Cohort (8 Clinical Parameters)")
        lines.append("")
        lines.append(
            "_No local `stage9_mimic_report.json` was provided; re-run with "
            "`--mimic-report <path/to/stage9_mimic_report.json>` to include MIMIC metrics "
            "from Google Drive._"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_audit_trail(
    data_dir: str = _DEFAULT_DATA_DIR,
    output_dir: str | None = None,
    mimic_report_path: str | None = None,
    mimic_benchmark_path: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Build and write both JSON and Markdown Stage 10 audit trail reports."""
    out_dir = output_dir or data_dir
    os.makedirs(out_dir, exist_ok=True)
    audit = build_audit_trail(
        data_dir=data_dir,
        mimic_report_path=mimic_report_path,
        mimic_benchmark_path=mimic_benchmark_path,
    )
    json_path = os.path.join(out_dir, "stage10_audit_trail.json")
    md_path = os.path.join(out_dir, "stage10_audit_trail.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_audit_markdown(audit))
    return json_path, md_path, audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 10: Generate Multi-Dataset Audit Trail")
    parser.add_argument("--data-dir", default=_DEFAULT_DATA_DIR, help="Directory containing Stage 5-8 JSON reports")
    parser.add_argument("--output-dir", default=None, help="Output directory (defaults to --data-dir)")
    parser.add_argument("--mimic-report", default=None, help="Optional path to stage9_mimic_report.json")
    parser.add_argument("--mimic-benchmark", default=None, help="Optional path to benchmark_comparison.json")
    args = parser.parse_args()

    json_path, md_path, audit = generate_audit_trail(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        mimic_report_path=args.mimic_report,
        mimic_benchmark_path=args.mimic_benchmark,
    )
    print("=" * 60)
    print("STAGE 10: MULTI-DATASET AUDIT TRAIL GENERATED")
    print("=" * 60)
    print(f"Total clean records:   {audit['total_clean_records_across_available_cohorts']:,}")
    print(f"Total unique patients: {audit['total_unique_patients_across_available_cohorts']:,}")
    print(f"JSON report: {json_path}")
    print(f"MD report:   {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

