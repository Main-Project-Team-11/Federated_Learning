"""
app.py
FedMed Streamlit Monitoring & Clinical Platform — Member 4 (Benito) Deliverable.

Wired to real upstream FedMed artifacts on `main`:
  - Federated logs:  federated_training_log.json, federated_log_mimic.json,
                     outputs/fedavg_non_iid/federated_training_log.json,
                     outputs/fedprox_non_iid/federated_training_log.json
  - Centralized log: centralized_training_log.json, centralized_log_mimic.json
  - Benchmarks:      benchmark_comparison.json,
                     outputs/fedavg_vs_fedprox_comparison.json
  - Weight stats:    <weights_dir>/round_*/client_*_stats.json
  - SQLite registry: fedmed_registry.db (via data/database.py, read-only guard)
"""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from data.database import (
    DEFAULT_DB_PATH,
    get_active_checkpoint,
    get_client_metrics,
    get_rounds_history,
    list_checkpoints,
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION & PATHS
# --------------------------------------------------

st.set_page_config(
    page_title="FedMed Platform",
    page_icon="🏥",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("FEDMED_DB_PATH", str(DEFAULT_DB_PATH)))

FED_LOG_CANDIDATES = [
    ("FedAvg / Default Log (federated_training_log.json)", BASE_DIR / "federated_training_log.json"),
    ("MIMIC 8-Param Federated Log (federated_log_mimic.json)", BASE_DIR / "federated_log_mimic.json"),
    ("FedAvg Non-IID (outputs/fedavg_non_iid)", BASE_DIR / "outputs" / "fedavg_non_iid" / "federated_training_log.json"),
    ("FedProx Non-IID (outputs/fedprox_non_iid)", BASE_DIR / "outputs" / "fedprox_non_iid" / "federated_training_log.json"),
]

CENT_LOG_CANDIDATES = [
    BASE_DIR / "centralized_training_log.json",
    BASE_DIR / "centralized_log_mimic.json",
]

BENCHMARK_FILE = BASE_DIR / "benchmark_comparison.json"
ALGO_COMPARISON_FILE = BASE_DIR / "outputs" / "fedavg_vs_fedprox_comparison.json"
ALGO_COMPARISON_PLOT = BASE_DIR / "outputs" / "fedavg_vs_fedprox_comparison.png"
CENT_COMPARISON_PLOT = BASE_DIR / "fedmed_30pct_comparison.png"


# --------------------------------------------------
# 2. DATA LOADING HELPERS
# --------------------------------------------------

def load_json(file_path: Path):
    """Load JSON data safely, returning None if missing or unreadable."""
    if not file_path.exists():
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        st.error(f"Could not read {file_path.name}: {error}")
        return None


def find_existing_fed_logs() -> list[tuple[str, Path]]:
    """Return available federated training log files."""
    return [(label, path) for label, path in FED_LOG_CANDIDATES if path.exists()]


def get_centralized_log() -> tuple[Path | None, dict | None]:
    """Return the first available centralized training log."""
    for path in CENT_LOG_CANDIDATES:
        if path.exists():
            return path, load_json(path)
    return None, None


def load_weight_client_stats(log_path: Path) -> dict[int, dict]:
    """Load latest per-client stats (samples_trained, local loss) from sibling weights/ dir."""
    weights_dir = log_path.parent / "weights"
    if not weights_dir.exists():
        return {}

    round_dirs = sorted(
        (d for d in weights_dir.iterdir() if d.is_dir() and d.name.startswith("round_")),
        key=lambda d: int(d.name.split("_", 1)[1]) if d.name.split("_", 1)[1].isdigit() else -1,
    )
    if not round_dirs:
        return {}

    latest_stats: dict[int, dict] = {}
    for round_dir in round_dirs:
        for stats_file in sorted(round_dir.glob("client_*_stats.json")):
            data = load_json(stats_file)
            if isinstance(data, dict) and "client_id" in data:
                latest_stats[int(data["client_id"])] = data
    return latest_stats


def load_db_snapshot():
    """Read SQLite registry tables only if the DB file already exists."""
    if not DB_PATH.exists():
        return None, None, None, None
    try:
        rounds_rows = get_rounds_history(str(DB_PATH))
        client_rows = get_client_metrics(str(DB_PATH))
        checkpoints = list_checkpoints(str(DB_PATH))
        active_ckpt = get_active_checkpoint(str(DB_PATH))
        return rounds_rows, client_rows, checkpoints, active_ckpt
    except Exception as error:
        st.error(f"Could not read SQLite registry ({DB_PATH.name}): {error}")
        return None, None, None, None


def build_client_loss_df(log: dict) -> pd.DataFrame | None:
    """Build a long/wide DataFrame of per-client training losses across rounds."""
    rounds = log.get("rounds", [])
    round_losses = log.get("client_train_losses", [])
    participating = log.get("participating_clients", [])

    if not rounds or not round_losses or len(rounds) != len(round_losses):
        return None

    rows = []
    for idx, (rnd, losses) in enumerate(zip(rounds, round_losses)):
        if not isinstance(losses, list):
            continue
        if participating and idx < len(participating) and len(participating[idx]) == len(losses):
            client_ids = participating[idx]
        else:
            client_ids = list(range(1, len(losses) + 1))

        row = {"Round": rnd}
        for cid, loss_val in zip(client_ids, losses):
            row[f"Hospital {cid}"] = loss_val
        rows.append(row)

    return pd.DataFrame(rows) if rows else None


def extract_latest_clients(log: dict, log_path: Path | None = None) -> dict[str, dict]:
    """Normalize client status details from new run_simulation logs, weight stats, or legacy logs."""
    clients_field = log.get("clients")
    if isinstance(clients_field, dict) and clients_field:
        return clients_field
    if isinstance(clients_field, list) and clients_field:
        return {
            f"Hospital {i + 1}": c for i, c in enumerate(clients_field) if isinstance(c, dict)
        }

    latest: dict[str, dict] = {}
    weight_stats = load_weight_client_stats(log_path) if log_path is not None else {}
    rounds = log.get("rounds", [])
    round_losses = log.get("client_train_losses", [])
    participating = log.get("participating_clients", [])

    if rounds and round_losses and len(rounds) == len(round_losses):
        last_losses = round_losses[-1]
        last_clients = (
            participating[-1]
            if participating and len(participating) == len(round_losses)
            else list(range(1, len(last_losses) + 1))
        )
        for cid, loss_val in zip(last_clients, last_losses):
            ws = weight_stats.get(int(cid), {})
            latest[f"Hospital {cid}"] = {
                "status": "Active",
                "sample_count": ws.get("samples_trained", "N/A"),
                "local_loss": loss_val,
                "last_round": rounds[-1],
            }
        # Include any non-participating clients seen in earlier weight stats
        for cid, ws in sorted(weight_stats.items()):
            key = f"Hospital {cid}"
            if key not in latest:
                latest[key] = {
                    "status": "Idle (last round)",
                    "sample_count": ws.get("samples_trained", "N/A"),
                    "local_loss": ws.get("final_local_loss"),
                    "last_round": ws.get("round", "N/A"),
                }
    elif weight_stats:
        for cid, ws in sorted(weight_stats.items()):
            latest[f"Hospital {cid}"] = {
                "status": "Recorded",
                "sample_count": ws.get("samples_trained", "N/A"),
                "local_loss": ws.get("final_local_loss"),
                "last_round": ws.get("round", "N/A"),
            }

    return latest


def fmt_metric(val, pct: bool = False) -> str:
    """Format numeric metric safely."""
    if val is None or not isinstance(val, (int, float)):
        return "N/A"
    return f"{val:.2%}" if pct else f"{val:.4f}"


# --------------------------------------------------
# 3. LOAD SQLITE SNAPSHOT & HEADER
# --------------------------------------------------

db_rounds, db_clients, db_checkpoints, db_active_ckpt = load_db_snapshot()

st.title("🏥 FedMed")
st.caption("Privacy-Preserving Federated Healthcare Platform")

st.divider()


# --------------------------------------------------
# 4. NAVIGATION TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "📊 Server Monitoring",
    "🩺 Hospital Clinical Portal",
    "🗄️ Model Registry",
])


# ==================================================
# TAB 1: SERVER MONITORING DASHBOARD
# ==================================================

with tab1:
    st.header("Federated Training & Round Convergence")
    st.write(
        "Monitor federated learning progress across participating hospital clients "
        "using real training logs and the SQLite experiment registry."
    )

    available_logs = find_existing_fed_logs()
    source_options = [label for label, _ in available_logs]
    if db_rounds:
        source_options.append(f"SQLite Registry ({DB_PATH.name})")

    selected_log_path: Path | None = None
    log: dict | None = None
    client_details: dict[str, dict] = {}
    client_loss_df: pd.DataFrame | None = None

    if source_options:
        chosen_source = st.selectbox("Data Source", source_options)

        if chosen_source.startswith("SQLite Registry"):
            rounds_df = pd.DataFrame(db_rounds)
            rounds = rounds_df["round_number"].tolist()
            losses = rounds_df["global_loss"].tolist()
            accuracy = rounds_df["global_accuracy"].tolist()
            agg_method = str(rounds_df["aggregation_method"].iloc[-1])
            dist_type = str(rounds_df["distribution_type"].iloc[-1])
            log = {
                "rounds": rounds,
                "global_val_loss": losses,
                "global_val_accuracy": accuracy,
                "config": {"algorithm": agg_method, "distribution": dist_type},
            }
            if db_clients:
                cdf = pd.DataFrame(db_clients)
                pivoted = (
                    cdf.pivot_table(
                        index="round_number",
                        columns="client_id",
                        values="local_loss",
                        aggfunc="last",
                    )
                    .reset_index()
                    .rename(columns={"round_number": "Round"})
                )
                pivoted.columns = [
                    "Round" if c == "Round" else f"Hospital {c}" for c in pivoted.columns
                ]
                client_loss_df = pivoted

                latest_per_client = cdf.sort_values("round_number").groupby("client_id").last()
                for cid, row in latest_per_client.iterrows():
                    client_details[f"Hospital {cid}"] = {
                        "status": "Active",
                        "sample_count": int(row["sample_count"]),
                        "local_loss": float(row["local_loss"]),
                        "last_round": int(row["round_number"]),
                    }
        else:
            selected_log_path = dict(available_logs)[chosen_source]
            log = load_json(selected_log_path)
            if isinstance(log, dict):
                client_details = extract_latest_clients(log, selected_log_path)
                client_loss_df = build_client_loss_df(log)

    if isinstance(log, dict):
        rounds = log.get("rounds", [])
        accuracy = log.get("global_val_accuracy", [])
        # Compatible with run_simulation.py ("global_val_loss") and legacy ("global_loss")
        global_loss = log.get("global_val_loss") or log.get("global_loss") or []
        config = log.get("config", {}) if isinstance(log.get("config"), dict) else {}

        # Summary KPI row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Completed Rounds", len(rounds))
        col2.metric(
            "Global Validation Accuracy",
            f"{accuracy[-1]:.2%}" if accuracy else "N/A",
        )
        col3.metric(
            "Hospital Clients",
            len(client_details) if client_details else "N/A",
        )
        col4.metric(
            "Algorithm / Data",
            f"{config.get('algorithm', 'FedAvg').upper()} ({config.get('distribution', 'IID')})",
        )

        # Optional run metadata strip
        if config:
            meta_parts = []
            if config.get("fusion_type"):
                meta_parts.append(f"Fusion: `{config['fusion_type']}`")
            if config.get("vit_variant"):
                meta_parts.append(f"Backbone: `{config['vit_variant']}`")
            if config.get("num_clinical_features") is not None:
                meta_parts.append(f"Clinical Features: `{config['num_clinical_features']}`")
            if config.get("mu"):
                meta_parts.append(f"FedProx μ: `{config['mu']}`")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

        st.divider()

        # Training progress curves (+ centralized overlay if available)
        cent_path, cent_log = get_centralized_log()
        st.subheader("📈 Training Progress")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.write("Validation Accuracy")
            if rounds and accuracy and len(rounds) == len(accuracy):
                acc_series = pd.DataFrame({"Round": rounds, "Federated": accuracy}).set_index("Round")
                if (
                    isinstance(cent_log, dict)
                    and cent_log.get("epochs")
                    and cent_log.get("val_accuracy")
                    and len(cent_log["epochs"]) == len(cent_log["val_accuracy"])
                ):
                    cent_df = pd.DataFrame({
                        "Round": cent_log["epochs"],
                        "Centralized": cent_log["val_accuracy"],
                    }).set_index("Round")
                    acc_series = acc_series.join(cent_df, how="outer")
                st.line_chart(acc_series)
            else:
                st.info("Validation accuracy data is unavailable.")

        with chart_col2:
            st.write("Validation Loss")
            if rounds and global_loss and len(rounds) == len(global_loss):
                loss_series = pd.DataFrame({"Round": rounds, "Federated": global_loss}).set_index("Round")
                if (
                    isinstance(cent_log, dict)
                    and cent_log.get("epochs")
                    and cent_log.get("val_loss")
                    and len(cent_log["epochs"]) == len(cent_log["val_loss"])
                ):
                    cent_df = pd.DataFrame({
                        "Round": cent_log["epochs"],
                        "Centralized": cent_log["val_loss"],
                    }).set_index("Round")
                    loss_series = loss_series.join(cent_df, how="outer")
                st.line_chart(loss_series)
            else:
                st.info("Global validation loss data is not available in the training log.")

        if cent_path is not None:
            st.caption(f"Centralized overlay loaded from `{cent_path.name}`.")

        # Optional per-round clinical metrics
        clinical_keys = [
            ("ROC-AUC", "global_val_roc_auc"),
            ("Sensitivity", "global_val_sensitivity"),
            ("Specificity", "global_val_specificity"),
            ("F1-Score", "global_val_f1"),
        ]
        present_clinical = {
            label: log[key]
            for label, key in clinical_keys
            if isinstance(log.get(key), list) and len(log[key]) == len(rounds) and rounds
        }
        if present_clinical:
            st.subheader("🧪 Per-Round Clinical Validation Metrics")
            clin_df = pd.DataFrame({"Round": rounds, **present_clinical}).set_index("Round")
            st.line_chart(clin_df)

        st.divider()

        # Hospital client status matrix
        st.subheader("🏥 Hospital Client Status")
        if client_details:
            columns = st.columns(len(client_details))
            for column, (name, client) in zip(columns, client_details.items()):
                with column:
                    st.markdown(f"**{name}**")
                    st.metric("Status", client.get("status", "Unknown"))
                    sample_count = client.get("sample_count", "N/A")
                    sample_str = f"{sample_count:,}" if isinstance(sample_count, int) else str(sample_count)
                    st.write(f"Samples: {sample_str}")
                    local_loss = client.get("local_loss")
                    st.write(f"Local Loss: {fmt_metric(local_loss)}")
                    if "last_round" in client:
                        st.caption(f"Last updated: Round {client['last_round']}")
        else:
            st.info("Hospital client information has not been recorded in this source yet.")

        if client_loss_df is not None and not client_loss_df.empty:
            st.write("Per-Client Local Training Loss")
            st.line_chart(client_loss_df.set_index("Round"))

    else:
        st.warning(
            "No training logs or populated SQLite registry found. "
            "Run the federated simulation (`python -m federated.run_simulation`) "
            "or place the MIMIC JSON logs / `fedmed_registry.db` in the project root."
        )
        st.caption(
            "Checked paths: "
            + ", ".join(p.relative_to(BASE_DIR).as_posix() for _, p in FED_LOG_CANDIDATES)
            + f", {DB_PATH.name}"
        )


# ==================================================
# TAB 2: HOSPITAL CLINICAL PORTAL
# ==================================================

with tab2:
    st.header("🩺 Hospital Clinical Portal")
    st.write(
        "Clinical interface for chest X-ray analysis and pneumonia prediction."
    )
    st.info(
        "Prediction engine and Grad-CAM overlay integration are scheduled "
        "for the 75%–100% milestones. No clinical predictions are generated at this stage."
    )

    uploaded_file = st.file_uploader(
        "Upload Chest X-ray",
        type=["png", "jpg", "jpeg"],
        key="cxr_upload",
    )

    col1, col2 = st.columns(2)
    with col1:
        patient_age = st.number_input("Patient Age", min_value=1, max_value=105, value=25)
    with col2:
        patient_sex = st.selectbox("Patient Sex", ["Male", "Female"])

    if uploaded_file is not None:
        st.subheader("Uploaded Radiograph")
        st.image(
            uploaded_file,
            caption=f"Patient Chest X-ray (Age {patient_age}, {patient_sex})",
            use_container_width=True,
        )
        st.warning(
            "Inference is not connected. "
            "Please do not interpret this upload as a diagnosis."
        )


# ==================================================
# TAB 3: MODEL REGISTRY & BENCHMARKS
# ==================================================

with tab3:
    st.header("🗄️ Model Registry & Benchmarks")
    st.write(
        "Overview of the active multimodal architecture, versioned checkpoints, "
        "and benchmark comparisons."
    )

    st.subheader("Model Architecture")
    model_info = pd.DataFrame({
        "Property": [
            "Model Architecture",
            "Image Encoder",
            "Clinical Encoder",
            "Multimodal Fusion",
            "Clinical Schema",
            "FL Algorithms",
            "Inference Status",
        ],
        "Details": [
            "MultimodalNet",
            "Vision Transformer (ViT-B/16 default)",
            "MLP (2-param NIH/CheXpert or 8-param MIMIC)",
            "TransformerEncoder fusion (with concat option)",
            "Auto-detected (Age + Sex, or + 6 ICU vitals)",
            "FedAvg (30% IID) & FedProx (50% Non-IID)",
            "Pending integration (75%–100% milestone)",
        ],
    })
    st.table(model_info)

    # SQLite Model Registry Table
    st.divider()
    st.subheader("🗃️ Registered Checkpoints (SQLite)")
    if db_active_ckpt is not None:
        st.success(
            f"Active Model: **{db_active_ckpt.get('version_id')}** · "
            f"{db_active_ckpt.get('aggregation_method')} ({db_active_ckpt.get('distribution_type')}) · "
            f"ROC-AUC: {fmt_metric(db_active_ckpt.get('test_roc_auc'))}"
        )
    if db_checkpoints:
        ckpt_df = pd.DataFrame(db_checkpoints)
        display_cols = [
            c for c in [
                "version_id",
                "round_number",
                "aggregation_method",
                "distribution_type",
                "test_accuracy",
                "test_roc_auc",
                "test_sensitivity",
                "test_specificity",
                "is_active",
                "checkpoint_path",
            ]
            if c in ckpt_df.columns
        ]
        st.dataframe(ckpt_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info(
            f"No checkpoints found in `{DB_PATH.name}`. "
            "Register models using `data/database.py` (`register_checkpoint`)."
        )

    # Centralized vs Federated Benchmark
    st.divider()
    st.subheader("📊 Centralized vs. Federated Benchmark")
    benchmark = load_json(BENCHMARK_FILE)
    if isinstance(benchmark, dict) and "centralized" in benchmark and "federated" in benchmark:
        cent = benchmark["centralized"]
        fed = benchmark["federated"]
        metric_specs = [
            ("Accuracy", "accuracy", True),
            ("ROC-AUC", "roc_auc", False),
            ("Sensitivity (Recall)", "sensitivity", True),
            ("Specificity", "specificity", True),
            ("Precision", "precision", True),
            ("F1-Score", "f1", False),
            ("Test BCE Loss", "loss", False),
        ]
        rows = []
        for label, key, is_pct in metric_specs:
            cv = cent.get(key)
            fv = fed.get(key)
            if isinstance(cv, (int, float)) and isinstance(fv, (int, float)):
                delta = f"{(fv - cv) * 100:+.2f} pp" if is_pct else f"{fv - cv:+.4f}"
            else:
                delta = "N/A"
            rows.append({
                "Metric": label,
                "Centralized": fmt_metric(cv, is_pct),
                "Federated": fmt_metric(fv, is_pct),
                "Delta (FL - Cent)": delta,
            })
        st.table(pd.DataFrame(rows))
        if CENT_COMPARISON_PLOT.exists():
            st.image(str(CENT_COMPARISON_PLOT), caption="Centralized vs. Federated Convergence", use_container_width=True)
    elif benchmark is not None:
        st.json(benchmark)
    else:
        st.info(
            "Benchmark results are not available yet. "
            "Run `python train_centralized.py` (or place `benchmark_comparison.json` in the project root)."
        )

    # FedAvg vs FedProx Non-IID Comparison
    st.divider()
    st.subheader("⚖️ FedAvg vs. FedProx (Non-IID Comparison)")
    algo_comp = load_json(ALGO_COMPARISON_FILE)
    if isinstance(algo_comp, dict) and "fedavg" in algo_comp and "fedprox" in algo_comp:
        fa = algo_comp["fedavg"]
        fp = algo_comp["fedprox"]
        comp_rows = [
            ("Final Val Loss", fa.get("final_val_loss"), fp.get("final_val_loss"), False),
            ("Best Val Loss", fa.get("best_val_loss"), fp.get("best_val_loss"), False),
            ("Final Val Accuracy", fa.get("final_val_accuracy"), fp.get("final_val_accuracy"), True),
            ("Best Val Accuracy", fa.get("best_val_accuracy"), fp.get("best_val_accuracy"), True),
            ("Final Val ROC-AUC", fa.get("final_val_roc_auc"), fp.get("final_val_roc_auc"), False),
            ("Mean Round Loss Oscillation", fa.get("mean_round_loss_oscillation"), fp.get("mean_round_loss_oscillation"), False),
            ("Mean Client Drift (L2)", fa.get("mean_client_drift_l2"), fp.get("mean_client_drift_l2"), False),
            ("Mean Pairwise Divergence (L2)", fa.get("mean_pairwise_divergence_l2"), fp.get("mean_pairwise_divergence_l2"), False),
        ]
        st.table(pd.DataFrame([
            {
                "Metric": label,
                fa.get("algorithm", "FedAvg"): fmt_metric(v_avg, is_pct),
                fp.get("algorithm", "FedProx"): fmt_metric(v_prox, is_pct),
            }
            for label, v_avg, v_prox, is_pct in comp_rows
        ]))
        if ALGO_COMPARISON_PLOT.exists():
            st.image(str(ALGO_COMPARISON_PLOT), caption="FedAvg vs. FedProx on Non-IID Partitions", use_container_width=True)
    else:
        st.info(
            "FedAvg vs. FedProx comparison not found yet. "
            "Run `python -m federated.compare_algorithms` to generate `outputs/fedavg_vs_fedprox_comparison.json`."
        )


# --------------------------------------------------
# 5. APPLICATION FOOTER
# --------------------------------------------------

st.divider()
st.caption("FedMed | Federated Healthcare Research Platform")
