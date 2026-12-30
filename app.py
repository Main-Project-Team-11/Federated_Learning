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
import math
import os
from pathlib import Path

import altair as alt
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
    ("FedProx GPU Demo (outputs/gpu_demo)", BASE_DIR / "outputs" / "gpu_demo" / "federated_training_log.json"),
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


def load_weight_server_stats(log_path: Path) -> dict:
    """Load latest server_aggregated_stats.json from sibling weights/ dir."""
    weights_dir = log_path.parent / "weights"
    if not weights_dir.exists():
        return {}

    round_dirs = sorted(
        (d for d in weights_dir.iterdir() if d.is_dir() and d.name.startswith("round_")),
        key=lambda d: int(d.name.split("_", 1)[1]) if d.name.split("_", 1)[1].isdigit() else -1,
    )
    for round_dir in reversed(round_dirs):
        stats_file = round_dir / "server_aggregated_stats.json"
        if stats_file.exists():
            data = load_json(stats_file)
            if isinstance(data, dict):
                return data
    return {}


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
    server_stats = load_weight_server_stats(log_path) if log_path is not None else {}
    partition_counts = server_stats.get("client_sample_counts", [])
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
        partition_by_cid = {
            int(cid): int(cnt)
            for cid, cnt in zip(last_clients, partition_counts)
            if isinstance(cnt, (int, float))
        }
        for cid, loss_val in zip(last_clients, last_losses):
            ws = weight_stats.get(int(cid), {})
            processed = ws.get("samples_trained")
            partition = partition_by_cid.get(int(cid))
            latest[f"Hospital {cid}"] = {
                "status": "Active",
                "partition_samples": partition,
                "processed_samples": processed,
                "sample_count": processed if processed is not None else (partition if partition is not None else "N/A"),
                "local_loss": loss_val,
                "last_round": rounds[-1],
            }
        # Include any non-participating clients seen in earlier weight stats
        for cid, ws in sorted(weight_stats.items()):
            key = f"Hospital {cid}"
            if key not in latest:
                processed = ws.get("samples_trained")
                latest[key] = {
                    "status": "Idle (last round)",
                    "partition_samples": None,
                    "processed_samples": processed,
                    "sample_count": processed if processed is not None else "N/A",
                    "local_loss": ws.get("final_local_loss"),
                    "last_round": ws.get("round", "N/A"),
                }
    elif weight_stats:
        for cid, ws in sorted(weight_stats.items()):
            processed = ws.get("samples_trained")
            latest[f"Hospital {cid}"] = {
                "status": "Recorded",
                "partition_samples": None,
                "processed_samples": processed,
                "sample_count": processed if processed is not None else "N/A",
                "local_loss": ws.get("final_local_loss"),
                "last_round": ws.get("round", "N/A"),
            }

    return latest


def build_round_chart(
    wide_df: pd.DataFrame,
    y_title: str,
    is_pct: bool = False,
    y_domain: list[float] | None = None,
    height: int = 180,
) -> alt.Chart:
    """Build an Altair chart that renders clear markers for 1 round and lines+markers for >=2 rounds."""
    long_df = wide_df.melt(id_vars="Round", var_name="Series", value_name="Value").dropna(subset=["Value"])
    unique_rounds = sorted(long_df["Round"].unique().tolist())
    single_point = len(unique_rounds) <= 1

    x_scale = (
        alt.Scale(domain=[unique_rounds[0] - 0.5, unique_rounds[0] + 0.5])
        if len(unique_rounds) == 1
        else alt.Scale(nice=True)
    )
    y_scale = alt.Scale(domain=y_domain) if y_domain is not None else alt.Scale(zero=True)
    val_format = ".2%" if is_pct else ".4f"

    base = alt.Chart(long_df).encode(
        x=alt.X(
            "Round:Q",
            scale=x_scale,
            axis=alt.Axis(title="Communication Round", tickMinStep=1, format="d"),
        ),
        y=alt.Y(
            "Value:Q",
            scale=y_scale,
            axis=alt.Axis(title=y_title, format=".0%" if is_pct else ".2f"),
        ),
        color=alt.Color("Series:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[
            alt.Tooltip("Round:Q", title="Round", format="d"),
            alt.Tooltip("Series:N", title="Series"),
            alt.Tooltip("Value:Q", title=y_title, format=val_format),
        ],
    )

    if single_point:
        chart = base.mark_point(size=140, filled=True, opacity=0.95)
    else:
        chart = base.mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.5)

    return chart.properties(height=height, padding={"top": 6, "bottom": 2, "left": 4, "right": 4})


def _compute_l2_from_layers(layers: dict | None) -> float | None:
    """Compute exact full-model L2 norm from recorded per-layer L2 norms: sqrt(sum(l2^2))."""
    if not isinstance(layers, dict) or not layers:
        return None
    sq_sum = 0.0
    found = False
    for layer_info in layers.values():
        if isinstance(layer_info, dict) and isinstance(layer_info.get("l2_norm"), (int, float)):
            val = float(layer_info["l2_norm"])
            sq_sum += val * val
            found = True
    return math.sqrt(sq_sum) if found else None


def load_round_comm_data(
    log: dict,
    log_path: Path | None,
    selected_round: int,
) -> dict:
    """Gather broadcast, per-client, and aggregation metrics for a specific round."""
    rounds = log.get("rounds", [])
    idx = rounds.index(selected_round) if selected_round in rounds else 0

    participating = log.get("participating_clients", [])
    round_losses = log.get("client_train_losses", [])
    global_acc_list = log.get("global_val_accuracy", [])
    global_loss_list = log.get("global_val_loss") or log.get("global_loss") or []

    losses_at_round = (
        round_losses[idx]
        if idx < len(round_losses) and isinstance(round_losses[idx], list)
        else []
    )
    active_cids = (
        [int(c) for c in participating[idx]]
        if idx < len(participating) and isinstance(participating[idx], list)
        else list(range(1, len(losses_at_round) + 1))
    )
    if not active_cids:
        active_cids = [1, 2, 3]

    server_stats: dict = {}
    prev_server_stats: dict = {}
    client_stats_by_id: dict[int, dict] = {}
    weight_delta: dict = {}

    if log_path is not None:
        weights_dir = log_path.parent / "weights"
        round_dir = weights_dir / f"round_{selected_round}"
        if round_dir.exists():
            srv_file = round_dir / "server_aggregated_stats.json"
            if srv_file.exists():
                server_stats = load_json(srv_file) or {}
            delta_file = round_dir / "weight_delta.json"
            if delta_file.exists():
                weight_delta = load_json(delta_file) or {}
            for cid in (1, 2, 3):
                c_file = round_dir / f"client_{cid}_stats.json"
                if c_file.exists():
                    c_data = load_json(c_file)
                    if isinstance(c_data, dict):
                        client_stats_by_id[cid] = c_data

        if selected_round > 1:
            prev_srv_file = weights_dir / f"round_{selected_round - 1}" / "server_aggregated_stats.json"
            if prev_srv_file.exists():
                prev_server_stats = load_json(prev_srv_file) or {}

    partition_counts = server_stats.get("client_sample_counts", [])
    partition_by_cid = {
        int(cid): int(cnt)
        for cid, cnt in zip(active_cids, partition_counts)
        if isinstance(cnt, (int, float))
    }
    loss_by_cid = {
        int(cid): float(lv)
        for cid, lv in zip(active_cids, losses_at_round)
        if isinstance(lv, (int, float))
    }
    deltas_from_global = weight_delta.get("client_deltas_from_global", {})

    clients_info = {}
    for cid in (1, 2, 3):
        c_stat = client_stats_by_id.get(cid, {})
        c_delta = deltas_from_global.get(f"client_{cid}", {})
        participated = cid in active_cids
        clients_info[cid] = {
            "participated": participated,
            "status": "Active" if participated else "Not selected",
            "assigned_samples": partition_by_cid.get(cid),
            "processed_samples": c_stat.get("samples_trained"),
            "local_loss": loss_by_cid.get(cid, c_stat.get("final_local_loss")),
            "total_params": c_stat.get("total_params"),
            "uploaded_l2": _compute_l2_from_layers(c_stat.get("layers")),
            "drift_l2": c_delta.get("l2_norm_total"),
            "cosine_sim": c_delta.get("cosine_similarity_to_global"),
        }

    total_params = server_stats.get("total_params")
    if total_params is None:
        for c_stat in client_stats_by_id.values():
            if c_stat.get("total_params") is not None:
                total_params = c_stat["total_params"]
                break

    total_assigned = (
        sum(int(c) for c in partition_counts if isinstance(c, (int, float)))
        if partition_counts
        else None
    )

    return {
        "round": selected_round,
        "active_cids": active_cids,
        "total_params": total_params,
        "pre_broadcast_l2": _compute_l2_from_layers(prev_server_stats.get("layers")),
        "post_agg_l2": _compute_l2_from_layers(server_stats.get("layers")),
        "total_assigned_samples": total_assigned,
        "val_accuracy": global_acc_list[idx] if idx < len(global_acc_list) else None,
        "val_loss": global_loss_list[idx] if idx < len(global_loss_list) else None,
        "clients": clients_info,
    }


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
    st.subheader("Federated Training & Round Convergence")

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

        raw_algo = str(config.get("algorithm", "fedavg")).lower()
        algo_display = "FedProx" if raw_algo == "fedprox" else ("FedAvg" if raw_algo == "fedavg" else raw_algo.title())
        dist_display = str(config.get("distribution", "IID"))

        # Responsive KPI row (wraps cleanly, prevents truncation)
        with st.container(horizontal=True):
            st.metric("Completed Rounds", len(rounds), border=True)
            st.metric(
                "Validation Accuracy",
                f"{accuracy[-1]:.2%}" if accuracy else "N/A",
                border=True,
            )
            st.metric(
                "Validation Loss",
                fmt_metric(global_loss[-1]) if global_loss else "N/A",
                border=True,
            )
            st.metric(
                "Participating Clients",
                len(client_details) if client_details else "N/A",
                border=True,
            )
            st.metric(
                "Algorithm & Distribution",
                f"{algo_display} · {dist_display}",
                border=True,
            )

        # Compact Demonstration / Run Configuration card
        if config:
            cfg_items = []
            if config.get("rounds") is not None:
                r_n = int(config["rounds"])
                cfg_items.append(("Communication Rounds", f"{r_n} round" if r_n == 1 else f"{r_n} rounds"))
            if config.get("local_epochs") is not None:
                e_n = int(config["local_epochs"])
                cfg_items.append(("Local Epochs", f"{e_n} epoch" if e_n == 1 else f"{e_n} epochs"))
            if config.get("batch_size") is not None:
                cfg_items.append(("Batch Size", str(config["batch_size"])))
            if config.get("max_batches") is not None:
                cfg_items.append(("Max Batches / Client", f"{config['max_batches']} batches"))
            if raw_algo == "fedprox" and config.get("mu") is not None:
                cfg_items.append(("FedProx μ", str(config["mu"])))
            if config.get("device"):
                dev_str = str(config["device"]).upper()
                cfg_items.append(("Execution Device", "CUDA (GPU)" if "CUDA" in dev_str else dev_str))
            if config.get("vit_variant"):
                cfg_items.append(("Backbone", str(config["vit_variant"]).replace("vit_b_16", "ViT-B/16")))
            if config.get("fusion_type"):
                cfg_items.append(("Fusion", str(config["fusion_type"]).title()))
            if config.get("num_clinical_features") is not None:
                cfg_items.append(("Clinical Features", str(config["num_clinical_features"])))

            if cfg_items:
                with st.container(border=True):
                    st.markdown("**Run Configuration**")
                    st.caption(" · ".join(f"**{k}:** {v}" for k, v in cfg_items))

        # Training progress curves (+ centralized overlay if available)
        cent_path, cent_log = get_centralized_log()
        st.markdown("#### 📈 Training Progress")
        if len(rounds) < 2:
            st.info(
                "Single-round run: at least 2 communication rounds are needed for convergence trends."
            )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            with st.container(border=True):
                st.markdown("**Validation Accuracy**")
                if rounds and accuracy and len(rounds) == len(accuracy):
                    acc_df = pd.DataFrame({"Round": rounds, "Federated": accuracy})
                    if (
                        isinstance(cent_log, dict)
                        and cent_log.get("epochs")
                        and cent_log.get("val_accuracy")
                        and len(cent_log["epochs"]) == len(cent_log["val_accuracy"])
                    ):
                        cent_df = pd.DataFrame({
                            "Round": cent_log["epochs"],
                            "Centralized": cent_log["val_accuracy"],
                        })
                        acc_df = acc_df.merge(cent_df, on="Round", how="outer")
                    st.altair_chart(
                        build_round_chart(acc_df, y_title="Accuracy", is_pct=True, y_domain=[0.0, 1.0]),
                        width="stretch",
                    )
                else:
                    st.info("Validation accuracy data is unavailable.")

        with chart_col2:
            with st.container(border=True):
                st.markdown("**Validation Loss**")
                if rounds and global_loss and len(rounds) == len(global_loss):
                    loss_df = pd.DataFrame({"Round": rounds, "Federated": global_loss})
                    if (
                        isinstance(cent_log, dict)
                        and cent_log.get("epochs")
                        and cent_log.get("val_loss")
                        and len(cent_log["epochs"]) == len(cent_log["val_loss"])
                    ):
                        cent_df = pd.DataFrame({
                            "Round": cent_log["epochs"],
                            "Centralized": cent_log["val_loss"],
                        })
                        loss_df = loss_df.merge(cent_df, on="Round", how="outer")
                    st.altair_chart(
                        build_round_chart(loss_df, y_title="BCE Loss", is_pct=False),
                        width="stretch",
                    )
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
            clin_df = pd.DataFrame({"Round": rounds, **present_clinical})
            st.altair_chart(
                build_round_chart(clin_df, y_title="Score", is_pct=False, y_domain=[0.0, 1.0]),
                width="stretch",
            )

        # Hospital client status matrix
        st.markdown("#### 🏥 Hospital Client Status")
        if client_details:
            columns = st.columns(len(client_details), border=True)
            for column, (name, client) in zip(columns, client_details.items()):
                with column:
                    status_str = client.get("status", "Unknown")
                    last_rnd = client.get("last_round")
                    st.markdown(f"**{name}**")
                    st.caption(
                        f"Status: **{status_str}**"
                        + (f" · Round {last_rnd}" if last_rnd is not None else "")
                    )
                    part_samples = client.get("partition_samples")
                    proc_samples = client.get("processed_samples")
                    if part_samples is not None:
                        st.write(f"Assigned Partition: **{part_samples:,}** samples")
                    if proc_samples is not None:
                        st.write(f"Processed (This Run): **{proc_samples:,}** samples")
                    elif part_samples is None:
                        sc = client.get("sample_count", "N/A")
                        sc_str = f"{sc:,}" if isinstance(sc, int) else str(sc)
                        st.write(f"Samples: **{sc_str}**")
                    st.write(f"Local Training Loss: **{fmt_metric(client.get('local_loss'))}**")
        else:
            st.info("Hospital client information has not been recorded in this source yet.")

        if client_loss_df is not None and not client_loss_df.empty:
            with st.container(border=True):
                st.markdown("**Per-Client Local Training Loss**")
                st.altair_chart(
                    build_round_chart(client_loss_df, y_title="Training Loss", is_pct=False, height=180),
                    width="stretch",
                )

        # --------------------------------------------------
        # FEDERATED LEARNING COMMUNICATION & AGGREGATION
        # --------------------------------------------------
        st.markdown("#### 🔄 Federated Learning Communication & Aggregation")
        if rounds:
            selected_round = st.selectbox(
                "Inspect Communication Round",
                rounds,
                index=len(rounds) - 1,
                format_func=lambda r: f"Round {r}",
                key="comm_round_selector",
            )
            comm = load_round_comm_data(log, selected_log_path, selected_round)
            total_params_str = f"{comm['total_params']:,}" if isinstance(comm["total_params"], int) else "Not available"
            pre_l2_str = f"{comm['pre_broadcast_l2']:.2f}" if isinstance(comm["pre_broadcast_l2"], float) else "Not available"
            post_l2_str = f"{comm['post_agg_l2']:.2f}" if isinstance(comm["post_agg_l2"], float) else "Not available"
            local_opt_str = f"{algo_display} (μ = {config.get('mu')})" if raw_algo == "fedprox" and config.get("mu") is not None else algo_display

            # B. Central Server — Global Model Broadcast
            with st.container(border=True):
                st.markdown("**🖥️ Central Server — Global Model Broadcast**")
                with st.container(horizontal=True):
                    st.metric("Round", f"Round {comm['round']}", border=True)
                    st.metric("Global Parameters", total_params_str, border=True)
                    st.metric("Pre-Broadcast L2 Norm", pre_l2_str, border=True)
                    st.metric("Client Optimization", local_opt_str, border=True)
                    st.metric("Participating Clients", len(comm["active_cids"]), border=True)

            # Directional Flow: Broadcast Arrows
            st.html(
                """
                <div style="text-align:center; padding: 4px 0 2px 0; color: #60a5fa; font-family: sans-serif;">
                  <div style="font-size: 12px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;">
                    Broadcast Global Model Weights
                  </div>
                  <svg width="100%" height="30" viewBox="0 0 600 30" preserveAspectRatio="none">
                    <line x1="300" y1="0" x2="300" y2="10" stroke="#60a5fa" stroke-width="2"/>
                    <line x1="100" y1="10" x2="500" y2="10" stroke="#60a5fa" stroke-width="2"/>
                    <line x1="100" y1="10" x2="100" y2="25" stroke="#60a5fa" stroke-width="2"/>
                    <line x1="300" y1="10" x2="300" y2="25" stroke="#60a5fa" stroke-width="2"/>
                    <line x1="500" y1="10" x2="500" y2="25" stroke="#60a5fa" stroke-width="2"/>
                    <polygon points="95,22 105,22 100,29" fill="#60a5fa"/>
                    <polygon points="295,22 305,22 300,29" fill="#60a5fa"/>
                    <polygon points="495,22 505,22 500,29" fill="#60a5fa"/>
                  </svg>
                </div>
                """
            )

            # C. Three Hospital Client Cards
            h_cols = st.columns(3, border=True)
            for col, cid in zip(h_cols, (1, 2, 3)):
                c_info = comm["clients"][cid]
                with col:
                    st.markdown(f"**🏥 Hospital {cid}** · `{c_info['status']}`")
                    assigned_str = f"{c_info['assigned_samples']:,}" if isinstance(c_info["assigned_samples"], int) else "Not available"
                    processed_str = f"{c_info['processed_samples']:,}" if isinstance(c_info["processed_samples"], int) else "Not available"
                    loss_str = fmt_metric(c_info["local_loss"]) if c_info["local_loss"] is not None else "Not available"
                    c_params_str = f"{c_info['total_params']:,}" if isinstance(c_info["total_params"], int) else "Not available"
                    c_l2_str = f"{c_info['uploaded_l2']:.2f}" if isinstance(c_info["uploaded_l2"], float) else "Not available"

                    st.write(f"Assigned Samples: **{assigned_str}**")
                    st.write(f"Processed Samples: **{processed_str}**")
                    st.write(f"Local Training Loss: **{loss_str}**")
                    st.write(f"Uploaded Parameters: **{c_params_str}**")
                    st.write(f"Uploaded L2 Norm: **{c_l2_str}**")

                    if c_info["drift_l2"] is not None or c_info["cosine_sim"] is not None:
                        with st.expander("Weight Update Details"):
                            if c_info["drift_l2"] is not None:
                                st.caption(f"L2 Drift from Global: `{c_info['drift_l2']:.4f}`")
                            if c_info["cosine_sim"] is not None:
                                st.caption(f"Cosine Similarity: `{c_info['cosine_sim']:.6f}`")

            # Directional Flow: Upload Arrows
            st.html(
                """
                <div style="text-align:center; padding: 2px 0 4px 0; color: #34d399; font-family: sans-serif;">
                  <svg width="100%" height="30" viewBox="0 0 600 30" preserveAspectRatio="none">
                    <line x1="100" y1="2" x2="100" y2="18" stroke="#34d399" stroke-width="2"/>
                    <line x1="300" y1="2" x2="300" y2="18" stroke="#34d399" stroke-width="2"/>
                    <line x1="500" y1="2" x2="500" y2="18" stroke="#34d399" stroke-width="2"/>
                    <line x1="100" y1="18" x2="500" y2="18" stroke="#34d399" stroke-width="2"/>
                    <line x1="300" y1="18" x2="300" y2="27" stroke="#34d399" stroke-width="2"/>
                    <polygon points="295,23 305,23 300,30" fill="#34d399"/>
                  </svg>
                  <div style="font-size: 12px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;">
                    Upload Local Model Updates (No Patient Data Transmitted)
                  </div>
                </div>
                """
            )

            # D. Server Aggregation & Updated Global Model
            agg_col, upd_col = st.columns([3, 2], border=True)
            with agg_col:
                st.markdown("**⚖️ Central Server Aggregation**")
                st.write("Server Aggregation: **Sample-Weighted FedAvg**")
                if raw_algo == "fedprox" and config.get("mu") is not None:
                    st.caption(
                        f"FedProx proximal regularization (`μ = {config['mu']}`) is applied locally on clients; "
                        "server aggregation uses sample-weighted averaging: `w_global = Σ (n_k / N) · w_k`."
                    )
                else:
                    st.caption("Server aggregation uses sample-weighted averaging: `w_global = Σ (n_k / N) · w_k`.")
                st.write(f"Client Updates Received: **{len(comm['active_cids'])}**")
                tot_ass_str = f"{comm['total_assigned_samples']:,}" if isinstance(comm["total_assigned_samples"], int) else "Not available"
                st.write(f"Total Assigned Samples (N): **{tot_ass_str}**")
                if isinstance(comm["total_assigned_samples"], int) and comm["total_assigned_samples"] > 0:
                    weight_parts = []
                    for cid in comm["active_cids"]:
                        n_k = comm["clients"][cid]["assigned_samples"]
                        if isinstance(n_k, int):
                            weight_parts.append(f"H{cid}: {100.0 * n_k / comm['total_assigned_samples']:.1f}%")
                    if weight_parts:
                        st.caption("Aggregation Weights (n_k / N): " + " · ".join(weight_parts))

            with upd_col:
                st.markdown("**✅ ➜ Updated Global Model**")
                st.write(f"Post-Aggregation L2 Norm: **{post_l2_str}**")
                st.write(f"Global Parameters: **{total_params_str}**")
                st.write(f"Validation Accuracy: **{fmt_metric(comm['val_accuracy'], pct=True) if comm['val_accuracy'] is not None else 'Not available'}**")
                st.write(f"Validation Loss: **{fmt_metric(comm['val_loss']) if comm['val_loss'] is not None else 'Not available'}**")

            # E. Parameter count & L2 norm explanation
            st.caption(
                "ℹ️ **Metric Note:** Parameter count is the number of trainable weights in `MultimodalNet`. "
                "L2 norm is the Euclidean magnitude `||w||₂` of the weight vector. "
                "Neither value represents model accuracy, and no raw patient data is transmitted."
            )
        else:
            st.info("No communication rounds recorded in this source.")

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

st.caption("FedMed | Federated Healthcare Research Platform")
