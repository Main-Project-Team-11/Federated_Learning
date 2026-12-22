"""
federated/visualize.py
Federated Learning Visualization — Member 3 Deliverable.

Generates plots from the simulation artifacts and saves them to weights/plots/.
Reads: federated_training_log.json, weights/*/weight_delta.json

Plots generated:
  1. val_loss_curve.png          — Global val loss across rounds
  2. val_accuracy_curve.png      — Global val accuracy across rounds
  3. client_train_losses.png     — Per-client training loss per round
  4. weight_divergence.png       — Client L2 drift from global per round
  5. pairwise_divergence.png     — Client-to-client L2 distance per round
  6. summary_dashboard.png       — All plots in one figure (2×3 grid)

Usage:
    python -m federated.visualize
    python -m federated.visualize --log federated_training_log.json --weights weights
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for all environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Style ────────────────────────────────────────────────────────────────────
PALETTE = {
    "bg":        "#0f1117",
    "panel":     "#1a1d27",
    "grid":      "#2a2d3a",
    "text":      "#e0e0e0",
    "muted":     "#888899",
    "accent":    "#7c8cf8",
    "green":     "#4ade80",
    "red":       "#f87171",
    "yellow":    "#facc15",
    "client_1":  "#7c8cf8",   # blue-violet
    "client_2":  "#4ade80",   # green
    "client_3":  "#f97316",   # orange
    "server":    "#e879f9",   # purple
}

CLIENT_COLORS = [PALETTE["client_1"], PALETTE["client_2"], PALETTE["client_3"]]
PAIR_COLORS   = ["#06b6d4", "#f43f5e", "#a78bfa"]  # c1v2, c1v3, c2v3

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["panel"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "axes.titlecolor":   PALETTE["text"],
    "xtick.color":       PALETTE["muted"],
    "ytick.color":       PALETTE["muted"],
    "grid.color":        PALETTE["grid"],
    "text.color":        PALETTE["text"],
    "legend.facecolor":  PALETTE["panel"],
    "legend.edgecolor":  PALETTE["grid"],
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.labelsize":    10,
})


# ── Data loading ─────────────────────────────────────────────────────────────

def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_delta_series(weights_dir: str, num_rounds: int) -> dict:
    """
    Returns:
        {
          "client_1": [l2_r1, l2_r2, ...],
          "client_2": [...],
          "client_3": [...],
          "pairwise": {"client_1_vs_client_2": [...], ...}
        }
    """
    client_series: dict[str, list] = {}
    pairwise_series: dict[str, list] = {}

    for r in range(1, num_rounds + 1):
        path = os.path.join(weights_dir, f"round_{r}", "weight_delta.json")
        delta = _load_json(path)
        if not delta:
            continue

        for ckey, cval in delta.get("client_deltas_from_global", {}).items():
            client_series.setdefault(ckey, []).append(cval.get("l2_norm_total", 0))

        for pkey, pval in delta.get("client_pairwise_divergence", {}).items():
            pairwise_series.setdefault(pkey, []).append(pval)

    return {"clients": client_series, "pairwise": pairwise_series}


# ── Individual plot functions ─────────────────────────────────────────────────

def _style_ax(ax, title: str, xlabel: str, ylabel: str, rounds: list) -> None:
    ax.set_title(title, pad=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(rounds)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines[:].set_color(PALETTE["grid"])
    ax.legend(framealpha=0.6, fontsize=9)


def plot_val_loss(ax, rounds: list, val_losses: list) -> None:
    ax.plot(rounds, val_losses, color=PALETTE["accent"], linewidth=2.5,
            marker="o", markersize=7, label="Global Val Loss")
    ax.fill_between(rounds, val_losses, alpha=0.15, color=PALETTE["accent"])
    _style_ax(ax, "Global Validation Loss per Round",
              "Communication Round", "BCE Loss", rounds)


def plot_val_accuracy(ax, rounds: list, val_accuracies: list) -> None:
    pct = [a * 100 for a in val_accuracies]
    ax.plot(rounds, pct, color=PALETTE["green"], linewidth=2.5,
            marker="s", markersize=7, label="Global Val Accuracy")
    ax.fill_between(rounds, pct, alpha=0.15, color=PALETTE["green"])
    ax.set_ylim(0, 105)
    _style_ax(ax, "Global Validation Accuracy per Round",
              "Communication Round", "Accuracy (%)", rounds)


def plot_client_losses(ax, rounds: list, client_losses: list) -> None:
    """client_losses: list of lists [[c1_r1, c2_r1, c3_r1], [c1_r2, ...], ...]"""
    num_clients = len(client_losses[0]) if client_losses else 3
    for c in range(num_clients):
        losses = [client_losses[r][c] for r in range(len(rounds))]
        ax.plot(rounds, losses, color=CLIENT_COLORS[c], linewidth=2,
                marker="^" if c == 0 else ("D" if c == 1 else "v"),
                markersize=6, linestyle="--",
                label=f"Hospital Client {c + 1}")
    _style_ax(ax, "Client Training Loss per Round",
              "Communication Round", "BCE Loss", rounds)


def plot_weight_divergence(ax, rounds: list, delta_data: dict) -> None:
    """Plot each client's L2 drift from global model."""
    for i, (ckey, series) in enumerate(delta_data["clients"].items()):
        r = rounds[:len(series)]
        label = ckey.replace("_", " ").title()
        ax.plot(r, series, color=CLIENT_COLORS[i], linewidth=2,
                marker="o", markersize=6, label=f"{label} drift")
    _style_ax(ax, "Client Weight Drift from Global (L2 Norm)",
              "Communication Round", "L2 Norm", rounds)


def plot_pairwise_divergence(ax, rounds: list, delta_data: dict) -> None:
    """Plot pairwise L2 distance between client weight vectors."""
    for i, (pkey, series) in enumerate(delta_data["pairwise"].items()):
        r = rounds[:len(series)]
        label = pkey.replace("_vs_", " vs ").replace("client_", "C")
        ax.plot(r, series, color=PAIR_COLORS[i % len(PAIR_COLORS)], linewidth=2,
                marker="s", markersize=6, linestyle="-.", label=label)
    _style_ax(ax, "Pairwise Client Divergence (L2 Norm)",
              "Communication Round", "L2 Norm", rounds)


def plot_loss_summary(ax, rounds: list, val_losses: list, client_losses: list) -> None:
    """Overlay val loss and avg client loss on one axis."""
    avg_client = [sum(cl) / len(cl) for cl in client_losses]
    ax.plot(rounds, val_losses,  color=PALETTE["accent"], linewidth=2.5,
            marker="o", markersize=7, label="Val Loss (global)")
    ax.plot(rounds, avg_client, color=PALETTE["yellow"], linewidth=2,
            marker="^", markersize=6, linestyle="--", label="Avg Client Train Loss")
    _style_ax(ax, "Val Loss vs Avg Client Train Loss",
              "Communication Round", "BCE Loss", rounds)


# ── Main export ───────────────────────────────────────────────────────────────

def generate_visualizations(
    log_path: str = "federated_training_log.json",
    weights_dir: str = "weights",
    show: bool = False,
) -> str:
    """
    Generate all plots from simulation artifacts.

    Args:
        log_path:    Path to federated_training_log.json.
        weights_dir: Path to the weights directory.
        show:        If True, calls plt.show() for interactive display.

    Returns:
        Path to the plots directory.
    """
    log = _load_json(log_path)
    if not log or "rounds" not in log:
        print(f"[Visualize] Cannot find or parse '{log_path}'. Run simulation first.",
              file=sys.stderr)
        return ""

    rounds         = log["rounds"]
    val_losses     = log["global_val_loss"]
    val_accuracies = log["global_val_accuracy"]
    client_losses  = log["client_train_losses"]

    delta_data = _load_delta_series(weights_dir, max(rounds))

    plots_dir = os.path.join(weights_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    saved = []

    # ── 1. Val Loss ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_val_loss(ax, rounds, val_losses)
    fig.tight_layout()
    p = os.path.join(plots_dir, "val_loss_curve.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    saved.append(p)
    plt.close(fig)

    # ── 2. Val Accuracy ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_val_accuracy(ax, rounds, val_accuracies)
    fig.tight_layout()
    p = os.path.join(plots_dir, "val_accuracy_curve.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    saved.append(p)
    plt.close(fig)

    # ── 3. Client Training Losses ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_client_losses(ax, rounds, client_losses)
    fig.tight_layout()
    p = os.path.join(plots_dir, "client_train_losses.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    saved.append(p)
    plt.close(fig)

    # ── 4. Weight Divergence (only if weight_delta.json exists) ──────────────
    if delta_data["clients"]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_weight_divergence(ax, rounds, delta_data)
        fig.tight_layout()
        p = os.path.join(plots_dir, "weight_divergence.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        saved.append(p)
        plt.close(fig)

    # ── 5. Pairwise Divergence ────────────────────────────────────────────────
    if delta_data["pairwise"]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_pairwise_divergence(ax, rounds, delta_data)
        fig.tight_layout()
        p = os.path.join(plots_dir, "pairwise_divergence.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        saved.append(p)
        plt.close(fig)

    # ── 6. Summary Dashboard (2×3 grid) ──────────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("FedMed — Federated Learning Simulation Dashboard",
                 fontsize=15, fontweight="bold", color=PALETTE["text"], y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    plot_val_loss(fig.add_subplot(gs[0, 0]),       rounds, val_losses)
    plot_val_accuracy(fig.add_subplot(gs[0, 1]),   rounds, val_accuracies)
    plot_client_losses(fig.add_subplot(gs[0, 2]),  rounds, client_losses)
    plot_loss_summary(fig.add_subplot(gs[1, 0]),   rounds, val_losses, client_losses)

    if delta_data["clients"]:
        plot_weight_divergence(fig.add_subplot(gs[1, 1]), rounds, delta_data)
    if delta_data["pairwise"]:
        plot_pairwise_divergence(fig.add_subplot(gs[1, 2]), rounds, delta_data)

    p = os.path.join(plots_dir, "summary_dashboard.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    saved.append(p)
    if show:
        plt.show()
    plt.close(fig)

    print(f"\n[Visualize] Saved {len(saved)} plots to '{plots_dir}/':")
    for s in saved:
        print(f"  {os.path.basename(s)}")
    return plots_dir


def _extract_avg_drift_series(weights_dir: str, rounds: list[int]) -> tuple[list[float], list[float]]:
    """Extract per-round mean client-to-global L2 drift and mean pairwise divergence."""
    avg_drifts = []
    avg_pairwise = []
    for r in rounds:
        delta = _load_json(os.path.join(weights_dir, f"round_{r}", "weight_delta.json"))
        c_deltas = delta.get("client_deltas_from_global", {})
        drifts = [v.get("l2_norm_total", 0.0) for v in c_deltas.values()]
        avg_drifts.append(sum(drifts) / len(drifts) if drifts else 0.0)

        p_divs = list(delta.get("client_pairwise_divergence", {}).values())
        avg_pairwise.append(sum(p_divs) / len(p_divs) if p_divs else 0.0)
    return avg_drifts, avg_pairwise


def plot_algorithm_comparison(
    fedavg_log_path: str,
    fedprox_log_path: str,
    fedavg_weights_dir: str,
    fedprox_weights_dir: str,
    output_path: str = "outputs/fedavg_vs_fedprox_comparison.png",
) -> str:
    """
    Generate a 2x2 comparison figure contrasting FedAvg vs FedProx on Non-IID data:
      1. Global Validation Loss
      2. Global Validation Accuracy (%)
      3. Average Client Drift from Global (L2 Norm)
      4. Average Pairwise Client Divergence (L2 Norm)
    """
    avg_log = _load_json(fedavg_log_path)
    prox_log = _load_json(fedprox_log_path)
    if not avg_log or not prox_log:
        print("[Visualize] Missing FedAvg or FedProx log for comparison.", file=sys.stderr)
        return ""

    rounds_avg = avg_log["rounds"]
    rounds_prox = prox_log["rounds"]
    avg_drift, avg_pair = _extract_avg_drift_series(fedavg_weights_dir, rounds_avg)
    prox_drift, prox_pair = _extract_avg_drift_series(fedprox_weights_dir, rounds_prox)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.suptitle(
        "FedMed (50% Milestone) — FedAvg vs FedProx on Non-IID Hospital Partitions",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["text"],
        y=0.98,
    )

    # Panel 1: Val Loss
    ax = axes[0, 0]
    ax.plot(rounds_avg, avg_log["global_val_loss"], color=PALETTE["red"], marker="o", linewidth=2.2, label="FedAvg (Non-IID)")
    ax.plot(rounds_prox, prox_log["global_val_loss"], color=PALETTE["green"], marker="s", linewidth=2.2, label="FedProx (Non-IID)")
    _style_ax(ax, "Global Validation Loss", "Communication Round", "BCE Loss", rounds_avg)

    # Panel 2: Val Accuracy
    ax = axes[0, 1]
    ax.plot(rounds_avg, [a * 100 for a in avg_log["global_val_accuracy"]], color=PALETTE["red"], marker="o", linewidth=2.2, label="FedAvg (Non-IID)")
    ax.plot(rounds_prox, [a * 100 for a in prox_log["global_val_accuracy"]], color=PALETTE["green"], marker="s", linewidth=2.2, label="FedProx (Non-IID)")
    ax.set_ylim(0, 105)
    _style_ax(ax, "Global Validation Accuracy", "Communication Round", "Accuracy (%)", rounds_avg)

    # Panel 3: Client-to-Global Drift
    ax = axes[1, 0]
    ax.plot(rounds_avg, avg_drift, color=PALETTE["red"], marker="^", linewidth=2.2, label="FedAvg Avg Drift")
    ax.plot(rounds_prox, prox_drift, color=PALETTE["green"], marker="v", linewidth=2.2, label="FedProx Avg Drift")
    _style_ax(ax, "Mean Client Drift from Global (L2 Norm)", "Communication Round", "L2 Norm", rounds_avg)

    # Panel 4: Pairwise Divergence
    ax = axes[1, 1]
    ax.plot(rounds_avg, avg_pair, color=PALETTE["red"], marker="D", linewidth=2.2, linestyle="--", label="FedAvg Pairwise")
    ax.plot(rounds_prox, prox_pair, color=PALETTE["green"], marker="D", linewidth=2.2, linestyle="--", label="FedProx Pairwise")
    _style_ax(ax, "Mean Pairwise Client Divergence (L2 Norm)", "Communication Round", "L2 Norm", rounds_avg)

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"[Visualize] Saved FedAvg vs FedProx comparison plot -> '{output_path}'")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedMed FL Visualizer")
    parser.add_argument("--log",     default="federated_training_log.json")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--show",    action="store_true",
                        help="Display plots interactively (requires display)")
    args = parser.parse_args()

    generate_visualizations(
        log_path=args.log,
        weights_dir=args.weights,
        show=args.show,
    )
