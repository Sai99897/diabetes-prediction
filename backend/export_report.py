"""Generate PDF training reports with metrics tables and charts."""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

METRIC_COLS = ["accuracy", "f1", "precision", "recall", "roc_auc", "average_precision"]
METRIC_LABELS = {
    "accuracy": "Accuracy %",
    "f1": "F1 %",
    "precision": "Precision %",
    "recall": "Recall %",
    "roc_auc": "ROC-AUC %",
    "average_precision": "Avg Precision %",
}

COLORS = [
    "#34D399", "#38BDF8", "#F472B6", "#FBBF24",
    "#A78BFA", "#22D3EE", "#FB923C", "#818CF8",
    "#E879F9", "#4ADE80",
]


def _fmt(val):
    return "—" if val is None else f"{val:.2f}"


def _page_table(results: list, split: str, split_info: dict, train_pct, val_pct, test_pct):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")

    title = "Diabetes Prediction — Model Evaluation Report"
    subtitle = (
        f"Generated {datetime.now():%Y-%m-%d %H:%M}  ·  "
        f"Split: {split}  ·  "
        f"Train/Val/Test: {train_pct}/{val_pct}/{test_pct}%  ·  "
        f"Total rows: {split_info.get('total_n', '—'):,}"
    )
    ax.text(0.5, 0.96, title, ha="center", va="top", fontsize=16, fontweight="bold")
    ax.text(0.5, 0.92, subtitle, ha="center", va="top", fontsize=9, color="#555555")

    headers = ["Model"] + [METRIC_LABELS[c] for c in METRIC_COLS] + ["N"]
    rows = []
    sorted_results = sorted(
        results,
        key=lambda r: (r.get(split) or {}).get("roc_auc") or 0,
        reverse=True,
    )
    for r in sorted_results:
        s = r.get(split) or {}
        rows.append(
            [r["model"]]
            + [_fmt(s.get(c)) for c in METRIC_COLS]
            + [str(s.get("n_samples", "—"))]
        )

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        bbox=[0.04, 0.12, 0.92, 0.72],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", fontweight="bold")
        elif row == 1:
            cell.set_facecolor("#ECFDF5")

    counts = (
        f"Train: {split_info.get('train_n', '—'):,}  ·  "
        f"Val: {split_info.get('val_n', '—'):,}  ·  "
        f"Test: {split_info.get('test_n', '—'):,}"
    )
    ax.text(0.5, 0.06, counts, ha="center", va="center", fontsize=9, color="#666666")
    fig.tight_layout()
    return fig


def _page_bar_chart(results: list, split: str):
    fig, ax = plt.subplots(figsize=(11, 6))
    sorted_results = sorted(
        results,
        key=lambda r: (r.get(split) or {}).get("roc_auc") or 0,
        reverse=True,
    )
    names = [r["model"] for r in sorted_results]
    x = np.arange(len(names))
    width = 0.14
    metrics = ["accuracy", "f1", "precision", "recall", "roc_auc"]
    bar_colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

    for i, metric in enumerate(metrics):
        vals = [(r.get(split) or {}).get(metric) or 0 for r in sorted_results]
        ax.bar(x + (i - 2) * width, vals, width, label=metric.replace("_", " ").upper(), color=bar_colors[i])

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Model comparison — {split} split", fontsize=13, pad=12)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def _page_roc(results: list, split: str):
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, r in enumerate(results):
        curve = (r.get(split) or {}).get("roc_curve")
        if not curve:
            continue
        auc = (r.get(split) or {}).get("roc_auc")
        label = f"{r['model']} (AUC {auc:.1f}%)" if auc is not None else r["model"]
        ax.plot(curve["fpr"], curve["tpr"], color=COLORS[i % len(COLORS)], linewidth=2, label=label)

    ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1.2, label="Random (50%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves — {split} split", fontsize=13, pad=12)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def _page_pr(results: list, split: str):
    fig, ax = plt.subplots(figsize=(8, 7))
    baseline = None
    for i, r in enumerate(results):
        s = r.get(split) or {}
        curve = s.get("pr_curve")
        if not curve:
            continue
        if baseline is None:
            baseline = s.get("positive_rate")
        ap = s.get("average_precision")
        label = f"{r['model']} (AP {ap:.1f}%)" if ap is not None else r["model"]
        ax.plot(curve["recall"], curve["precision"], color=COLORS[i % len(COLORS)], linewidth=2, label=label)

    if baseline is not None:
        ax.axhline(baseline / 100, color="#888888", linestyle="--", linewidth=1.2,
                   label=f"Baseline ({baseline:.1f}%)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision–recall curves — {split} split", fontsize=13, pad=12)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def generate_pdf_report(
    results: list,
    split_info: dict,
    split: str = "test",
    train_pct: int = 70,
    val_pct: int = 15,
    test_pct: int = 15,
) -> bytes:
    """Build a multi-page PDF report and return raw bytes."""
    if not results:
        raise ValueError("No results to export")

    buffer = io.BytesIO()
    pages = [
        _page_table(results, split, split_info, train_pct, val_pct, test_pct),
        _page_bar_chart(results, split),
        _page_roc(results, split),
        _page_pr(results, split),
    ]

    with PdfPages(buffer) as pdf:
        for fig in pages:
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    buffer.seek(0)
    return buffer.read()
