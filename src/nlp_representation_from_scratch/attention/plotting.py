"""Visualization for the self-attention matrix — the one piece the original
notebook exploration never had (it only printed the matrix as text)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def build_attention_heatmap_figure(
    tokens: list[str],
    weights: np.ndarray,
    title: str = "Pesos de self-attention",
) -> plt.Figure:
    """Builds the heatmap figure without saving it — shared by
    plot_attention_heatmap() (CLI, saves to PNG) and app/streamlit_app.py
    (renders inline via st.pyplot), so neither duplicates the plotting code."""
    fig, ax = plt.subplots(figsize=(0.6 * len(tokens) + 2, 0.6 * len(tokens) + 2))
    sns.heatmap(
        weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        annot=len(tokens) <= 15,
        fmt=".2f",
        cbar_kws={"label": "peso de atenção"},
        ax=ax,
    )
    ax.set_xlabel("key (atendido)")
    ax.set_ylabel("query (atendendo)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_attention_heatmap(
    tokens: list[str],
    weights: np.ndarray,
    out_path: Path | str,
    title: str = "Pesos de self-attention",
) -> None:
    """Saves a heatmap of the (seq_len, seq_len) attention weight matrix,
    tokens labeling both axes (rows = query token, columns = key token)."""
    fig = build_attention_heatmap_figure(tokens, weights, title)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
