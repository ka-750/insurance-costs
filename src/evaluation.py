"""Wykresy i podsumowania (EDA), a w kolejnych etapach także walidacja i metryki.

Zasady wykresów do pracy:
- bez tytułu na samym wykresie: tytuł i źródło idą pod rysunkiem w tekście pracy (Rys. 2.1 …);
- osie podpisane po polsku, z jednostką;
- każdy wykres zapisywany do outputs/figures/ jako PNG.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import CONFIG, ROOT

FIGURES_DIR = ROOT / CONFIG["paths"]["figures"]
TABLES_DIR = ROOT / CONFIG["paths"]["tables"]


def save_figure(fig: plt.Figure, name: str, dpi: int = 200) -> Path:
    """Zapisuje wykres do outputs/figures/<name>.png i zwraca ścieżkę."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def distribution_summary(y: pd.Series) -> pd.DataFrame:
    """Statystyki opisowe zmiennej na skali oryginalnej i po logarytmie.

    Skośność (skewness) mówi, jak bardzo rozkład jest niesymetryczny:
    0 = symetryczny, > 0 = długi prawy ogon (kilka bardzo dużych wartości).
    Średnia wyraźnie większa od mediany to ten sam sygnał, widziany prościej.
    """
    log_y = np.log(y)
    rows = {}
    for label, s in [("charges", y), ("log(charges)", log_y)]:
        rows[label] = {
            "średnia": s.mean(),
            "mediana": s.median(),
            "odch. std.": s.std(),
            "min": s.min(),
            "max": s.max(),
            "skośność": s.skew(),
        }
    return pd.DataFrame(rows).T


def plot_charges_distribution(y: pd.Series, bins: int = 40) -> plt.Figure:
    """Dwa histogramy obok siebie: koszty medyczne w dolarach i ich logarytm naturalny.

    Pionowe linie: średnia (ciągła) i mediana (przerywana), żeby od razu
    było widać skośność rozkładu.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [
        (axes[0], y, "Koszty medyczne [USD]"),
        (axes[1], np.log(y), "ln(koszty medyczne)"),
    ]
    for ax, s, xlabel in panels:
        ax.hist(s, bins=bins, color="#4C72B0", edgecolor="white")
        ax.axvline(s.mean(), color="black", linewidth=1.5, label="średnia")
        ax.axvline(s.median(), color="black", linewidth=1.5, linestyle="--", label="mediana")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Liczba osób")
        ax.legend(frameon=False)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    for label, ax in zip(["a)", "b)"], axes):
        ax.text(-0.12, 1.02, label, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
