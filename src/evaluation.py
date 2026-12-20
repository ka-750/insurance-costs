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


# Kolory grup palenia, wspólne dla wszystkich wykresów (czytelne także dla daltonistów).
SMOKER_COLORS = {"no": "#4C72B0", "yes": "#DD8452"}
SMOKER_LABELS = {"no": "niepalący", "yes": "palący"}


def _usd_axis(ax: plt.Axes) -> None:
    """Oś Y w dolarach z separatorem tysięcy (spacja, jak w polskiej notacji)."""
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))


def plot_bmi_vs_charges(df: pd.DataFrame) -> plt.Figure:
    """Wykres rozrzutu: BMI (oś X) a koszty medyczne (oś Y), kolor = palenie.

    Przerywana pionowa linia to próg otyłości WHO (BMI >= 30), czytany z config.yaml.
    Próg pochodzi z literatury, nie z dopasowania do danych: wykres ma pokazać,
    czy w danych widać przy nim zmianę, a nie posłużyć do wyboru progu.
    """
    threshold = CONFIG["features"]["obese_bmi_threshold"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for group in ["no", "yes"]:
        sub = df[df["smoker"] == group]
        ax.scatter(sub["bmi"], sub["charges"], s=14, alpha=0.6,
                   color=SMOKER_COLORS[group], label=SMOKER_LABELS[group])
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.2,
               label=f"próg otyłości WHO (BMI = {threshold})")
    ax.set_xlabel("BMI [kg/m²]")
    ax.set_ylabel("Koszty medyczne [USD]")
    _usd_axis(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def group_means_by_obesity(df: pd.DataFrame) -> pd.DataFrame:
    """Średnie i mediany kosztów oraz liczebności w grupach: palenie × (BMI poniżej / od progu).

    To liczbowe uzupełnienie wykresu BMI × palenie; pełna tabela 2×2 powstanie w kroku 5.
    """
    threshold = CONFIG["features"]["obese_bmi_threshold"]
    bmi_group = np.where(df["bmi"] >= threshold, f"BMI ≥ {threshold}", f"BMI < {threshold}")
    out = (
        df.assign(palenie=df["smoker"].map(SMOKER_LABELS), grupa_bmi=bmi_group)
        .groupby(["palenie", "grupa_bmi"])["charges"]
        .agg(liczba="count", średnia="mean", mediana="median")
    )
    return out


def plot_age_vs_charges(df: pd.DataFrame) -> plt.Figure:
    """Wykres rozrzutu: wiek (oś X) a koszty medyczne (oś Y), kolor = palenie.

    Dla każdej grupy dorysowana jest prosta regresji (metoda najmniejszych kwadratów).
    Równoległe proste = palenie przesuwa koszty o stałą kwotę w każdym wieku
    (brak interakcji wiek × palenie); rozchodzące się proste = interakcja.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ages = np.linspace(df["age"].min(), df["age"].max(), 2)
    for group in ["no", "yes"]:
        sub = df[df["smoker"] == group]
        ax.scatter(sub["age"], sub["charges"], s=14, alpha=0.6,
                   color=SMOKER_COLORS[group], label=SMOKER_LABELS[group])
        slope, intercept = np.polyfit(sub["age"], sub["charges"], 1)
        ax.plot(ages, intercept + slope * ages, color=SMOKER_COLORS[group], linewidth=2)
    ax.set_xlabel("Wiek [lata]")
    ax.set_ylabel("Koszty medyczne [USD]")
    _usd_axis(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def age_slopes_by_smoker(df: pd.DataFrame) -> pd.DataFrame:
    """Nachylenie prostej koszty ~ wiek osobno dla palących i niepalących.

    Nachylenie = o ile USD średnio rosną koszty z każdym rokiem życia.
    Podobne nachylenia w obu grupach oznaczają brak interakcji wiek × palenie.
    """
    rows = {}
    for group in ["no", "yes"]:
        sub = df[df["smoker"] == group]
        slope, intercept = np.polyfit(sub["age"], sub["charges"], 1)
        rows[SMOKER_LABELS[group]] = {"liczba": len(sub), "wzrost na rok [USD]": slope,
                                      "wyraz wolny [USD]": intercept}
    return pd.DataFrame(rows).T


def children_means_by_smoker(df: pd.DataFrame) -> pd.DataFrame:
    """Średnie i mediany kosztów w grupach: palenie × (ma dzieci / nie ma dzieci).

    `children` to liczba dzieci objętych ubezpieczeniem (0–5); tu dzielimy ją
    na dwie grupy, bo pytanie brzmi „czy posiadanie dzieci zmienia koszty”.
    """
    has_kids = np.where(df["children"] > 0, "ma dzieci", "bez dzieci")
    return (
        df.assign(palenie=df["smoker"].map(SMOKER_LABELS), dzieci=has_kids)
        .groupby(["palenie", "dzieci"])["charges"]
        .agg(liczba="count", średnia="mean", mediana="median")
    )


def plot_children_by_smoker(df: pd.DataFrame) -> plt.Figure:
    """Wykres pudełkowy kosztów: bez dzieci / z dziećmi, osobno dla niepalących i palących.

    Pudełko = środkowe 50% osób (od 1. do 3. kwartyla), kreska w środku = mediana,
    wąsy = zakres typowych wartości, kropki = obserwacje odstające.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    positions, data, colors = [], [], []
    for i, group in enumerate(["no", "yes"]):
        sub = df[df["smoker"] == group]
        for j, mask in enumerate([sub["children"] == 0, sub["children"] > 0]):
            positions.append(i * 3 + j)
            data.append(sub.loc[mask, "charges"])
            colors.append(SMOKER_COLORS[group])
    bp = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True,
                    medianprops={"color": "black"}, flierprops={"markersize": 3})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(["bez dzieci", "ma dzieci"] * 2)
    for i, group in enumerate(["no", "yes"]):
        ax.text(i * 3 + 0.5, -0.12, SMOKER_LABELS[group], transform=ax.get_xaxis_transform(),
                ha="center", fontweight="bold")
    ax.set_ylabel("Koszty medyczne [USD]")
    _usd_axis(ax)
    fig.tight_layout()
    return fig
