"""Wczytywanie, walidacja i czyszczenie danych (etap 1).

Zasada projektu: cała logika jest tutaj, a notebook tylko woła te funkcje
i opowiada, co z nich wynika.
"""

from pathlib import Path

import pandas as pd
import yaml

# Ścieżki liczymy względem tego pliku, więc działają niezależnie od tego,
# z jakiego katalogu uruchamiamy notebook.
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Wczytuje wspólne ustawienia projektu z config.yaml (seed, CV, próg BMI, ścieżki)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


CONFIG = load_config()
RAW_PATH = ROOT / CONFIG["paths"]["raw"]
CLEAN_PATH = ROOT / CONFIG["paths"]["processed"]
QUALITY_TABLE_PATH = ROOT / CONFIG["paths"]["tables"] / "data_quality.csv"

# Kolumny, których oczekujemy w pliku. Jeśli ktoś podmieni dane na inne,
# dostaniemy czytelny błąd zamiast dziwnych wyników dalej w projekcie.
EXPECTED_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Wczytuje surowy plik CSV. Niczego nie zmienia i nie zapisuje do data/raw/.

    Danych nie ma w repozytorium (wymóg Załącznika B), więc przy braku pliku
    podajemy czytelną wskazówkę, skąd go pobrać, zamiast samego błędu Pythona.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Nie znaleziono pliku {path}. Pobierz insurance.csv według instrukcji "
            "w data/README.md i zapisz go w data/raw/."
        ) from None
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Brakuje kolumn w danych: {sorted(missing)}")
    return df


def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tabela jakości: jeden wiersz na kolumnę.

    Kolumny wyniku: typ, liczba braków, liczba unikalnych wartości,
    minimum i maksimum (dla tekstu min/max są puste).
    """
    rows = []
    for col in df.columns:
        is_num = pd.api.types.is_numeric_dtype(df[col])
        rows.append(
            {
                "kolumna": col,
                "typ": str(df[col].dtype),
                "braki": int(df[col].isna().sum()),
                "unikalne": int(df[col].nunique()),
                "min": df[col].min() if is_num else None,
                "max": df[col].max() if is_num else None,
            }
        )
    return pd.DataFrame(rows)


def find_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Zwraca wszystkie wiersze należące do grup duplikatów (z oryginalnymi indeksami).

    keep=False oznacza: pokaż obie kopie, nie tylko tę „drugą”.
    """
    return df[df.duplicated(keep=False)]


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Usuwa dokładne duplikaty (zostawia pierwsze wystąpienie).

    Robimy to PRZED podziałem na foldy walidacji. Inaczej ta sama osoba
    mogłaby trafić jednocześnie do zbioru uczącego i testowego (wyciek danych).
    reset_index daje ciągłe numery wierszy 0..n-1.
    """
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def save_clean(df: pd.DataFrame, path: Path = CLEAN_PATH) -> None:
    """Zapisuje oczyszczone dane do data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_clean(path: Path = CLEAN_PATH) -> pd.DataFrame:
    """Wczytuje oczyszczone dane (używane we wszystkich kolejnych etapach)."""
    return pd.read_csv(path)
