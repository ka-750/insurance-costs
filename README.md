# Modelowanie wysokości kosztów ubezpieczenia zdrowotnego

Projekt zaliczeniowy, studia podyplomowe Data Science (Politechnika Wrocławska).
Temat 34, poziom podstawowy, obszar: finanse.

## Cel i teza

Przewidujemy `charges` (roczne koszty ubezpieczenia) i badamy interakcję palenie × BMI.

**Teza:** prosta regresja liniowa z uzasadnioną interakcją (smoker × otyłość) dorównuje
lub przewyższa model złożony (drzewo, las, boosting) bez tej interakcji.
Jeśli teza się nie potwierdzi, raportujemy to jako wynik.

## Dane

Kaggle „Medical Cost Personal Datasets” (1338 wierszy; age, sex, bmi, children, smoker, region, charges).
Populacja: ubezpieczeni w USA.

> **Uwaga:** to dane przykładowe, nie rzeczywiste. Wnioski nie przekładają się wprost na realny rynek ubezpieczeń.

Danych nie ma w repozytorium. Instrukcja pobrania i suma kontrolna pliku: [`data/README.md`](data/README.md).
`data/raw/` jest tylko do odczytu; dane po czyszczeniu trafiają do `data/processed/`.

## Uruchomienie

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Następnie pobierz `insurance.csv` do `data/raw/` (patrz `data/README.md`) i uruchom:

```bash
jupyter lab
```

Notebooki w `notebooks/` uruchamiamy po kolei, od `00_pozyskanie_danych` do `04_wyniki_i_wykresy`.
Wspólne ustawienia (ziarno losowości, liczba foldów, próg BMI, ścieżki) są w `config.yaml`.

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `config.yaml` | wspólne ustawienia dla wszystkich notebooków i modeli |
| `data/raw/`, `data/processed/` | dane źródłowe (bez edycji) i po czyszczeniu; poza Gitem |
| `notebooks/00_pozyskanie_danych.ipynb` | wczytanie, jakość danych, duplikaty |
| `notebooks/01_eda.ipynb` | analiza eksploracyjna |
| `notebooks/02_przygotowanie_danych.ipynb` | cechy: one-hot, otyłość, interakcje, log |
| `notebooks/03_modelowanie.ipynb` | modele M0–M4, T1–T2, walidacja i porównanie |
| `notebooks/04_wyniki_i_wykresy.ipynb` | diagnostyka reszt, interpretacja |
| `src/data_loader.py` | wczytywanie i walidacja danych |
| `src/features.py` | budowa cech |
| `src/models.py` | modele jako pipeline'y scikit-learn |
| `src/evaluation.py` | wspólna walidacja krzyżowa, metryki, wykresy |
| `outputs/figures/`, `outputs/tables/`, `outputs/models/` | wykresy, tabele wynikowe, zapisane modele |
| `praca/` | tekst pracy i prezentacja |

## Etapy

- [x] 0. Przygotowanie repozytorium
- [x] 1. Pozyskanie i jakość danych
- [ ] 2. Analiza eksploracyjna (EDA)
- [ ] 3. Przygotowanie danych i cechy
- [ ] 4. Baseline i regresja liniowa
- [ ] 5. Drzewa i lasy
- [ ] 6. Porównanie modeli
- [ ] 7. Diagnostyka reszt
- [ ] 8. Interpretacja i etyka
- [ ] 9. Praca i prezentacja

## Metodologia (skrót)

- Baseline (średnia) jako punkt odniesienia dla każdego modelu.
- Duplikaty usunięte przed podziałem danych (kontrola wycieku).
- Wspólna walidacja: `RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)`.
- Metryki MAE, RMSE, R² jako średnia ± odchylenie; dla modeli na log(charges) liczone w skali waluty (smearing Duana).
- Modele: M0 (średnia), M1–M4 (regresja liniowa), T1–T2 (drzewo, las/boosting).
