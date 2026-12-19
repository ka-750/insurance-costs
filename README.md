# Modelowanie wysokości kosztów ubezpieczenia zdrowotnego

Projekt zaliczeniowy, studia podyplomowe Data Science (Politechnika Wrocławska).
Temat 34, poziom podstawowy, obszar: finanse.

## Cel i teza

Przewidujemy `charges` (roczne koszty ubezpieczenia) i badamy interakcję palenie × BMI.

**Teza:** prosta regresja liniowa z uzasadnioną interakcją (smoker × otyłość) dorównuje
lub przewyższa model złożony (drzewo, las, boosting) bez tej interakcji.
Jeśli teza się nie potwierdzi, raportujemy to jako wynik.

## Dane

Kaggle „Medical Cost Personal Datasets”, plik `data/raw/insurance.csv`
(1338 wierszy; age, sex, bmi, children, smoker, region, charges).

> **Uwaga:** to dane przykładowe, nie rzeczywiste. Wnioski nie przekładają się wprost na realny rynek ubezpieczeń.

`data/raw/` jest tylko do odczytu; dane po czyszczeniu trafiają do `data/processed/`.

## Uruchomienie

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Notebooki w `notebooks/` uruchamiamy po kolei (`01_data_quality` … `08_interpretation`).

## Struktura

| Katalog | Zawartość |
|---|---|
| `data/raw/` | dane źródłowe (bez edycji) |
| `data/processed/` | dane po czyszczeniu |
| `src/` | cała logika: dane, cechy, modele, ewaluacja, wykresy |
| `notebooks/` | notebooki opowiadające historię, wołają funkcje z `src/` |
| `reports/figures/` | wykresy |
| `reports/tables/` | tabele z wynikami |

## Metodologia (skrót)

- Baseline (średnia) jako punkt odniesienia dla każdego modelu.
- Duplikaty usunięte przed podziałem danych (kontrola wycieku).
- Wspólna walidacja: `RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)`.
- Metryki MAE, RMSE, R² jako średnia ± odchylenie; dla modeli na log(charges) liczone w skali waluty (smearing Duana).
- Modele: M0 (średnia), M1–M4 (regresja liniowa), T1–T2 (drzewo, las/boosting).
