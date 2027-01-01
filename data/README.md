# Dane

Plików z danymi nie ma w repozytorium (wymóg struktury pracy). Przed uruchomieniem notebooków trzeba je pobrać.

## Źródło

- Zbiór: „Medical Cost Personal Datasets”, Kaggle: https://www.kaggle.com/datasets/mirichoi0218/insurance
- Pierwotne źródło: książka B. Lantz, *Machine Learning with R* (Packt).
- Licencja: <!-- TODO: przepisać z karty zbioru na Kaggle (pole „License”) -->

> **Dane przykładowe, nie rzeczywiste.** Zbiór opisuje populację ubezpieczonych w USA,
> ale nie pochodzi od rzeczywistego ubezpieczyciela.

## Jak pobrać

1. Pobierz `insurance.csv` ze strony zbioru na Kaggle (przycisk *Download*, wymaga konta).
2. Zapisz plik jako `data/raw/insurance.csv`.
3. Sprawdź, czy to ten sam plik, którego użyto w pracy:

   ```bash
   shasum -a 256 data/raw/insurance.csv
   ```

   Oczekiwany wynik: `388eff679557d08ac19f463d025de5e0b4adc482537c8456d19934d78621fd47`
   (1338 wierszy danych + nagłówek, 7 kolumn: age, sex, bmi, children, smoker, region, charges).

## Katalogi

| Katalog | Zawartość | Kto tworzy |
|---|---|---|
| `raw/` | `insurance.csv` bez żadnych zmian | pobierasz ręcznie |
| `processed/` | `insurance_clean.csv` (po usunięciu 1 duplikatu, 1337 wierszy) | notebook `00_pozyskanie_danych.ipynb` |
