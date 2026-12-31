# F1 Pit-Window & Tyre-Degradation Predictor

**Live 3D Interactive App:** [https://anand0295.github.io/F1-Pit-Window-Tyre-Degradation/](https://anand0295.github.io/F1-Pit-Window-Tyre-Degradation/)  
**Unified 8-Tab Pit-Wall HQ Portal:** [https://anand0295.github.io/F1-Race-Engineering-Command-Centre/](https://anand0295.github.io/F1-Race-Engineering-Command-Centre/)

## About Dataset

This dataset contains real Formula 1 race lap telemetry from the full 2025 Formula 1 season (28 Grand Prix events, 13,491 race laps) sourced from `TracingInsights-Archive/2025`. Each row records a single race lap for a driver, including lap number, lap time, sector times, tyre compound, tyre age (`life`), stint number, track position, and track status.

By combining tyre life, compound, sector splits, and track position, the dataset enables modeling tyre degradation and predicting optimal pit-stop windows (`pit_window`) using scikit-learn and XGBoost pipelines.

## Dataset Features

- **driver:** Three-letter driver abbreviation (e.g., `VER`, `NOR`, `LEC`, `HAM`).
- **lap:** Lap number in the race.
- **lap_time:** Total lap time in seconds.
- **compound:** Tyre compound (`SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`).
- **stint:** Stint number for the driver.
- **s1, s2, s3:** Sector 1, Sector 2, and Sector 3 times in seconds.
- **life:** Tyre age in laps on the current set.
- **pos:** Track position at the end of the lap.
- **status:** Track status code.
- **pb:** Whether the lap was a personal best.

## Potential Applications

- Predicting whether a driver is entering an optimal pit-stop window based on tyre life, compound, and pace drop-off.
- Comparing tyre degradation curves across `SOFT`, `MEDIUM`, `HARD`, and `INTERMEDIATE` compounds.
- Supporting race strategy simulations and live telemetry dashboards.

## Learning Objectives

- Clean and validate real F1 timing data (`pd.to_numeric`, missing-value handling, duplicate removal).
- Build a `ColumnTransformer` + `Pipeline` workflow comparing `LogisticRegression`, `RandomForestClassifier`, and `XGBClassifier`.
- Deploy an interactive Streamlit strategy application with `pickle` model persistence and cloud-resilient retraining.

## Dataset Characteristics

- **Rows:** 13,491 race laps across 28 Grand Prix events and 10 drivers
- **Format:** CSV (`data/f1_laps_raw.csv` and `cleaned_f1_laps.csv`)
- **Domain:** Formula 1 Race Telemetry & Strategy

All data is sourced from real public Formula 1 timing archives.
