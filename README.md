# AI-Driven Macroscopic Desertification Forecasting in Algeria

Code for the paper **"AI-Driven Macroscopic Desertification Forecasting: Benchmarking Deep Learning vs. Ensemble Methods at National Scale"**
(R. Lalam, M. Iftene, M. E. A. Larabi). The paper was presented at the 7th International Electronic Conference on Applied Sciences (ASEC 2026) and has been submitted to *Engineering Proceedings* (MDPI).

The final manuscript is in [`paper/Article_08_MDPI.pdf`](paper/Article_08_MDPI.pdf). The longer technical report is in [`paper/report_29_11_2026.pdf`](paper/report_29_11_2026.pdf).

## Overview

We characterise 23 years (2002–2024) of monthly NDVI, land surface temperature (LST) and rainfall over **2,521,080 one-kilometre grid cells** covering Algeria. We then benchmark XGBoost, LSTM and ConvLSTM forecasts on a chronological 2021–2024 holdout.

Every model is evaluated against a strong seasonal reference: the **per-pixel climatology**. Results are reported as the mean-squared-error skill score

```
SS = 1 − MSE_model / MSE_climatology        (SS > 0: better than climatology)
```

They are given nationally and for three latitude zones: North (> 35.5° N), Steppe (33.5–35.5° N) and Sahara (< 33.5° N).

### Key findings

- **Climatology is a strong reference.** With no learning, the per-pixel climatology reaches a pooled test R² of 0.927 (NDVI), 0.945 (LST) and 0.624 (rainfall). Most of the pooled variance comes from stable spatial differences between pixels and from the seasonal cycle.
- **XGBoost is the only model with substantial positive skill.** Its skill is +0.19 for NDVI and +0.11 for rainfall. The largest gain is in the Steppe: +0.42 for NDVI and +0.32 for rainfall.
- **No learned model improves on climatology for LST**, in any zone.
- **Most predictable NDVI information is in its own past.** Other variables add 2–4 % of it. The main directed link is rainfall → NDVI, which is significant in 48 % of Steppe pixels after FDR control. Neighbouring pixels add only about 1.5–2 % explained variance for NDVI, and nothing measurable for LST or rainfall.

## Repository structure

```
.
├── 1-Data-Extraction-Pipeline/   # Satellite data acquisition and preprocessing
│   ├── 1_data_export.js          #   Google Earth Engine export (MOD13A3, MOD11A2, CHIRPS)
│   ├── 2_tif_to_parquet.ipynb    #   .tif → .parquet
│   └── 3_merge_years.ipynb       #   merge all years into one dataset
│
├── 2-Characterization/           # Predictability characterisation (executed notebooks)
│   ├── data_analysis_utils.py    #   shared config, cache and statistics helpers
│   ├── DA0-Data-Preparation-Audit-V4.ipynb                     # data audit, builds the cache and the climatology
│   ├── DA1-Variance-Decomposition-Forecastability-V4.ipynb     # spatial / seasonal / anomaly variance budget
│   ├── DA2-Cross-Variable-Dependence-V4.ipynb                  # cross-variable dependence, Granger tests
│   ├── DA3-Information-Transfer-Univariate-vs-Multivariate-V4.ipynb  # own-history vs. cross-variable information
│   ├── DA4-Temporal-Memory-Window-Length-V4.ipynb              # anomaly memory and input window length
│   ├── DA5-Spatial-Dependence-Temporal-vs-SpatioTemporal-V4.ipynb    # added information from neighbouring pixels
│   └── DA6-Nonstationarity-Shift-Observed-Degradation-V4.ipynb # train/test distribution shift
│
├── 3-Forecasting/                # Forecasting models
│   ├── Stationarity-Baseline-V4.ipynb   # seasonal persistence baseline
│   ├── XGBoost-V4.ipynb                 # 18 per-variable, per-step XGBoost regressors
│   ├── LSTM-V4.ipynb                    # joint stacked LSTM
│   └── ConvLSTM-V4.ipynb                # spatio-temporal ConvLSTM (64 × 64 patches)
│
├── data/                         # Algeria outline; the dataset goes here (see data/README.md)
└── paper/                        # Final manuscript, technical report and figures
```

## Dataset

| Variable | Source | Resolution | Description |
|----------|--------|------------|-------------|
| **NDVI** | MODIS MOD13A3 | 1 km, monthly | Vegetation state |
| **LST** | MODIS MOD11A2 (monthly aggregates) | 1 km, monthly | Land surface temperature |
| **Rainfall** | CHIRPS | 0.05°, bilinearly resampled to 1 km | Monthly precipitation |

- **Coverage:** Algeria. The grid is 2018 × 2301 cells, of which 2,521,080 are inside the country.
- **Period:** January 2002 – December 2024 (276 months).
- **Pre-processing:** low-quality observations are masked with the MODIS quality flags. Short gaps are filled with temporal cubic splines, and gaps longer than six months with spatial inverse-distance weighting.

The pre-processed dataset is too large for GitHub. **Download it from Google Drive:**

> 🔗 **[Pre-processed dataset (Google Drive)](https://drive.google.com/file/d/1MQfbxFSKBeqWUBwp1FDfZWzbzG59jRJL/view?usp=sharing)**

Place it at `data/parquet_time_series/merged/variables_merged_separate_columns.parquet`. You can also rebuild it from scratch with [`1-Data-Extraction-Pipeline`](1-Data-Extraction-Pipeline/README.md).

## Methodology

1. **Chronological split.** Training covers 2002–2020 (228 months), with 2019–2020 used for temporal validation and early stopping. The test period is 2021–2024 (48 months).
2. **Characterisation (`2-Characterization/`)**, using training data only:
   - variance decomposition into spatial, seasonal and anomaly components;
   - Granger tests and Gaussian information estimates (own history vs. other variables), with Benjamini–Hochberg FDR control at q = 0.05;
   - added information from neighbourhoods of 3 × 3, 17 × 17 and 65 × 65 pixels.
3. **Reference forecasts.** The per-pixel calendar-month climatology (computed in DA0, scored in DA1) and seasonal persistence (`Stationarity-Baseline-V4`).
4. **Learned models (`3-Forecasting/`).** Each uses 24 months of history to predict 6 months. The 2021–2024 test period is covered by 8 autoregressive blocks, seeded with the last 24 training months. Test observations are never fed back.
   - **XGBoost:** 18 regressors (3 targets × 6 steps), each with 72 lagged features. About 12.6 M training samples, 500 trees, depth 11, learning rate 0.05, 0.8 row and column subsampling.
   - **LSTM:** a stacked encoder with a residual projection and a shared head for the three variables; softplus output for rainfall.
   - **ConvLSTM:** two layers (32 and 64 channels, 3 × 3 kernels), about 263 k parameters, trained on 64 × 64 patches with a validity mask. 30 epochs, Adam at 0.002, about 8.2 GPU-hours on an RTX 5090.
5. **Evaluation.** MAE, RMSE, pooled R² and the skill score relative to climatology, nationally and per zone. Moran's I is computed on the residual fields.

## Running the code

### Requirements

- Python ≥ 3.10 with `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `matplotlib`, `xgboost`, `torch` and `jupyter`.
- `rasterio` and `geopandas` are needed only for the data extraction pipeline.
- A CUDA GPU. XGBoost is configured with `device="cuda"`, and the LSTM and ConvLSTM use CUDA mixed precision.
- Plenty of RAM (≥ 32 GB recommended) and disk (about 50 GB for intermediate arrays).

### Order and paths

The notebooks were developed and run on a Linux workstation, with the dataset stored outside the repository. Before running them, point them at your copy of the dataset:

- **`3-Forecasting/*.ipynb`:** set `CONFIG["data_path"]` in the configuration cell (cell 2).
- **`2-Characterization/*.ipynb`:** set the `DA_DATA_PATH` environment variable, or edit `CONFIG["data_path_candidates"]` in `data_analysis_utils.py`.

Run order:

1. `3-Forecasting/`: `Stationarity-Baseline-V4` → `XGBoost-V4` → `LSTM-V4` → `ConvLSTM-V4`. Each notebook writes its artifacts (predictions, metrics, models) to a sub-folder of its working directory: `Stationary-Baseline/`, `XGBoost/`, `LSTM/` and `ConvLSTM_patch64/`.
2. `2-Characterization/`: run **DA0 first**, because it builds the `DataAnalysis/cache/` used by the others. Then run DA1–DA6.
   - The model-skill section of DA1 (skill relative to climatology) and the forecast section of DA6 read the forecasting outputs from `../Stationary-Baseline/`, `../XGBoost/`, `../LSTM/` and `../ConvLSTM_patch*/`.
   - Adjust `MODEL_FILES` (DA1) and `PRED_PATHS` / `GT_PATH` (DA6) to point to `../3-Forecasting/<model>/` if you keep this folder layout. Missing prediction files are skipped with a `[skip]` message.

> **Note on notebook outputs.** The characterisation notebooks are included with their outputs. The forecasting notebooks were executed on other machines and are included as they are: some have no saved outputs (`ConvLSTM-V4` is partly executed). The results reported in the paper come from those runs.

## Acknowledgments

We gratefully acknowledge the **Algerian Space Agency (ASAL)** for data, technical expertise and computational support.

## License

This project is open-source and available for research and educational purposes.

## Contact

- Rayane Lalam: rayane.lalam@ensia.edu.dz, National School of Artificial Intelligence (ENSIA), Algiers
- Meziane Iftene (corresponding author): miftene@asal.dz, Agence Spatiale Algérienne (ASAL)
- Mohammed El Amin Larabi: malarabi@asal.dz, Agence Spatiale Algérienne (ASAL)
