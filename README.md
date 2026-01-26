# AI-Driven Macroscopic Desertification Forecasting in Algeria

This repository contains the complete implementation of the research paper **"AI-Driven Macroscopic Desertification Forecasting: Benchmarking Deep Learning vs. Ensemble Methods at National Scale"**

## 📋 Overview

This study presents a macroscopic, national-scale analysis and prediction of desertification dynamics across Algeria using 23 years (2002–2024) of monthly satellite-derived indicators at 1 km resolution. We compare multiple machine learning approaches—Feed-Forward Neural Networks (FFNN), Long Short-Term Memory (LSTM), and Extreme Gradient Boosting (XGBoost)—to forecast three key environmental variables: NDVI (vegetation health), Land Surface Temperature (LST), and rainfall.

### Key Findings

- **XGBoost outperformed LSTM** across most forecasting horizons and variables
- **FFNN performed worst** among the tested architectures
- **Non-recurrent architectures** with proper temporal feature construction can surpass sequence-based deep learning at national scale
- Predictions enable spatially explicit mapping of desertification risk from 2024 to 2028

## 🗂️ Repository Structure

```
.
├── Data-Extraction-Pipeline/     # Satellite data acquisition and preprocessing
│   ├── 1_data_export.js          # Google Earth Engine export script
│   ├── 2_tif_to_parquet.ipynb    # Convert .tif files to .parquet format
│   ├── 3_merge_years.ipynb       # Merge multi-year datasets
│
├── data/                         # Processed geospatial data
│
├── time-based-models/            # Machine learning model implementations
│   ├── XGBoost.ipynb             # Extreme Gradient Boosting implementation
│   ├── LSTM.ipynb                # Long Short-Term Memory implementation
│   ├── FFNN.ipynb                # Feed-Forward Neural Network implementation
│   └── model-comparison.ipynb    # Model evaluation and comparison scripts
│
└── README.md                     # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Google Earth Engine account (for data extraction)
- Jupyter Notebook
- Required Python packages (see `requirements.txt` in each subdirectory)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/RayaneLalam/Desertification-Prediction.git
   cd Desertification-Prediction
   ```

2. **Set up the data pipeline**
   
   Follow the detailed instructions in `/Data-Extraction-Pipeline/README.md`:
   - Run `1_data_export.js` in Google Earth Engine to export 69 .tif files (3 variables × 23 years)
   - Download exported folders from Google Drive
   - Process data using `2_tif_to_parquet.ipynb` and `3_merge_years.ipynb`
   
   **Alternatively**, download the pre-processed final dataset to skip the extraction pipeline.

3. **Run the models**
   
   Navigate to `/time-based-models/` and follow the instructions for each model:
   - XGBoost: Tree-based ensemble with sliding window approach
   - LSTM: Stacked recurrent neural network for temporal dependencies
   - FFNN: Multi-output feed-forward network with regularization

## 📊 Dataset

The study utilizes three core environmental variables forming the "Desertification Triangle":

| Variable | Source | Resolution | Description |
|----------|--------|------------|-------------|
| **NDVI** | MODIS MOD13A3 | 1 km, monthly | Vegetation health and density |
| **LST** | MODIS MOD11A2 | 1 km, monthly | Land surface temperature (thermal stress) |
| **Precipitation** | CHIRPS | 1 km, monthly | Rainfall totals (resampled from 0.05°) |

**Coverage**: Algeria (≈2.38 million km²)  
**Time Period**: January 2002 – December 2024 (276 months)  
**Total Cells**: ~2.5 million pixels at 1 km resolution

## 🧪 Methodology

### Model Training
- **Training Period**: 2002–2020 (228 months)
- **Testing Period**: 2021–2024 (48 months)
- **Forecasting Horizon**: 2025–2028

### Evaluation Metrics
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

### Composite Degradation Score (CDS)

To assess desertification intensity, we developed a data-driven composite score integrating standardized trends:

```
CDS = α·Z_LST - β·Z_NDVI - γ·Z_Precipitation
```

Where weights (α, β, γ) are determined via PCA to reflect each variable's contribution to total variance. Pixels are classified into five trajectories: **Improving**, **Stable**, **Moderate Degradation**, **Strong Degradation**, and **Severe Degradation**.

## 📈 Results Summary

### Model Performance (2021–2024 Test Period)


XGBoost achieved superior performance for NDVI and rainfall prediction, while LSTM excelled at capturing smooth temporal patterns in LST. FFNN consistently underperformed across all variables.

## 🗺️ Desertification Forecasting

Using the best-performing models, we generated spatially explicit predictions for 2025–2028 and computed pixel-wise changes relative to 2024 baseline conditions. The resulting desertification risk maps identify vulnerable regions across Algeria's ecological gradient—from Mediterranean coastal zones to the hyper-arid Sahara.


## 🙏 Acknowledgments

We gratefully acknowledge the **Algerian Space Agency (ASAL)** for their crucial support, providing essential satellite data, technical expertise, and computational resources instrumental to this research.

## 📄 License

This project is open-source and available for research and educational purposes.

## 🔗 Links

- **Contact**: rayane.lalam@ensia.edu.dz

---

