# Algeria Geospatial Data Processing

This repository contains scripts for exporting and processing geospatial data for Algeria, including rainfall, NDVI, and land surface temperature (LST) datasets.

## Setup and Data Processing

Follow these steps to set up and process the data:

### 1. Clone the Repository

```bash
git clone https://github.com/RayaneLalam/Desertification-Prediction
cd Desertification-Prediction
```

### 2. Export Data from Google Earth Engine

Run `1_data_export.js` in Google Earth Engine to export all necessary `.tif` files to your Google Drive.

**What this exports:**
- 3 variables (Rainfall, NDVI, LST)
- 23 years of data per variable
- **Total: 69 `.tif` files**

The files will be organized in three folders:
- `GEE_Exports_Algeria_Rainfall`
- `GEE_Exports_Algeria_NDVI`
- `GEE_Exports_Algeria_LST`

**Alternative:** If you prefer not to run the Google Earth Engine script, you can download the pre-exported `.tif` files from these links:

> 🔗 **[NDVI](https://drive.google.com/drive/folders/1vkoD3KOTUTUmP8Rav8LakU3p4eau0ONO)**
> 🔗 **[LST](https://drive.google.com/drive/folders/11NNhh1jHiAN0059e6xtAoHGWMdONkDnF)**
> 🔗 **[Rainfall](https://drive.google.com/drive/folders/1L0ExMio18YmhlV8Cr5JXS5jyafJqis9q)**


### 3. Download and Place the Exported Data

Download the three folders from Google Drive and place them in your local repository following this structure:

```
/data/
  ├── GEE_Exports_Algeria/
    ├── GEE_Exports_Algeria_Rainfall/
    ├── GEE_Exports_Algeria_NDVI/
    └── GEE_Exports_Algeria_LST/
```

### 4. Process the Data

Run the following Jupyter notebooks in order:

1. **`2_tif_to_parquet.ipynb`** - Converts `.tif` files to `.parquet` format
2. **`3_merge_years.ipynb`** - Merges all years into a single dataset

**Final output:** `/data/parquet_time_series/merged/variables_merged_separate_columns.parquet`

### Storage Considerations

⚠️ **Note:** Running the processing pipeline from scratch will create several temporary `.parquet` files before the final merge, which may require a significant amount of storage space.

**Alternative:** If you want to skip the data processing steps, you can download the final merged `.parquet` dataset directly:

> 🔗 **[Pre-processed dataset (Google Drive)](https://drive.google.com/file/d/1MQfbxFSKBeqWUBwp1FDfZWzbzG59jRJL/view?usp=sharing)**

Place it at `data/parquet_time_series/merged/variables_merged_separate_columns.parquet`.

## Questions or Issues?

If you encounter any problems or have questions, please open an issue in this repository.