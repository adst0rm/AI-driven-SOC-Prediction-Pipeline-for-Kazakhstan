## AI-driven SOC Prediction Pipeline for Kazakhstan

This repository provides a modular, end-to-end Python pipeline to replicate the methodology from the paper: “From Field to AI: Machine Learning Approaches to Predict Soil Organic Carbon ... in Kazakhstan.”

### Key Capabilities
- Acquisition hooks for open data sources:
  - SoilGrids 2.0 (soil properties, SOC baseline)
  - WorldClim v2.1 (bioclim) and ERA5 (evapotranspiration)
  - SRTM 30 m DEM
  - Sentinel-1/2 and Landsat-8 cloud-masked composites via Google Earth Engine (GEE)
- Harmonization to a common CRS and ~250 m resolution (SoilGrids grid)
- Feature engineering: NDVI, EVI, SAVI, LST (if provided), S1 VV/VH, slope/aspect/curvatures
- Feature management: correlation filtering (> 0.85), standardization, stratified splits (70/15/15)
- Model training/evaluation:
  - Decision Tree, Random Forest (scikit-learn)
  - Neural Network MLP (TensorFlow/Keras wrapper)
  - 10-fold CV on train, hyperparameter search
  - Metrics: R², RMSE, MAE across 4 scenarios (soil, climate, RS+topo, integrated)
- Deliverables:
  - Summary metrics table
  - Permutation importance of best integrated model
  - GeoTIFFs for SOC prediction over Kazakhstan and prediction uncertainty (RF std)

### Environment

1) Install Python 3.10+ and GDAL on your system (ensure `gdalinfo` works).

2) Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3) Authenticate Google Earth Engine (if using GEE composites):

```bash
earthengine authenticate
```

### Project Structure

```
soc_kz/
  __init__.py
  config.py
  pipeline.py
  utils/
    __init__.py
    raster.py
    io.py
  processing/
    __init__.py
    harmonize.py
  features/
    __init__.py
    indices.py
  data_acquisition/
    __init__.py
    soilgrids.py
    climate.py
    srtm.py
    gee.py
  modeling/
    __init__.py
    mlp_wrapper.py
    train.py
    evaluation.py
```

Data/output directories are configured in `soc_kz/config.py` and created at runtime:
- `data/raw`, `data/processed`, `data/stacks`, `models`, `outputs`, `logs`

### Usage

Run the end-to-end pipeline (download hooks, harmonize, features, train, evaluate, export):

```bash
python -m soc_kz.pipeline --run-all
```

Run selected stages only:

```bash
python -m soc_kz.pipeline --acquire --harmonize --features --train --apply
```

Outputs:
- Metrics table: `outputs/metrics_summary.csv`
- Best-model importance: `outputs/best_model_permutation_importance.csv`
- Predicted SOC GeoTIFF: `outputs/soc_prediction.tif`
- Prediction uncertainty GeoTIFF (RF std): `outputs/soc_prediction_std.tif`

### Notes
- This repository provides robust scaffolding and runnable core utilities. Network-dependent acquisition (SoilGrids/WorldClim/ERA5/GEE) requires valid API access and may need you to supply paths for previously downloaded rasters. See the docstrings in `data_acquisition/*` for guidance.
- Ensure you have sufficient disk space; national-scale rasters can be large.
- For reproducibility, seeds and folds are set in `config.py`.


