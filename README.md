# Portugal Real Estate Price Prediction

**Live demo (web app):** https://real-estate-price-prediction-sofiiish.streamlit.app/

The project is deployed and ready to use: open the link above, fill in a property's characteristics, and get a predicted market value instantly, no setup or installation needed. (If the app has been idle, it may show a "wake up" button first, so just click it and wait a few seconds.)

**Live API:** https://real-estate-service-599002306349.europe-west1.run.app

## Context

We are working for **Portugal Real Estate Brokers**. Their goal is to identify **underpriced listings** — properties listed for less than their true market value — so they can buy them quickly and resell for a profit. To support this, we built a machine learning model that predicts a property's actual market value from its characteristics (location, size, rooms, condition, etc.). When the predicted value is meaningfully higher than the asking price, the listing is flagged as a potential buying opportunity. The model is deployed as a live API so predictions can be requested automatically whenever a new listing is published.

## What Was Done

1. **Data collection** — sourced residential property listings from [Real Estate Listings Portugal (Kaggle)](https://www.kaggle.com/datasets/luvathoms/portugal-real-estate-2024).
2. **Data cleaning** — scoped to residential properties, removed duplicates and invalid/implausible entries (e.g. negative areas, unrealistic price-per-m², room counts disproportionate to size). Missing values were handled deliberately: left as `NaN` with a `_missing` flag where genuinely uninformative to impute, and median-imputed (grouped by property type) where a sound estimate existed.
3. **Exploratory Data Analysis (EDA)** — statistical summaries, distribution and outlier checks, geographic and time-based visualizations, and correlation analysis (Pearson and Phik, to capture both linear and non-linear/categorical relationships).
4. **Statistical inference** — defined the target population and sample, fixed a significance level (α = 0.05), and formally tested several hypotheses (e.g. coastal vs. inland pricing, island vs. continental pricing, effect of construction year) using t-tests/z-tests with explicit H₀/H₁, assumption checks, and confidence intervals.
5. **Modeling** — trained and compared multiple machine learning models to predict `Price` from all other features, including baseline models, tree-based ensembles (XGBoost, LightGBM), hyperparameter tuning, ablation studies, and model selection based on cross-validated performance (MAPE/RMSLE, R²).
6. **Deployment** — packaged the final fitted model behind a FastAPI service, containerized it with Docker, and deployed it to Google Cloud Run as a public HTTPS endpoint.
7. **User interface** — built a Streamlit web app on top of the API, deployed on Streamlit Community Cloud, so anyone can request a prediction from a simple form instead of crafting `curl` requests.

## Best model
Best model: XGBoost (final tuned pipeline, evaluated on the held-out test set)

### — Best Hyperparameters

| Parameter | Value | What it controls |
|---|---|---|
| `n_estimators` | 800 | Number of boosting rounds (trees) |
| `max_depth` | 8 | Maximum depth of each tree |
| `learning_rate` | 0.05 | Step size shrinkage per boosting round |
| `subsample` | 1.0 | Fraction of rows sampled per tree |
| `colsample_bytree` | 0.6 | Fraction of features sampled per tree |
| `min_child_weight` | 5 | Minimum sum of instance weight needed in a leaf |
| `reg_alpha` | 0 | L1 regularization term on weights |
| `reg_lambda` | 0.1 | L2 regularization term on weights |

*Selected via hyperparameter tuning, optimizing for cross-validated MAPE.*

MAPE: 0.196 — on average, predictions are off by about 19.6% from the actual sale price
R²: 0.8523 — the model explains ~85.2% of the variance in property prices

XGBoost was selected over the linear-family baselines (Linear/Ridge/Lasso/KNN) and other tree-based models (LightGBM) after hyperparameter tuning, since it gave the best cross-validated MAPE.

## Project Structure

```
2sprint/
│
├── data/
│   └── portugal_listinigs.csv       # Raw dataset
│
├── deployment/
│   ├── app.py                       # FastAPI application (loads model.pkl, exposes /predict and /health)
│   ├── transformers.py              # Custom pipeline transformers (ColumnDropper, GroupMedianImputer)
│   ├── model.pkl                    # Final fitted model pipeline
│   ├── requirements.txt             # Pinned Python dependencies
│   ├── Dockerfile                   # Container build instructions
│   └── ui/
│       └── streamlit_app.py         # Streamlit web interface (calls the live API's /predict endpoint)
│
├── libs/
│   ├── modeling.py                  # Modeling helper functions (training, evaluation, tuning)
│   └── plots.py                     # Reusable plotting/visualization functions
│
├── project_cleaned.ipynb            # Main notebook: data cleaning, EDA, statistical inference, modeling
├── pyproject.toml                   # Project metadata and dependencies
├── uv.lock                          # Locked dependency versions (uv package manager)
└── README.md
```

## How to Test It

The model is already deployed and live — no setup needed, just an internet connection.

### 0. Try It in the Browser (easiest)

Open the web app: https://real-estate-price-prediction-sofiiish.streamlit.app/

Fill in the property's details (district, city, town, type, energy certificate, areas, rooms, etc.), click **Predict**, and the estimated price appears. Optional fields can be left empty.

Prefer the command line, or want to integrate the model into your own code? Use the API directly, as described below.

**Live API base URL:** https://real-estate-service-599002306349.europe-west1.run.app

### 1. Health Check

```bash
curl https://real-estate-service-599002306349.europe-west1.run.app/health
```
Expected: `{"status":"ok"}`

### 2. Prediction Request

```bash
curl -X POST https://real-estate-service-599002306349.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"District": "Lisboa", "City": "Cascais", "Town": "Cascais e Estoril", "Type": "House", "EnergyCertificate": "D", "TotalArea": 834.0, "NumberOfBathrooms": 10.0, "Parking": 0.0, "Floor": null, "ConstructionYear": 1976.0, "Garage": true, "Elevator": true, "NumberOfBedrooms": 9.0, "ConservationStatus": "Used", "LivingArea": 834.0, "LotSize": 1711.0, "BuiltArea": null, "PublishYear": null}'
```
Expected: a JSON response containing a `predicted_price_eur` field.

### 3. Testing with Your Own Data

Swap out the values in the JSON body above with any property's characteristics (matching the column names described earlier in this README) to get a live price prediction for it.

### 4. Sample Requests (real listings, with actual price for comparison)

These are real properties from the dataset — each includes its actual sale price so you can compare against the model's prediction.

**€3,980,000 — Cascais mansion**
```bash
curl -X POST https://real-estate-service-599002306349.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"District": "Lisboa", "City": "Cascais", "Town": "Cascais e Estoril", "Type": "House", "EnergyCertificate": "D", "TotalArea": 834.0, "NumberOfBathrooms": 10.0, "Parking": 0.0, "Floor": null, "ConstructionYear": 1976.0, "Garage": true, "Elevator": true, "NumberOfBedrooms": 9.0, "ConservationStatus": "Used", "LivingArea": 834.0, "LotSize": 1711.0, "BuiltArea": null, "PublishYear": null}'
```

**€260,000 — Lisboa apartment (Marvila)**
```bash
curl -X POST https://real-estate-service-599002306349.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"District": "Lisboa", "City": "Lisboa", "Town": "Marvila", "Type": "Apartment", "EnergyCertificate": "NC", "TotalArea": 76.0, "NumberOfBathrooms": 1.0, "Parking": 0.0, "Floor": null, "ConstructionYear": 1991.0, "Garage": false, "Elevator": false, "NumberOfBedrooms": 3.0, "ConservationStatus": null, "LivingArea": 76.0, "LotSize": null, "BuiltArea": null, "PublishYear": null}'
```

**€850,000 — Palmela house**
```bash
curl -X POST https://real-estate-service-599002306349.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"District": "Setúbal", "City": "Palmela", "Town": "Palmela", "Type": "House", "EnergyCertificate": "D", "TotalArea": 218.0, "NumberOfBathrooms": 4.0, "Parking": 0.0, "Floor": null, "ConstructionYear": 1974.0, "Garage": true, "Elevator": false, "NumberOfBedrooms": 4.0, "ConservationStatus": null, "LivingArea": 199.0, "LotSize": 2100.0, "BuiltArea": 272.74, "PublishYear": 2026.0}'
```

**€170,000 — Alhos Vedros house**
```bash
curl -X POST https://real-estate-service-599002306349.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"District": "Setúbal", "City": "Moita", "Town": "Alhos Vedros", "Type": "House", "EnergyCertificate": "D", "TotalArea": 190.0, "NumberOfBathrooms": 1.0, "Parking": 0.0, "Floor": null, "ConstructionYear": 1996.0, "Garage": false, "Elevator": false, "NumberOfBedrooms": 2.0, "ConservationStatus": null, "LivingArea": 120.0, "LotSize": 680.0, "BuiltArea": null, "PublishYear": 2024.0}'
```

**€89,000 — Elvas apartment**
```bash
curl -X POST https://real-estate-service-599002306349.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"District": "Portalegre", "City": "Elvas", "Town": "Assunção, Ajuda, Salvador e Santo Ildefonso", "Type": "Apartment", "EnergyCertificate": "F", "TotalArea": 86.0, "NumberOfBathrooms": 1.0, "Parking": 0.0, "Floor": null, "ConstructionYear": 1951.0, "Garage": false, "Elevator": false, "NumberOfBedrooms": 3.0, "ConservationStatus": "Good condition", "LivingArea": 86.0, "LotSize": null, "BuiltArea": null, "PublishYear": null}'
```

Given the model's MAPE (~0.196), expect predictions to typically land within roughly ±20% of the actual price — a prediction wildly off (2x+, or negative) would point to a real bug rather than normal model error.

### Optional: Run Locally with Docker

If you'd rather test against a local copy instead of the live endpoint:

```bash
cd deployment
docker build -t real-estate-model .
docker run -p 8080:8080 real-estate-model
```

Then run the same `curl` commands above, replacing the live URL with `http://localhost:8080`. Stop the container with `Ctrl+C` when done.

### Optional: Run the Web App Locally

```bash
pip install streamlit requests
streamlit run deployment/ui/streamlit_app.py
```

By default, the app calls the live API, so no local API is needed.
