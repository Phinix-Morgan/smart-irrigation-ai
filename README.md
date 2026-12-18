# IrriSmart AI

**Predict irrigation need, estimate water demand and characterize agricultural fields from soil, weather and farm measurements.**

IrriSmart AI is a Flask-based machine learning demonstration that combines three trained models: a LightGBM classifier for irrigation need (Low, Medium or High), a Random Forest regressor for estimated water depth in millimeters, and a K-Means model for field segmentation. An interactive dashboard presents predictions, model diagnostics and illustrative irrigation recommendations.

[Getting started](#getting-started) · [Prediction modes](#prediction-modes) · [Models and evaluation](#models-and-evaluation) · [Retraining](#retraining)

> [!IMPORTANT]
> Water-demand regression uses a generated proxy target rather than measured irrigation demand. This is a research/learning prototype, not a validated agronomic scheduling or irrigation-control system.

## Capabilities

| Capability | Implementation |
| --- | --- |
| Irrigation classification | LightGBM predicts Low, Medium or High, plus class probabilities. |
| Water depth estimation | Random Forest predicts a proxy water requirement in mm. |
| Field segmentation | StandardScaler and K-Means assign one of three clusters. |
| Full-field analysis | Combines model outputs with rule-based risk, recommendations and a seven-day schedule. |
| Model diagnostics | Displays classification report, cross-validation scores, regression metrics, feature importance, PCA and cluster plots. |
| Pretrained inference | Loads six serialized artifacts at startup without training. |

## Getting started

### Prerequisites

- Git (or download the repository ZIP).
- Python 3.11 recommended for the repository's pinned scientific-library versions.
- pip and Python's `venv` module, or equivalent virtual environment tooling.
- Modern browser. External frontend assets may need internet access.
- Linux may require the OpenMP runtime (for example, `libgomp1` on Debian/Ubuntu) for LightGBM; macOS may require `libomp`.

No API keys, GPU, external database, live weather feed, or training dataset download is needed for inference with the committed artifacts.

### 1. Clone the repository

```bash
git clone https://github.com/Phinix-Morgan/smart-irrigation-ai.git
cd smart-irrigation-ai
```

### 2. Create a virtual environment

Linux/macOS (with Python 3.11 installed):

```bash
python3.11 -m venv venv
source venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

> [!WARNING]
> The committed `requirements.txt` currently contains the malformed version specifier `gunicorn==21.2.`. A direct pip install will fail. The following commands create a local corrected requirements copy, leaving the tracked file unchanged.

```bash
python -c "from pathlib import Path; p=Path('requirements.txt'); Path('requirements.local.txt').write_text(p.read_text().replace('gunicorn==21.2.', 'gunicorn==21.2.0'))"
python -m pip install --upgrade pip
python -m pip install -r requirements.local.txt
```

The same commands work in the activated PowerShell environment. Do not commit the temporary requirements copy.

### 4. Start the application

```bash
python app.py
```

Open **[http://localhost:5000](http://localhost:5000)**. The loader imports the six artifacts from `ml/saved_model/`. Check the terminal for the successful model-loading message. If loading fails, the landing page may still render, but model-dependent routes will not be available.

Press `Ctrl+C` to stop the server.

## Prediction modes

### Quick Predict

1. Navigate to **Quick Predict** (`/predict`).
2. Enter the numerical measurements and select categorical field characteristics. Sample data is available in the interface.
3. Submit the form to see the irrigation class, the three class probabilities, and the estimated water depth (mm).

### Field Prediction

Navigate to **Field Prediction** (`/field-predict`) for the same core outputs, supplemented with a cluster label, risk category, model-wide feature importance, heuristic weekly schedule, and rule-based recommendations.

The field page also displays volume and cost estimates; their current calculations are illustrative and require correction before practical use.

### Model inputs

The supplied metadata identifies 19 model features: 11 numerical inputs and eight label-encoded categorical inputs.

| Numerical field | Unit |
| --- | --- |
| `Soil_pH` | pH |
| `Soil_Moisture` | % |
| `Organic_Carbon` | % |
| `Electrical_Conductivity` | dS/m |
| `Temperature_C` | °C |
| `Humidity` | % |
| `Rainfall_mm` | mm |
| `Sunlight_Hours` | hours |
| `Wind_Speed_kmh` | km/h |
| `Field_Area_hectare` | ha |
| `Previous_Irrigation_mm` | mm |

Categorical inputs: `Soil_Type`, `Crop_Type`, `Crop_Growth_Stage`, `Season`, `Irrigation_Type`, `Water_Source`, `Mulching_Used`, and `Region`.

Dropdown options are derived from the saved encoders. Input conversion currently substitutes zero for missing or invalid numeric values and unknown categories; use complete, valid inputs rather than relying on those defaults.

## Models and evaluation

```mermaid
flowchart TD
    A[Field measurements and categories] --> B[Numeric conversion and label encoding]
    B --> C[LightGBM classifier]
    B --> D[Random Forest regressor]
    B --> E[Eight clustering features]
    E --> F[StandardScaler]
    F --> G[K-Means k=3]
    C --> H[Irrigation class and probabilities]
    D --> I[Proxy water depth]
    G --> J[Field cluster]
    H --> K[Flask prediction views]
    I --> K
    J --> K
```

| Model | Training configuration |
| --- | --- |
| LightGBM classifier | 200 estimators, learning rate 0.05, max depth 6; stratified 80/20 split; five-fold accuracy cross-validation. |
| Random Forest regressor | 100 trees; 80/20 split; target is generated water-depth proxy. |
| K-Means | Three clusters; standardization of eight numerical features; fits a random sample of 3,000 rows. PCA is used for visualization. |

### Recorded evaluation

The checked-in [state metadata](ml/saved_model/state_meta.pkl) records 10,000 training-dataset rows, 19 input features and 2,000 held-out classification samples. Class counts for the full dataset are Low: 5,864; Medium: 3,800; High: 336.

| Metric | Recorded value |
| --- | ---: |
| LightGBM test accuracy | 99.85% |
| Five-fold mean accuracy | 99.69% |
| Five-fold accuracy standard deviation | 0.04 percentage points |
| Random Forest R² | 0.9302 |
| Random Forest RMSE | 3.2841 mm |
| Random Forest MAE | 2.3036 mm |

These are saved results, not independently reproduced scores or evidence of field performance. Preprocessing in the script performs median filling and categorical encoding before splitting, so the evaluation is not a fully isolated preprocessing benchmark.

<details>
<summary>Recorded training diagnostics</summary>

![Saved model evaluation and clustering summary](static/images/final_summary_dashboard.png)

</details>

## Retraining

The repository includes pretrained artifacts and generated plots, but **does not include the training CSV**. The source dataset is expected at `uploads/irrigation_prediction.csv` by default.

Obtain the original compatible dataset separately or prepare a CSV containing the 11 numeric features, expected categoricals, and `Irrigation_Need` labels (Low, Medium, High). Use at least 3,000 valid rows for the clustering sampling step and enough examples of each class for stratification and cross-validation.

From the activated environment:

```bash
python train_and_save.py path/to/irrigation_prediction.csv
```

Or place the CSV in `uploads/` and run `python train_and_save.py`.

The script cleans numeric missing values, fits per-column label encoders, trains/evaluates the models, and exports artifacts and plots. The regression target is generated as a function of irrigation class, temperature, rainfall, soil moisture and Gaussian noise, clipped to a minimum of 5 mm. It is not an observed ground-truth volume.

Output files in `ml/saved_model/`:

| Artifact | Purpose |
| --- | --- |
| `classifier.pkl` | LightGBM model |
| `regressor.pkl` | Random Forest model |
| `kmeans.pkl` | Field clustering model |
| `scaler.pkl` | Clustering feature standardization |
| `encoders.pkl` | Per-feature categorical encoders |
| `state_meta.pkl` | Feature ordering, target mapping, metrics and plot paths |

Plots are written to `static/images/`. Restart the server after training. Only load trusted joblib files; deserialization can execute code.

## Routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Project overview |
| GET | `/dashboard` | Model and dataset metrics |
| GET, POST | `/predict` | Quick prediction form and HTML result |
| GET, POST | `/field-predict` | Extended field analysis form and HTML result |
| GET | `/analysis` | Detailed saved plots and diagnostics |
| GET | `/about` | Project information |
| GET | `/api/metrics` | JSON model/cluster metrics, or 503 when models are unavailable |

To confirm model readiness and retrieve recorded metrics:

```bash
curl -i http://localhost:5000/api/metrics
```

The prediction routes consume HTML form submissions and render templates, not a JSON inference API.

## Deployment

The included Flask development launcher enables debug mode. For a WSGI server on Linux/macOS, use the installed Gunicorn dependency:

```bash
gunicorn --workers 2 --bind 127.0.0.1:5000 app:app
```

Keep the model artifacts, templates, static assets, and compatible dependencies together. The repository does not currently include a Dockerfile or cloud deployment manifest.

Before exposing this application publicly, replace the hardcoded Flask secret with secure configuration, disable debug, implement input validation and suitable security/monitoring controls.

## Repository structure

```text
smart-irrigation-ai/
├── app.py                     # Flask routes and full-field analysis
├── train_and_save.py          # Training, evaluation, plots and export
├── ml/
│   ├── model.py               # Startup model loading and quick inference
│   └── saved_model/           # Six committed inference artifacts
├── templates/                 # Dashboard, prediction and analysis pages
├── static/
│   ├── css/                   # Application styling
│   ├── js/                    # Browser interactions
│   └── images/                # Generated evaluation plots
└── requirements.txt
```

## Troubleshooting and limitations

- **Installation fails:** use the corrected local requirements copy described above; check the Python version and OpenMP library.
- **Model not loaded:** check all six artifacts, pinned dependency versions and startup logs. Retrain only if you have a compatible dataset.
- **Inconsistent field estimates:** verify input units and categories. The volume conversion currently multiplies depth in mm by area in ha by 10 (cubic meters) but labels the value as liters. The cost calculation depends on that value.
- **Unreliable recommendations:** schedules and risk levels are heuristics, cluster names are assigned manually, and feature importance is global rather than a per-prediction explanation. The landing-page water card combines MAE and RMSE, not observed average water use.

There is no live sensor ingestion, irrigation actuation, external weather integration, or validated water-saving outcome. Independent agronomic validation is necessary before using the predictions for real irrigation decisions.

## License

The previous project documentation declared MIT; no standalone license file is present in this repository.
