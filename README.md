# UHC Insight Dashboard

A machine-learning dashboard for analysing county-level health financing in Kenya. Upload a dataset, and the app trains models automatically, then lets you query the data, explore charts, forecast trends and test what-if scenarios.

> **Data notice:** The included sample dataset is **synthetic**. It mirrors the structure of real public sources (Controller of Budget reports, KHIS/DHIS2, KDHS, SHA) but the values are simulated. Results are illustrative and must not be used for policy conclusions. Replace it with real data via the upload button.

## Why this project

Health financing teams need to see where money is spent, whether it converts into outcomes, and which counties need attention. This tool turns county budget, execution and service-coverage data into decision-ready views without requiring users to write code.

## Features

- **Upload and analyse:** CSV or Excel upload, with automatic cleaning, validation and model training.
- **Query builder:** filter by county, region, year range, metric and value thresholds, with a high-risk-only toggle. Results appear as KPI cards, a trend line, a top-counties bar chart, an X-vs-Y scatter plot and a downloadable table.
- **Driver analysis:** Random Forest regression shows which financing and input factors are associated with the UHC service coverage index.
- **Risk flagging:** a classifier estimates the probability of poor budget execution (low absorption or high pending bills) for each county-year.
- **County archetypes:** KMeans clustering with a PCA view groups counties with similar financing profiles.
- **Efficiency view:** ranks counties that outperform or underperform what their financing predicts.
- **Forecasting:** linear-trend projections with a 95% band, for any county or the national average.
- **What-if scenarios:** adjust levers such as health budget share, SHA enrolment and staffing, and see the estimated effect on coverage and risk.

## Tech stack

- **Backend:** Python, Flask, pandas, NumPy
- **Machine learning:** scikit-learn (RandomForest, RidgeCV, KMeans, PCA, LinearRegression)
- **Frontend:** HTML, CSS, vanilla JavaScript, Chart.js

## Project structure

```
chai_health_app/
├── app.py                  # Flask routes, data prep, ML training, scenarios
├── requirements.txt
├── templates/
│   └── index.html          # Single-page UI
└── data/
    └── kenya_county_health_financing_synthetic.csv
```

## Getting started

**Requirements:** Python 3.10 or newer.

```bash
git clone [your-repo-url]
cd chai_health_app

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser. The sample dataset loads automatically.

## Using your own data

Your file needs at least two columns:

| Column | Example | Notes |
|---|---|---|
| `county` | Nakuru | Text |
| `fiscal_year` | 2022/23 | Four-digit year is read from the start |

All other numeric columns are detected automatically. For the full modelling experience, include the columns defined at the top of `app.py`:

- `uhc_service_coverage_index` (regression target)
- `budget_execution_risk` (0/1 target; derived from `absorption_rate_pct` and `pending_bills_pct_of_health_budget` if missing)
- Financing, input and outcome indicators (see `OUTCOME_COLS`, `CLUSTER_COLS` and `LEVERS`)

If your column names differ, edit the constants at the top of `app.py`. Models that lack the required columns are skipped, and the app shows a warning.

## Modelling approach

| Task | Method | Notes |
|---|---|---|
| Driver analysis | Random Forest regression | Predicts the UHC coverage index from financing and input variables |
| Risk flagging | Random Forest classifier | Balanced class weights; evaluated with ROC AUC |
| Archetypes | KMeans (k=4) + PCA | County-level averages, standardised |
| What-if | Random Forest + Ridge | Ridge gives a smoother directional estimate |
| Forecast | Linear trend | 95% band from historical residuals |

**Practices used to keep results credible**

- **Leakage control:** outcome indicators are excluded from the regression inputs, and absorption and pending-bill variables are excluded from the risk model, because they define its target.
- **Honest evaluation:** residuals, risk scores and scatter plots use cross-validated predictions, so each row is predicted by a model that did not train on it.
- **Missing values:** handled with median imputation inside the model pipeline.

**Results on the synthetic sample (329 rows):** regression R² of about 0.75 (cross-validated) and risk-model AUC of about 0.74. These reflect relationships built into the simulated data and are not real-world findings.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/upload` | Upload a CSV/Excel file and train models |
| GET | `/api/meta` | Counties, years, metrics and available levers |
| GET | `/api/query` | Filtered rows, KPIs and chart data |
| GET | `/api/models` | Model metrics, importances, clusters and rankings |
| GET | `/api/forecast` | Trend projection for a county and metric |
| POST | `/api/whatif` | Scenario estimate for a county |

## Limitations

- Sample data is synthetic; real data will be noisier and less clean.
- What-if outputs show associations learned from the data, not causal effects.
- Forecasts are simple linear trends, not official budget projections.
- The app keeps data in memory in a single process. It is a single-user demo and not production-ready: there is no authentication, database or background job queue.
- Run with a single worker if deployed (for example `gunicorn app:app --workers 1`).

## Roadmap

- Replace the synthetic dataset with real public data (Controller of Budget, KHIS, KDHS, SHA)
- Export a one-click policy brief (PDF or Word) from the model outputs
- Add SHAP explanations for individual counties
- Use ARIMA or Prophet for forecasting
- Persist datasets and trained models in a database
- Add automated tests and CI

## Data sources for real analysis

- Controller of Budget county budget implementation review reports
- National and County Treasury budget documents
- Kenya Health Information System (KHIS / DHIS2)
- Kenya Demographic and Health Survey (KDHS)
- Kenya National Bureau of Statistics (KNBS)
- Kenya National Health Accounts
- Social Health Authority (SHA) reporting

## Author

[Your name] · [LinkedIn or portfolio link] · [email]

## License

[MIT License, or your choice]
