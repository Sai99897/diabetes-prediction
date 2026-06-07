# Diabetes Prediction — Case Study

Merged **Pima Indians** + **iammustafatz** diabetes datasets with a Flask API, React dashboard, live prediction, ROC/PR curves, and CSV/PDF export.

## Screenshots

### Train models — compare metrics & ROC-AUC

![Train models dashboard — model comparison, splits, and ROC-AUC bar chart](output/images/dashboard1.png)

### Live prediction — patient risk score

![Live prediction — patient form and diabetes risk assessment](output/images/dashboard2.png)

## Project structure

```
Case_Study_AI_Project/
├── backend/                 # Flask API + ML pipeline
│   ├── app.py               # REST API (train, predict, export)
│   ├── diabetes_pipeline.py # Offline training pipeline
│   └── export_report.py     # PDF report generator
├── frontend/                # React + Vite dashboard
│   └── src/App.jsx
├── data/                    # CSV datasets
├── output/images/           # Pipeline plots (EDA, model comparison, etc.)
├── scripts/                 # Convenience run scripts
├── requirements.txt
└── SETUP.txt
```

## Features

- Train 10 ML models with configurable train/val/test splits
- Live patient risk prediction
- ROC & precision–recall curve comparison
- Export metrics (CSV) and reports (PDF)

## Quick start

### 1. Clone

```bash
git clone https://github.com/YOUR_USERNAME/Case_Study_AI_Project.git
cd Case_Study_AI_Project
```

### 2. Python API (terminal 1)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd backend && python app.py
```

API: http://127.0.0.1:5000 — health: http://127.0.0.1:5000/health

### 3. React UI (terminal 2)

```bash
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173

## Data sources

| File | Source |
|------|--------|
| `data/pima_diabetes_dataset.csv` | [Pima Indians (Kaggle)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) |
| `data/diabetes_prediction_dataset.csv` | [iammustafatz (Kaggle)](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) |

## Offline pipeline

Generates evaluation plots in `output/images/`:

```bash
source .venv/bin/activate
cd backend
python diabetes_pipeline.py
```

See `SETUP.txt` for full setup notes.
