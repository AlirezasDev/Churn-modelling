# Customer Churn Prediction & Streamlit App

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-red.svg)](https://streamlit.io/)
[![ML](https://img.shields.io/badge/Models-XGBoost%20%7C%20LightGBM%20%7C%20scikit--learn-orange.svg)]()

End-to-end tabular machine learning pipeline and interactive Streamlit web application for predicting customer churn (`Churn.csv`), comparing tree-based and linear classifiers.

## Problem & Dataset

- **Task:** Binary classification predicting whether a customer will churn based on demographic, account, and service attributes (`Churn.csv`).
- **Workflow:** Exploratory data analysis, preprocessing, model comparison, serialization (`joblib`), and live inference inside a Streamlit interface.

## Methodology & Pipeline

1. **Notebook Pipeline (`Project2.ipynb`):** Data loading, EDA, categorical encoding and feature scaling, train/test splitting, model training (`scikit-learn`, `xgboost`, `lightgbm`), evaluation, and model export.
2. **Interactive Dashboard (`app.py`, 484 lines):** Provides interactive EDA visualizations (`plotly`, `matplotlib`, `seaborn`), model metrics inspection, and single-customer churn risk prediction.

## Evaluation & Results

<!-- TODO: Add test-set ROC-AUC / F1 comparison table from executed Project2.ipynb and a screenshot of the Streamlit dashboard -->

## Tech Stack & Reproducibility

- `numpy>=1.24.0`, `pandas>=2.0.0`, `scipy>=1.10.0`
- `scikit-learn>=1.3.0`, `xgboost>=2.0.0`, `lightgbm>=4.0.0`, `joblib>=1.3.0`
- `streamlit>=1.28.0`, `plotly>=5.15.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0`

```bash
git clone https://github.com/AlirezasDev/Churn-modelling.git
cd Churn-modelling
pip install -r requirements.txt

# Launch the Streamlit web app
streamlit run app.py
```

To review or re-run the full training pipeline step by step, open `Project2.ipynb` in Jupyter.

## Project Structure

```text
Churn-modelling/
├── app.py                # Interactive Streamlit dashboard & prediction UI
├── Project2.ipynb        # End-to-end EDA, training & evaluation notebook
├── Churn.csv             # Customer churn dataset
├── .streamlit/           # Streamlit theme/runtime configuration
└── requirements.txt
```

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
