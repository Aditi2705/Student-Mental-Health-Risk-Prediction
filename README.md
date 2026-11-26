# Student Mental Health Risk Prediction System

A Streamlit web application that estimates a student's mental health risk level
(Low, Moderate or High) from ten academic, lifestyle and support-related inputs.

> **Disclaimer:** this is an educational screening and awareness tool. It is not
> a medical diagnosis system, has not been clinically validated, and does not
> replace a qualified mental health professional.

## Features

- Risk prediction with a trained Logistic Regression model
- Per-prediction explanations using SHAP
- Personalised well-being recommendations
- Local assessment history (SQLite) with a trend chart and comparison, grouped
  by an anonymous ID

## Setup

Python 3.11 is recommended.

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The model was saved with scikit-learn 1.7.2. To avoid a version warning when it
loads, install that version: `pip install scikit-learn==1.7.2`.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface and prediction flow |
| `explainability.py` | SHAP explanations |
| `recommendations.py` | Recommendation rules and ranking |
| `database.py` | SQLite assessment history |
| `mental_health_model.pkl` | Trained model |
| `Student_Dataset.csv` | Dataset, also used as SHAP background data |
| `project.ipynb` | Data analysis and model experiments |

The history database (`mental_health.db`) is created on first run and is not
part of the repository.
