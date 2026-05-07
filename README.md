# MindTrack Pro - Mental Health Risk Predictor

MindTrack Pro is a Streamlit-based machine learning application that predicts mental health risk as `Low`, `Moderate`, or `High` from personal, work, lifestyle, mental health history, and social support inputs.

The project includes a synthetic dataset generator, preprocessing pipeline, trained classical ML models, a PyTorch MLP, model evaluation utilities, and explainability visualizations for both global and local feature impact.

> This project is for educational and research purposes only. It is not a medical diagnosis tool and should not be used as a replacement for advice from qualified mental health professionals.

## Features

- Interactive Streamlit dashboard for personal risk assessment
- Risk classes: Low, Moderate, and High
- Multiple models:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - MLP with PyTorch
  - Soft-voting ensemble in the app
- Local prediction explanations showing top risk drivers
- Global model insights and feature importance plots
- Persistent local prediction history in `history/user_history.json`
- Synthetic dataset generation for reproducible experimentation
- Preprocessing artifacts saved for consistent training and inference

## Project Structure

```text
.
├── app.py                       # Streamlit application
├── generate_dataset.py          # Synthetic dataset generator
├── preprocess.py                # Feature engineering and train/test split
├── train_model.py               # Model training and evaluation
├── calculate_metrics.py         # Prints saved-model metrics
├── check_model.py               # Quick model/pipeline check helper
├── explainability.py            # Local and global explanation utilities
├── data/
│   └── mindtrack_dataset.csv
├── artifacts/
│   ├── mindtrack_pipeline.pkl
│   ├── feature_names.json
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   ├── y_test.csv
│   ├── scaler_robust.pkl
│   └── scaler_standard.pkl
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── mlp.pth
└── history/
    └── user_history.json
```

## Tech Stack

- Python
- Streamlit
- pandas and NumPy
- scikit-learn
- imbalanced-learn SMOTE
- XGBoost
- PyTorch
- Plotly
- Matplotlib
- joblib

## Setup

1. Clone the repository:

```bash
git clone <your-repository-url>
cd MentalHealthRiskPredictor-master
```

2. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install streamlit pandas numpy scikit-learn imbalanced-learn xgboost torch plotly matplotlib joblib tqdm tabulate
```

## Run the Application

```bash
streamlit run app.py
```

Open the local Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Rebuild the Dataset, Artifacts, and Models

The repository already contains generated data, preprocessing artifacts, and trained models. To regenerate everything from scratch:

1. Generate the synthetic dataset:

```bash
python generate_dataset.py
```

2. Preprocess the dataset:

```bash
python preprocess.py
```

3. Train all models:

```bash
python train_model.py
```

4. View saved-model metrics:

```bash
python calculate_metrics.py
```

## How It Works

1. `generate_dataset.py` creates a synthetic dataset with demographic, work, lifestyle, social, and mental health history features.
2. `preprocess.py` handles missing values, boolean mapping, feature engineering, categorical encoding, scaling, and train/test splitting.
3. `train_model.py` applies SMOTE to the training set, trains four models, evaluates them, and saves model artifacts.
4. `app.py` loads saved models and artifacts, collects user input, preprocesses it to match the training pipeline, predicts risk, and displays explanations.
5. `explainability.py` provides local feature impact, global feature importance, signed global impact, and visualization helpers.

## Notes on Data and Privacy

- The included dataset is synthetic and generated locally.
- User assessment history is stored locally in `history/user_history.json`.
- The app does not send user input to an external API.

## Important Disclaimer

MindTrack Pro is a machine learning demonstration project. Mental health risk prediction is sensitive and complex, and model outputs can be incomplete or wrong. For urgent concerns, contact local emergency services or a qualified mental health professional.
