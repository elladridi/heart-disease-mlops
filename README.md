# Heart Disease Prediction MLOps Project

This course project demonstrates a machine-learning workflow for predicting
the `HeartDisease` target from 11 clinical measurements in `heart.csv`. It
automates the workflow with Prefect, tracks experiments and models with MLflow,
and exposes predictions through a FastAPI service that can run in Docker.

This is a learning demonstration, not a medical diagnostic tool.

## Pipeline steps

1. **Data preparation:** Remove duplicate rows, treat zero `Cholesterol` and
   `RestingBP` values as missing, split the data into training and test sets,
   and preprocess features.
2. **Model training:** Train a Random Forest classifier in a scikit-learn
   pipeline.
3. **Evaluation:** Report accuracy, precision, recall, F1, ROC-AUC, and a
   confusion matrix on held-out data. Recall is a key metric because missed
   positive cases matter.
4. **Save and load:** Save the preprocessing and model pipeline, then load it
   for evaluation or prediction.
5. **Experiment tracking:** Use MLflow to log training runs, metrics, and
   model artifacts.
6. **Workflow automation:** Use Prefect to run the project workflows and code
   checks.
7. **Prediction API:** Accept the 11 input features as JSON at `POST /predict`
   and return a prediction and heart-disease probability.
8. **Docker:** Package the FastAPI service and MLflow model in a Docker image.

The dataset is based on the Heart Failure Prediction Dataset by fedesoriano
on Kaggle (CC0).

## Setup in WSL

```bash
cd ~/ml_project
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
