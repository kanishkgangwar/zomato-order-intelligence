# Zomato Order Intelligence Platform

## Project Overview

An end-to-end machine learning and artificial intelligence platform for food delivery order intelligence, customer analytics and automated customer support.

## Project Objectives

- Predict estimated delivery time.
- Predict order cancellation risk.
- Perform customer segmentation.
- Detect abnormal orders.
- Recommend restaurants.
- Build a RAG-based customer support assistant.
- Deploy machine learning models using FastAPI.
- Implement monitoring, data drift detection and responsible AI practices.

## Technology Stack

Python, Pandas, NumPy, SciPy, Scikit-learn, FastAPI, Transformers, ChromaDB, Docker and Git.

## Project Modules

- Part A: Data Foundation and Statistical Audit
- Part B: Predictive Modelling
- Part C: Customer Intelligence
- Part D: AI Support Assistant
- Part E: Serving, MLOps and Responsible AI

## Project Status

Initial project setup and development in progress.


## Dataset Documentation

The project uses a synthetic food delivery dataset generated using the provided `data/generate_data.py` script.

### Data Dictionary — orders.csv

| Column Name | Data Type | Description |
|---|---|---|
| order_id | String/ID | Unique identifier of an order |
| customer_id | String/ID | Identifier of the customer |
| restaurant_id | String/ID | Identifier of the restaurant |
| order_ts | Datetime | Date and time of order placement |
| city | Categorical | City where the order was placed |
| weather | Categorical | Weather conditions during delivery |
| items | Integer | Number of items ordered |
| order_value_inr | Float | Total order value in Indian rupees |
| distance_km | Float | Delivery distance in kilometres |
| prep_time_min | Float | Food preparation time in minutes |
| rider_load | Numeric | Delivery rider workload |
| payment_mode | Categorical | Payment method used by the customer |
| delivery_time_min | Numeric | Actual delivery time in minutes |
| cancelled | Binary | Indicates whether the order was cancelled |

### Dataset Files

| File Name | Description |
|---|---|
| orders.csv | Raw food delivery order records |
| restaurants.csv | Restaurant characteristics and ratings |
| customers.csv | Customer behavioural characteristics |
| interactions.csv | Customer-restaurant rating interactions |
| tickets.csv | Customer support complaints and categories |
| help_center.json | Knowledge base for the customer support assistant |
| golden_set.json | Evaluation questions for the support assistant |
| anomaly_truth.csv | Ground truth for injected abnormal orders |





## Part A — Data Foundation and Statistical Audit

Part A implements data cleaning, validation, stratified train-test splitting, training-only outlier flagging and missing-value imputation.

The statistical audit includes Pandas dataset merging and aggregation, NumPy-based verification, skewness analysis, Pearson correlation, data-quality assessment, hypothesis testing and confidence interval estimation.

### Reproduction Commands (Windows CMD)

Run the following commands from the project root:

```cmd
set PYTHONPATH=.
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partA_statistical_audit.py
```

### Generated Outputs

| File | Description |
|---|---|
| data/train.csv | Non-imputed training dataset |
| data/test.csv | Non-imputed test dataset |
| data/train_imputed.csv | Imputed training dataset |
| data/test_imputed.csv | Imputed test dataset |
| reports/partA_data_audit.md | Complete data-cleaning and statistical audit report |

### Implementation Modules

| Module | Purpose |
|---|---|
| src/cleaning.py | Data cleaning, validation, outlier flagging and imputation |
| src/analysis.py | Pandas aggregation, NumPy verification and exploratory analysis |
| src/statistical_tests.py | Hypothesis testing and confidence interval estimation |

All preprocessing parameters are learned exclusively from the training dataset to prevent data leakage. The test dataset is reserved for subsequent model evaluation.


## Part B — Stage 1: Delivery-Time Prediction

The ETA prediction system uses a shared feature engineering and preprocessing pipeline to estimate delivery time in minutes.

Seven regression model families were evaluated: Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest and XGBoost.

Model selection uses five-fold cross-validation with random seed 42. The held-out test dataset is reserved for final evaluation.

### Reproduction Commands

Run from the repository root using Windows CMD:

```cmd
set PYTHONPATH=.
python scripts/partB_eta.py
python scripts/partB_eta_final.py
```

### Generated Outputs

| File | Description |
|---|---|
| src/features.py | Shared feature engineering and preprocessing |
| src/eta_model.py | Regression evaluation utilities |
| experiments/experiment_log.csv | Model configurations and evaluation metrics |
| reports/partB_eta_model.md | Complete ETA model evaluation report |
| models/eta_pipeline.joblib | Final trained ETA prediction pipeline |

The final pipeline includes feature engineering, imputation, scaling, categorical encoding and the selected regression estimator. The saved model is verified by reloading it and comparing predictions.


## Part B — Stage 2: Cancellation-Risk Classification

The cancellation-risk system identifies orders that are likely to be cancelled using binary classification.

Five classification approaches are evaluated:

- Default Logistic Regression
- Class-weighted Logistic Regression
- Logistic Regression with SMOTE
- Class-weighted Random Forest
- Weighted XGBoost

Model selection uses stratified five-fold cross-validation with average precision as the primary metric.

The classification threshold is optimised using out-of-fold training probabilities and business costs of INR 120 per false negative and INR 15 per false positive.

SHAP is used to explain global feature importance and individual XGBoost risk predictions. SHAP additivity is verified numerically against raw model outputs.

### Reproduction Commands

Run from the repository root using Windows CMD:

```cmd
set PYTHONPATH=.
python scripts/partB_cancel.py
python scripts/partB_cancel_final.py
```

### Generated Outputs

| File | Description |
|---|---|
| src/cancel_model.py | Classification and evaluation utilities |
| scripts/partB_cancel.py | Classifier comparison and decision tree analysis |
| scripts/partB_cancel_final.py | Threshold optimisation and SHAP |
| reports/partB_cancel_risk.md | Cancellation-risk evaluation report |
| models/cancel_pipeline.joblib | Final classification pipeline |
| models/cancel_threshold.json | Optimised decision threshold |

The final classification pipeline and threshold are verified by reloading the saved artifacts and comparing predictions.


## Part B — Stage 3: Neural Network Challenger

A PyTorch multilayer perceptron was implemented with two hidden layers of 64 and 32 neurons, batch normalisation, weighted binary cross-entropy, Adam optimisation, learning-rate scheduling and early stopping.

The neural network uses the fitted Stage 2 preprocessing and is compared against the selected cancellation-risk classifier using PR-AUC, precision, recall and operating cost.

### Part C — Customer Intelligence

Part C implements K-Means customer segmentation, Dunn index evaluation, principal component analysis, anomaly detection using three methods, and item-based collaborative filtering for restaurant recommendations.

### Reproduction Commands

```cmd
set PYTHONPATH=.
python scripts/partB_neural.py
python scripts/partC_customer_intelligence.py
```

### Generated Outputs

| File | Description |
|---|---|
| models/cancel_mlp.pt | Best neural-network weights |
| reports/partB_neural_challenger.md | Neural-network training and evaluation |
| reports/partC_customer_intelligence.md | Customer segmentation, PCA, anomaly detection and recommender evaluation |

PyTorch is installed using the CPU build. All experiments use synthetic data and fixed random seeds for reproducibility.

<!-- PARTD-START -->
## Part D — Support assistant

Run from the project root in CMD after dataset generation. Keep these settings for the API.
Language model and judge — Qwen/Qwen2.5-0.5B-Instruct
Embedding — sentence-transformers/all-MiniLM-L6-v2
Reranking — cross-encoder/ms-marco-MiniLM-L-6-v2
Selected reranked with dense cutoff 0.25.

    set PYTHONPATH=.
    set PARTD_STUB=0
    set PARTD_TFIDF=0
    set PARTD_SKIP_RERANK=0
    python scripts/partD_triage.py
    python scripts/partD_build_index.py
    python scripts/partD_evaluate.py
    python scripts/partD_grade.py

Triage prints accuracy and invalid rates. Indexing prints 18 records and refund matches. Evaluation prints ranks, gate results and progress through 16 questions. Grading prints the mean absolute difference and share within one point for eight human ratings. If generated answers change, archive the previous grading sheet outside the project and regrade.
Use app.rag.answer(question) for the API. The persisted Chroma store is rebuilt locally.
<!-- PARTD-END -->

<!-- PART E SERVING START -->
## Part E — Serving and MLOps

From the repository root, using the same Python 3.11 or 3.12 environment used to train the models:

```cmd
set PYTHONPATH=.
python -m pip install -r requirements.txt
python scripts/partE_verify.py api
python scripts/partE_docker_check.py
python scripts/partE_verify.py gates
python scripts/partE_verify.py monitor
python scripts/partE_drift_report.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API checks compare offline and online predictions for five orders and test request validation and injection refusal. Docker/local verification prints the health response. Gate verification prints real passing/failing decisions and exit codes. Monitoring prints percentiles for 200 predictions and anonymised sample events. Drift reporting prints the original and shifted tables. The final command starts the service; open /docs locally for interactive API testing.

Serving uses the fitted training pipelines, including stored frequency counts, and the saved cancellation threshold. The Part D backend configuration is read at startup. Rebuild the Chroma index if absent. Packaging uses Docker with a slim Python base and CPU PyTorch support. Prediction logs omit request bodies and identifiers.

`app/main.py` contains the service, `src/serving.py` shares artefact loading, and `mlops/` contains the data gates, logging and drift calculations. Actual verification results are in docs/verification_log.md.
<!-- PART E SERVING END -->
