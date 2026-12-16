# Part B Stage 2 - Cancellation Risk

## 1. Problem Framing and Imbalance

The positive class is cancelled = 1. The objective is to identify orders at risk of cancellation before dispatch.

| Dataset   |   Total orders |   Not cancelled |   Cancelled |   Positive rate |
|:----------|---------------:|----------------:|------------:|----------------:|
| Train     |           9568 |            8942 |         626 |       0.0654264 |
| Test      |           2392 |            2235 |         157 |       0.0656355 |

- Dummy accuracy: 0.934365

- No-skill PR-AUC: 0.065635

Accuracy is misleading because the negative class dominates the dataset. ROC-AUC can appear favourable even when many positive predictions are incorrect; average precision focuses on precision and recall for the rare positive class.

## 2. Leakage Audit

- Leaky model test ROC-AUC: 0.997499

| Column            | Reason                               |
|:------------------|:-------------------------------------|
| order_id          | Unique identifier                    |
| customer_id       | Raw identifier                       |
| restaurant_id     | Replaced by frequency and attributes |
| order_ts          | Replaced by time features            |
| cancelled         | Prediction target                    |
| refund_issued     | Post-outcome leakage                 |
| delivery_time_min | Future outcome                       |
| is_value_outlier  | Derived flag excluded                |

Refund status and actual delivery time are unavailable at order time and are excluded from all operational models.

Preparation time is assumed to be an available kitchen estimate, and rider load is assumed to be current workload.

## 3. Logistic Regression

|   Threshold |   TN |   FP |   FN |   TP |   Precision |    Recall |       F1 |   PR-AUC |   ROC-AUC |   Cost per 1000 orders | Model             |
|------------:|-----:|-----:|-----:|-----:|------------:|----------:|---------:|---------:|----------:|-----------------------:|:------------------|
|         0.5 | 2229 |    6 |  144 |   13 |    0.684211 | 0.0828025 | 0.147727 | 0.335988 |  0.806116 |                7261.71 | Logistic Default  |
|         0.5 | 1654 |  581 |   41 |  116 |    0.166428 | 0.738854  | 0.271663 | 0.339106 |  0.80888  |                5700.25 | Logistic Balanced |

### Five Test Predictions

|   Order ID |   Actual class |   Probability |   Predicted class |
|-----------:|---------------:|--------------:|------------------:|
|     100376 |              0 |    0.0191177  |                 0 |
|     105045 |              0 |    0.204628   |                 0 |
|     105272 |              0 |    0.0112093  |                 0 |
|     104708 |              0 |    0.00729538 |                 0 |
|     101619 |              1 |    0.531603   |                 1 |

Manual precision, recall and F1 assertions passed.

## 4. Resampling and Cross-validation

| Model                  |   Precision |    Recall |        F1 |   PR-AUC |   PR-AUC std |   ROC-AUC |
|:-----------------------|------------:|----------:|----------:|---------:|-------------:|----------:|
| XGBoost Weighted       |    0.172949 | 0.638984  | 0.272133  | 0.268836 |    0.0315194 |  0.781895 |
| Logistic Default       |    0.505207 | 0.0494857 | 0.0896022 | 0.262533 |    0.0343966 |  0.779721 |
| Logistic SMOTE         |    0.155631 | 0.69181   | 0.25403   | 0.250323 |    0.0291057 |  0.775377 |
| Logistic Balanced      |    0.152526 | 0.682159  | 0.24922   | 0.249559 |    0.0293241 |  0.777249 |
| Random Forest Balanced |    0.195591 | 0.539886  | 0.286895  | 0.246932 |    0.0346828 |  0.773313 |

- Selected model: XGBoost Weighted

- Near tie: True

- Difference between top two PR-AUC means: 0.006303

All approaches use the same shuffled stratified five-fold CV with seed 42.

SMOTE is applied inside the imbalanced-learn pipeline to training folds only. Validation and test data are never oversampled.

## 5. Decision Tree and Pruning

| Tree         |   Train PR-AUC |   Test PR-AUC |   Train-test gap |
|:-------------|---------------:|--------------:|-----------------:|
| Unrestricted |       1        |     0.0789156 |       0.921084   |
| Pruned       |       0.213571 |     0.210186  |       0.00338552 |

- Manual root Gini: 0.122291610

- Library root Gini: 0.122291610

- Root Gini assertion: Passed

### Pruned Tree Rules

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```
