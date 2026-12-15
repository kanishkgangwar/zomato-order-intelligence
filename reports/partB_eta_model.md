# Part B Stage 1 - ETA Regression

## 1. Problem Framing

The objective is to predict delivery time in minutes using regression. RMSE is the primary evaluation metric.

- Baseline RMSE: 14.749624 minutes

- Required RMSE reduction: 30 percent

- Maximum target RMSE: 10.324737

## 2. Feature Engineering and Leakage

| Excluded raw column   | Reason                       |
|:----------------------|:-----------------------------|
| order_id              | Unique identifier            |
| customer_id           | Raw identifier excluded      |
| restaurant_id         | Frequency encoded and joined |
| order_ts              | Replaced by time features    |
| delivery_time_min     | Prediction target            |
| cancelled             | Future order outcome         |
| refund_issued         | Post-order leakage           |
| is_value_outlier      | Derived flag not required    |

Preparation time is retained as an estimated kitchen preparation time available at prediction time. Rider load represents the current workload.

Restaurant frequencies are calculated from training orders only and stored inside the FunctionTransformer. They do not use the target.

Imputation, scaling and one-hot encoding are fitted inside each cross-validation pipeline.

- Linear design matrix rank: 32

- Design matrix columns: 32

### One-hot Baseline Categories

| Feature       | Baseline category   |
|:--------------|:--------------------|
| city          | Bengaluru           |
| weather       | clear               |
| payment_mode  | card                |
| cuisine       | Biryani             |
| distance_band | long                |

## 3. Linear Regression and KNN

| model   | params_json         |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:--------|:--------------------|---------------:|--------------:|-----------:|
| KNN     | {"n_neighbors": 3}  |        7.78172 |      0.160395 |    7.7455  |
| KNN     | {"n_neighbors": 5}  |        7.36064 |      0.205468 |    7.38283 |
| KNN     | {"n_neighbors": 7}  |        7.20283 |      0.253124 |    7.20146 |
| KNN     | {"n_neighbors": 9}  |        7.12812 |      0.240403 |    7.11992 |
| KNN     | {"n_neighbors": 11} |        7.09637 |      0.226216 |    7.02986 |
| KNN     | {"n_neighbors": 13} |        7.10743 |      0.233115 |    7.04237 |
| KNN     | {"n_neighbors": 15} |        7.09671 |      0.232108 |    7.00643 |
| KNN     | {"n_neighbors": 17} |        7.1089  |      0.243555 |    7.03328 |
| KNN     | {"n_neighbors": 19} |        7.10851 |      0.242925 |    7.01526 |
| KNN     | {"n_neighbors": 21} |        7.11556 |      0.239542 |    7.02388 |
| KNN     | {"n_neighbors": 23} |        7.12844 |      0.241163 |    7.02201 |
| KNN     | {"n_neighbors": 25} |        7.14078 |      0.23644  |    7.0271  |
| KNN     | {"n_neighbors": 27} |        7.15665 |      0.237916 |    7.05829 |
| KNN     | {"n_neighbors": 29} |        7.16429 |      0.240526 |    7.07051 |
| KNN     | {"n_neighbors": 31} |        7.18677 |      0.232718 |    7.09887 |

### Three Largest Linear Coefficients

| Feature                 |   Coefficient |   Absolute coefficient |
|:------------------------|--------------:|-----------------------:|
| cat__weather_heavy_rain |       14.0817 |                14.0817 |
| num__distance_km        |       10.9922 |                10.9922 |
| cat__weather_rain       |        6.0134 |                 6.0134 |

Numeric coefficients represent changes in predicted minutes per one training standard deviation of the feature. Dummy coefficients represent differences from the baseline category.

## 4. Regularisation

| model      | params_json                                       |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:-----------|:--------------------------------------------------|---------------:|--------------:|-----------:|
| Ridge      | {"alpha": 0.0001}                                 |        4.79339 |      0.146822 |    4.78715 |
| Lasso      | {"alpha": 0.0001}                                 |        4.79333 |      0.146842 |    4.78703 |
| ElasticNet | {"alpha": 0.0001, "l1_ratio": 0.5}                |        4.79334 |      0.146887 |    4.78693 |
| Ridge      | {"alpha": 0.0007196856730011522}                  |        4.79339 |      0.146822 |    4.78715 |
| Lasso      | {"alpha": 0.0007196856730011522}                  |        4.79302 |      0.147004 |    4.78631 |
| ElasticNet | {"alpha": 0.0007196856730011522, "l1_ratio": 0.5} |        4.79323 |      0.147309 |    4.78571 |
| Ridge      | {"alpha": 0.005179474679231213}                   |        4.79339 |      0.146823 |    4.78715 |
| Lasso      | {"alpha": 0.005179474679231213}                   |        4.79175 |      0.147885 |    4.78207 |
| ElasticNet | {"alpha": 0.005179474679231213, "l1_ratio": 0.5}  |        4.79751 |      0.15014  |    4.78271 |
| Ridge      | {"alpha": 0.03727593720314938}                    |        4.79338 |      0.146828 |    4.78714 |
| Lasso      | {"alpha": 0.03727593720314938}                    |        4.79678 |      0.151231 |    4.77614 |
| ElasticNet | {"alpha": 0.03727593720314938, "l1_ratio": 0.5}   |        4.92305 |      0.163833 |    4.87622 |
| Ridge      | {"alpha": 0.2682695795279725}                     |        4.79338 |      0.146861 |    4.78704 |
| Lasso      | {"alpha": 0.2682695795279725}                     |        5.15315 |      0.174612 |    5.1019  |
| ElasticNet | {"alpha": 0.2682695795279725, "l1_ratio": 0.5}    |        5.59059 |      0.170414 |    5.49451 |
| Ridge      | {"alpha": 1.9306977288832496}                     |        4.79337 |      0.147101 |    4.78639 |
| Lasso      | {"alpha": 1.9306977288832496}                     |        6.93395 |      0.162975 |    6.96834 |
| ElasticNet | {"alpha": 1.9306977288832496, "l1_ratio": 0.5}    |        8.75205 |      0.211051 |    8.60509 |
| Ridge      | {"alpha": 13.89495494373136}                      |        4.7955  |      0.14881  |    4.78408 |
| Lasso      | {"alpha": 13.89495494373136}                      |       14.5551  |      0.291251 |   14.3093  |
| ElasticNet | {"alpha": 13.89495494373136, "l1_ratio": 0.5}     |       14.1232  |      0.285173 |   13.8982  |
| Ridge      | {"alpha": 100.0}                                  |        4.86459 |      0.15834  |    4.82988 |
| Lasso      | {"alpha": 100.0}                                  |       14.5551  |      0.291251 |   14.3093  |
| ElasticNet | {"alpha": 100.0, "l1_ratio": 0.5}                 |       14.5551  |      0.291251 |   14.3093  |

- Selected Lasso parameters: {"alpha": 0.005179474679231213}

- Zero coefficients: 4

- Zeroed features: num__hour_sin, num__hour_cos, cat__city_Mumbai, cat__cuisine_Pizza

Lasso uses an L1 penalty that can set coefficients exactly to zero. Ridge uses an L2 penalty that generally shrinks coefficients without setting them exactly to zero.

## 5. Tree Ensembles

- Random Forest OOB R2: 0.868421

- Random Forest validation R2: 0.866058

- XGBoost best iteration: 176

### Random Forest Impurity Importance

| Feature                 |   Importance |
|:------------------------|-------------:|
| num__distance_km        |    0.483596  |
| num__prep_time_min      |    0.130461  |
| cat__distance_band_long |    0.106207  |
| num__distance_rain      |    0.0600526 |
| num__avg_prep_min       |    0.0335354 |

### Random Forest Permutation Importance

| Feature            |   Importance |
|:-------------------|-------------:|
| num__distance_km   |     7.43881  |
| num__prep_time_min |     2.85885  |
| num__distance_rain |     1.20263  |
| num__rider_load    |     0.687592 |
| num__is_peak_hour  |     0.58727  |

Impurity importance measures training split improvements, while permutation importance measures validation performance degradation. Correlated features can affect both rankings.

## 6. Validation and Model Selection

Five-fold shuffled cross-validation uses seed 42. A fixed 80/20 training-validation split uses the same seed. Test data is not used for selection.

Ridge uses exhaustive grid search and Random Forest uses 20 randomised configurations.

XGBoost early stopping is performed separately from cross-validation. Fixed tree counts are used for cross-validated XGBoost candidates.

| model             | params_json                                                                                                    |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:------------------|:---------------------------------------------------------------------------------------------------------------|---------------:|--------------:|-----------:|
| Lasso             | {"alpha": 0.005179474679231213}                                                                                |        4.79175 |      0.147885 |    4.78207 |
| ElasticNet        | {"alpha": 0.0007196856730011522, "l1_ratio": 0.5}                                                              |        4.79323 |      0.147309 |    4.78571 |
| Ridge             | {"alpha": 1.9306977288832496}                                                                                  |        4.79337 |      0.147101 |    4.78639 |
| Ridge Grid Search | {"model__alpha": 1.9306977288832496}                                                                           |        4.79337 |      0.147101 |    4.78639 |
| Linear Regression | {}                                                                                                             |        4.79339 |      0.146822 |    4.78715 |
| XGBoost           | {"model__max_depth": 3, "model__n_estimators": 400}                                                            |        4.89406 |      0.135719 |    4.90693 |
| Random Forest     | {"model__n_estimators": 120, "model__min_samples_leaf": 5, "model__max_features": 0.7, "model__max_depth": 16} |        5.27289 |      0.143144 |    5.23644 |
| KNN               | {"n_neighbors": 11}                                                                                            |        7.09637 |      0.226216 |    7.02986 |

- Training data SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

- Total experiment rows: 75

- Selected model: Lasso

- Selected parameters: {"alpha": 0.005179474679231213}

## 7. Final Test Evaluation

- RMSE: 4.919567 minutes

- MAE: 3.535620 minutes

- R2: 0.888743

- RMSE reduction: 66.65%

- Success criterion met: True

- Residual mean: -0.041979

- Residual standard deviation: 4.920417

### City-wise Residual Analysis

| city      |   orders |    RMSE |   Residual mean |   Residual std |
|:----------|---------:|--------:|----------------:|---------------:|
| Bengaluru |      518 | 4.62064 |       0.0361182 |        4.62496 |
| Delhi     |      450 | 4.744   |       0.137965  |        4.74727 |
| Hyderabad |      426 | 4.93114 |      -0.0627241 |        4.93654 |
| Mumbai    |      525 | 4.8229  |       0.01506   |        4.82748 |
| Pune      |      473 | 5.46644 |      -0.343326  |        5.46143 |

### Distance-wise Residual Analysis

Short: up to 3 km; medium: above 3 to 7 km; long: above 7 km. Missing distances are reported separately.

| distance_band    |   orders |     RMSE |   Residual mean |   Residual std |
|:-----------------|---------:|---------:|----------------:|---------------:|
| distance missing |       91 | 13.7956  |     0.851677    |       13.8456  |
| long             |      330 |  5.58829 |     0.206759    |        5.59295 |
| medium           |     1021 |  4.20033 |    -0.241708    |        4.19543 |
| short            |      950 |  3.59145 |     0.000670283 |        3.59334 |

Residual spread increases from short to long distances.

The mean absolute prediction error is 3.54 minutes.

The highest city RMSE occurs in Pune. The least reliable distance group is distance missing.

The model is trained on synthetic data and may not generalise to real delivery conditions. ETA estimates should communicate uncertainty, particularly for groups with larger errors.

## 8. Saved Model

- Model: `models/eta_pipeline.joblib`

- Size: 0.0035 MB

- SHA-256: `884b540473e3c93322d18516c825697fbef2362b67a17fb45936c37f1069b9bf`

- Five-row reload prediction assertion: Passed

Never load a Joblib model from an untrusted source.
