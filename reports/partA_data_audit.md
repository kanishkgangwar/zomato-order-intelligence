# Part A - Data Foundation and Statistical Audit

## 1. Cleaning and Preprocessing Audit

| Stage                            |   Rows |   Missing cells |
|:---------------------------------|-------:|----------------:|
| Raw data                         |  12400 |            1245 |
| Step 1: Remove duplicates        |  12000 |            1200 |
| Step 2: Standardise strings      |  12000 |            1440 |
| Step 3: Correct types            |  12000 |            1440 |
| Step 4: Remove impossible values |  11960 |            1437 |
| Outlier flagging - train         |   9568 |            1148 |
| Outlier flagging - test          |   2392 |             289 |
| Imputation - train               |   9568 |               0 |
| Imputation - test                |   2392 |               0 |

## 2. Validation Results

- Cleaned row count: 11960
- All cleaning assertions passed.
- All five city names verified.
- Items and distances validated.
- Timestamps parsed and validated.
- Order values converted to numeric format.

## 3. Dataset Splitting

The cleaned data was split into 80% training and 20% testing using random seed 42, stratified on cancelled.

| Dataset   |   Rows |   Cancellation rate |
|:----------|-------:|--------------------:|
| Training  |   9568 |           0.0654264 |
| Test      |   2392 |           0.0656355 |

## 4. Outlier Detection

- Q1: 404.000000
- Q3: 1066.000000
- IQR: 662.000000
- Lower fence: -589.000000
- Upper fence: 2059.000000

| Dataset   |   Flagged outliers |
|:----------|-------------------:|
| Training  |                124 |
| Test      |                 30 |

All flagged rows were retained.
Outlier fences were computed from training only.

## 5. Missing Value Imputation

| Feature       | Method   | Training replacement value   |
|:--------------|:---------|:-----------------------------|
| distance_km   | Median   | 3.56                         |
| prep_time_min | Median   | 18.2                         |
| rider_load    | Median   | 2.0                          |
| weather       | Mode     | clear                        |

- Training missing cells: 0
- Test missing cells: 0

All medians and the weather mode were learned exclusively from the training dataset.

## 6. Generated Datasets

- data/train.csv
- data/test.csv
- data/train_imputed.csv
- data/test_imputed.csv

The non-imputed files retain missing values for preprocessing inside Part B cross-validation.

The test dataset was not used to learn any outlier fence or imputation parameter.