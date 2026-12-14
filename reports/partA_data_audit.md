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

<!-- PART A TASKS 5-8 -->

## Task 5: Pandas Merging and Aggregation

Merged training rows: 9568.

Both merge indicator assertions passed.

### City and Weather Summary

| city      | weather    |   mean_delivery_time |   order_count |   cancellation_rate |
|:----------|:-----------|---------------------:|--------------:|--------------------:|
| Bengaluru | clear      |            51.683033 |          1332 |            5.930931 |
| Bengaluru | heavy_rain |            65.616429 |           140 |           16.428571 |
| Bengaluru | rain       |            57.987857 |           420 |            5.238095 |
| Delhi     | clear      |            51.387730 |          1304 |            5.214724 |
| Delhi     | heavy_rain |            64.714094 |           149 |           13.422819 |
| Delhi     | rain       |            57.213203 |           409 |            4.645477 |
| Hyderabad | clear      |            51.418014 |          1249 |            5.684548 |
| Hyderabad | heavy_rain |            65.838655 |           119 |           11.764706 |
| Hyderabad | rain       |            56.650411 |           365 |            6.301370 |
| Mumbai    | clear      |            51.495473 |          1502 |            7.323569 |
| Mumbai    | heavy_rain |            64.611290 |           186 |           13.440860 |
| Mumbai    | rain       |            58.149884 |           431 |            7.424594 |
| Pune      | clear      |            51.621429 |          1372 |            5.102041 |
| Pune      | heavy_rain |            67.693827 |           162 |           16.049383 |
| Pune      | rain       |            57.215187 |           428 |            5.607477 |

### Percentage of Deliveries Above 60 Minutes

| city      |   delayed_orders_percentage |
|:----------|----------------------------:|
| Bengaluru |                   30.285412 |
| Delhi     |                   30.719656 |
| Hyderabad |                   29.197923 |
| Mumbai    |                   30.108542 |
| Pune      |                   30.020387 |

## Task 6: NumPy Verification

### Delayed Delivery Percentages

|           |   NumPy delayed percentage |
|:----------|---------------------------:|
| Bengaluru |                  30.285412 |
| Delhi     |                  30.719656 |
| Hyderabad |                  29.197923 |
| Mumbai    |                  30.108542 |
| Pune      |                  30.020387 |

### Mean Delivery Time Matrix

|           |     clear |   heavy_rain |      rain |
|:----------|----------:|-------------:|----------:|
| Bengaluru | 51.683033 |    65.616429 | 57.987857 |
| Delhi     | 51.387730 |    64.714094 | 57.213203 |
| Hyderabad | 51.418014 |    65.838655 | 56.650411 |
| Mumbai    | 51.495473 |    64.611290 | 58.149884 |
| Pune      | 51.621429 |    67.693827 | 57.215187 |

Maximum delayed percentage difference: 0.000000000000e+00

Maximum matrix difference: 1.065814103640e-13

Both NumPy and Pandas results agree within the required tolerance of 1e-6.

## Task 7: Exploratory Data Analysis

### Skewness Before and After Log Transformation

| Feature           |   Original skewness |   Log-transformed skewness |
|:------------------|--------------------:|---------------------------:|
| delivery_time_min |            0.717260 |                  -0.073006 |
| order_value_inr   |           10.577801 |                   0.674052 |

### Top Three Correlated Features

| Feature       |   Pearson correlation |
|:--------------|----------------------:|
| distance_km   |              0.782005 |
| prep_time_min |              0.370282 |
| rider_load    |              0.191450 |

Features are ranked by absolute Pearson correlation with delivery time. Identifiers and post-order outcomes are excluded.

### Data Quality Assessment

| Dimension    | Issue                               |   Affected rows | Resolution             |
|:-------------|:------------------------------------|----------------:|:-----------------------|
| Accuracy     | Impossible items or distance        |              40 | Cleaning step 4        |
| Completeness | Missing values or text NA           |            1432 | Step 2 and imputation  |
| Consistency  | City, dates, currency or whitespace |            4574 | Cleaning steps 2 and 3 |
| Timeliness   | Timestamp outside allowed window    |               0 | Timestamp validation   |

Affected rows are counted using Boolean masks on the raw dataset. Each row is counted once within each dimension.

## Task 8: Statistical Hypothesis Testing

### Test 1: Clear vs Rainy Weather

- **Test:** Mann-Whitney U test
- **H0:** Delivery-time distributions are equal.
- **H1:** Delivery-time distributions differ.
- **Clear Shapiro statistic:** 0.9658234930893045
- **Clear Shapiro p-value:** 2.1746674247198946e-09
- **Rain Shapiro statistic:** 0.9823438117105063
- **Rain Shapiro p-value:** 9.231737566086038e-06
- **Clear mean:** 51.52290279627164
- **Rain mean:** 57.46867998051632
- **Reason:** At least one sample rejects normality.
- **Statistic:** 5216525.0
- **p-value:** 3.269917044535404e-65
- **Alpha:** 0.05
- **Decision:** Reject H0
- **Business implication:** Investigate weather-specific ETA planning.

### Type I and Type II Errors

**Type I error:** Concluding that clear and rainy weather have different delivery-time behaviour when the null hypothesis is true. This could lead to unnecessary changes in rider allocation and ETA estimates.

**Type II error:** Failing to detect a real difference between clear and rainy weather. This could lead to inaccurate ETA estimates and inadequate rider allocation during rain.

### Test 2: Delivery Times Across Cities

| City      |   Shapiro statistic |   Shapiro p-value |
|:----------|--------------------:|------------------:|
| Bengaluru |            0.967306 |       4.11413e-09 |
| Delhi     |            0.972356 |       4.15117e-08 |
| Hyderabad |            0.982734 |       1.17383e-05 |
| Mumbai    |            0.975618 |       2.11193e-07 |
| Pune      |            0.960063 |       2.12222e-10 |

- **Test:** Kruskal-Wallis test
- **H0:** City delivery-time distributions are equal.
- **H1:** At least one city distribution differs.
- **Reason:** Normality or equal variance assumptions were not supported.
- **Levene p-value:** 0.8218237038803446
- **Statistic:** 2.9935915756694977
- **p-value:** 0.5588984070362503
- **Alpha:** 0.05
- **Decision:** Fail to reject H0
- **Business implication:** Insufficient evidence of city differences.

### Test 3: Payment Mode and Cancellation

- **Test:** Chi-square test of independence
- **H0:** Payment mode and cancellation are independent.
- **H1:** Payment mode and cancellation are associated.
- **Statistic:** 182.22491195400076
- **Degrees of freedom:** 3
- **p-value:** 2.9172325184655284e-39
- **Alpha:** 0.05
- **Decision:** Reject H0
- **Minimum expected count:** 59.668896321070235
- **Business implication:** Investigate payment-specific cancellation patterns.
- **Limitation:** Association does not establish causation.

### Observed Frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequencies

| payment_mode   |           0 |          1 |
|:---------------|------------:|-----------:|
| card           | 1810.269022 | 126.730978 |
| cod            | 1701.858487 | 119.141513 |
| upi            | 4577.541388 | 320.458612 |
| wallet         |  852.331104 |  59.668896 |

### 95% Confidence Interval

- **Sample size:** 9568
- **Sample mean:** 53.91660744147157
- **Sample standard deviation:** 14.557476799572802
- **Standard error:** 0.14882487392530097
- **Confidence level:** 95%
- **Lower bound:** 53.62491068857798
- **Upper bound:** 54.20830419436516

If repeated samples were collected and intervals constructed using the same method, approximately 95% of those intervals would contain the true population mean, assuming the method's sampling conditions hold.

### Data Leakage Prevention

All aggregation, exploratory analysis and statistical inference use the imputed training dataset. Raw data is used only for the data-quality audit. The test dataset is not used for exploratory analysis.
