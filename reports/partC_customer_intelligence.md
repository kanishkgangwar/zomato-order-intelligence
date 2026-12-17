# Part C - Customer Intelligence

## 1. Customer Segmentation

The four customer behavioural features were standardised before K-Means clustering. K=2 to K=7 were evaluated using 10 initialisations and random seed 42.

|        K |        WCSS |   Dunn index |
|---------:|------------:|-------------:|
| 2.000000 | 3587.042519 |     0.174048 |
| 3.000000 |  900.642647 |     0.334182 |
| 4.000000 |  811.790502 |     0.010842 |
| 5.000000 |  741.751326 |     0.013770 |
| 6.000000 |  702.148664 |     0.028165 |
| 7.000000 |  667.213076 |     0.028165 |

- Selected K: 3

The WCSS elbow is at K=3, while the highest Dunn index occurs at K=3. K=3 is selected because the Dunn index measures compactness and separation of the segments. Both selection criteria agree.

## 2. Customer Profiles

|   segment |   Customers |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | Business name              | Recommended action                         |
|----------:|------------:|-----------------:|----------------------:|--------------:|-------------------:|:---------------------------|:-------------------------------------------|
|         0 |         338 |           5.0760 |              647.2679 |        0.1501 |             0.4016 | Late-night customers       | Improve late-night restaurant availability |
|         1 |         842 |           3.0630 |              280.6185 |        0.1008 |             0.0545 | Lower-engagement customers | Offer a reactivation promotion             |
|         2 |         620 |           9.0079 |              421.3138 |        0.4508 |             0.0974 | Promotion seekers          | Send targeted discount offers              |

All profile means are expressed in their original, unscaled units.

## 3. Principal Component Analysis

| Component   |   Explained variance ratio |   Cumulative variance |
|:------------|---------------------------:|----------------------:|
| PC1         |                 0.53410529 |            0.53410529 |
| PC2         |                 0.40457350 |            0.93867879 |
| PC3         |                 0.03369914 |            0.97237793 |
| PC4         |                 0.02762207 |            1.00000000 |

- Components required for 95% variance: 3

### Two-dimensional Centroid Coordinates

|   Segment |       PC1 |       PC2 |
|----------:|----------:|----------:|
|  0.000000 |  1.433960 |  2.230463 |
|  1.000000 | -1.510578 |  0.039807 |
|  2.000000 |  1.269723 | -1.270023 |

PCA captures linear variance rather than necessarily preserving all segment boundaries. The principal components combine the original behavioural features, making them harder to interpret than the original customer profiles.

## 4. Anomaly Detection

All cleaned orders are included, preserving extreme basket sizes and order values. Missing numeric features are imputed using medians of the cleaned orders for this unsupervised analysis.

- Cleaned orders: 11960
- Known anomalies: 120
- Q1: 405.0
- Q3: 1064.0
- Lower fence: -583.5
- Upper fence: 2052.5
- Order value skewness: 10.456629704647616
- Standard deviation all: 2721.4851005907017
- Standard deviation excluding known anomalies: 432.4968213483623

| Method                |   Flagged |   True positives |   Precision |   Recall |       F1 |
|:----------------------|----------:|-----------------:|------------:|---------:|---------:|
| Z-score               |       120 |              120 |    1.000000 | 1.000000 | 1.000000 |
| IQR                   |       156 |              120 |    0.769231 | 1.000000 | 0.869565 |
| Isolation Forest 0.01 |       120 |              117 |    0.975000 | 0.975000 | 0.975000 |

## 5. Isolation Forest Sensitivity

| Method                 |   Flagged |   True positives |   Precision |   Recall |       F1 |   Contamination |
|:-----------------------|----------:|-----------------:|------------:|---------:|---------:|----------------:|
| Isolation Forest 0.005 |        60 |               60 |    1.000000 | 0.500000 | 0.666667 |        0.005000 |
| Isolation Forest 0.01  |       120 |              117 |    0.975000 | 0.975000 | 0.975000 |        0.010000 |
| Isolation Forest 0.02  |       240 |              120 |    0.500000 | 1.000000 | 0.666667 |        0.020000 |

Deploy Z-score for further validation because it achieved the highest observed F1 of 1.0000. The Part A training order-value skewness is 10.5778. Z-score detection may be unreliable on skewed data because extreme values distort the mean and standard deviation. Here the standard deviation is 2721.49 with all orders and 432.50 without known anomalies, showing the effect of extreme baskets. The evaluation uses synthetic ground truth, so production performance needs independent validation.

## 6. Item-based Collaborative Filtering

- Rating interactions: 19694

- Users: 2996

- Restaurants: 80

- Matrix sparsity: 0.917832

- Sparsity percentage: 91.78%

The ratings are randomly split into 80% training and 20% testing with seed 42. User means and item similarities are fitted using training ratings only.

The predictor uses up to ten neighbours with positive cosine similarity, weighted by their mean-centred ratings. Ties are broken by smaller restaurant IDs. If no positive neighbour exists, the user mean is returned. Unknown users use the global training mean.

| Model                |   Test RMSE |
|:---------------------|------------:|
| Global mean          |    1.175105 |
| Item-based filtering |    1.005450 |

Item-based collaborative filtering outperforms the global-mean baseline. Even with substantial matrix sparsity, positive similarities between restaurants capture useful shared rating preferences.

### Top Five Restaurant Recommendations

The recommender is refitted on all ratings for the final recommendation lists. Previously rated restaurants are excluded. Predicted ratings are compared after six-decimal rounding.

|   User ID |     Rank |   Restaurant ID |   Predicted rating |
|----------:|---------:|----------------:|-------------------:|
|  1.000000 | 1.000000 |       71.000000 |           2.469076 |
|  1.000000 | 2.000000 |       58.000000 |           2.343936 |
|  1.000000 | 3.000000 |       56.000000 |           2.288605 |
|  1.000000 | 4.000000 |       46.000000 |           2.282392 |
|  1.000000 | 5.000000 |        6.000000 |           2.278685 |
|  2.000000 | 1.000000 |       42.000000 |           4.781524 |
|  2.000000 | 2.000000 |       68.000000 |           4.723649 |
|  2.000000 | 3.000000 |       10.000000 |           4.698831 |
|  2.000000 | 4.000000 |        8.000000 |           4.680101 |
|  2.000000 | 5.000000 |       59.000000 |           4.644614 |
|  3.000000 | 1.000000 |        1.000000 |           4.000000 |
|  3.000000 | 2.000000 |       11.000000 |           4.000000 |
|  3.000000 | 3.000000 |       12.000000 |           4.000000 |
|  3.000000 | 4.000000 |       13.000000 |           4.000000 |
|  3.000000 | 5.000000 |       14.000000 |           4.000000 |

All previously rated restaurant exclusion assertions passed.
