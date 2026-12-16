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

<!-- COMMIT 9 RESULTS -->

## 6. Business-Cost Threshold Optimisation

False negative cost: INR 120. False positive cost: INR 15.

Cost per 1000 orders = 1000 * (120 * FN + 15 * FP) / N.

The threshold is selected using out-of-fold training probabilities from stratified five-fold CV.

| Model                  |   Mean PR-AUC |   PR-AUC std |
|:-----------------------|--------------:|-------------:|
| XGBoost Weighted       |      0.268836 |    0.0315194 |
| Logistic Default       |      0.262533 |    0.0343966 |
| Logistic SMOTE         |      0.250323 |    0.0291057 |
| Logistic Balanced      |      0.249559 |    0.0293241 |
| Random Forest Balanced |      0.246932 |    0.0346828 |

- Selected model: XGBoost Weighted

- Threshold range: 0.05 to 0.95

- Threshold step: 0.01

- Thresholds evaluated: 91

- Optimal threshold: 0.59

### Training OOF Policy Comparison

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |       F1 |   PR-AUC |   ROC-AUC |   Cost per 1000 orders |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|---------:|----------:|-----------------------:|
|        0.5  | 7031 | 1911 |  226 |  400 |    0.173085 | 0.638978 | 0.272387 | 0.259238 |  0.781326 |                5830.37 |
|        0.59 | 7705 | 1237 |  300 |  326 |    0.208573 | 0.520767 | 0.297853 | 0.259238 |  0.781326 |                5701.82 |

### Complete Threshold Sweep

|   Threshold |   TN |   FP |   FN |   TP |   Precision |     Recall |         F1 |   PR-AUC |   ROC-AUC |   Cost per 1000 orders |
|------------:|-----:|-----:|-----:|-----:|------------:|-----------:|-----------:|---------:|----------:|-----------------------:|
|        0.05 |  265 | 8677 |    2 |  624 |   0.0670896 | 0.996805   | 0.125718   | 0.259238 |  0.781326 |               13628.2  |
|        0.06 |  412 | 8530 |    4 |  622 |   0.0679633 | 0.99361    | 0.127224   | 0.259238 |  0.781326 |               13422.9  |
|        0.07 |  567 | 8375 |    6 |  620 |   0.0689272 | 0.990415   | 0.128885   | 0.259238 |  0.781326 |               13205    |
|        0.08 |  758 | 8184 |    7 |  619 |   0.0703169 | 0.988818   | 0.131297   | 0.259238 |  0.781326 |               12918.1  |
|        0.09 |  935 | 8007 |   10 |  616 |   0.0714369 | 0.984026   | 0.133204   | 0.259238 |  0.781326 |               12678.2  |
|        0.1  | 1141 | 7801 |   14 |  612 |   0.0727446 | 0.977636   | 0.135413   | 0.259238 |  0.781326 |               12405.4  |
|        0.11 | 1318 | 7624 |   17 |  609 |   0.0739706 | 0.972843   | 0.137487   | 0.259238 |  0.781326 |               12165.6  |
|        0.12 | 1514 | 7428 |   19 |  607 |   0.0755445 | 0.969649   | 0.140169   | 0.259238 |  0.781326 |               11883.4  |
|        0.13 | 1713 | 7229 |   23 |  603 |   0.0769918 | 0.963259   | 0.142587   | 0.259238 |  0.781326 |               11621.6  |
|        0.14 | 1921 | 7021 |   29 |  597 |   0.078367  | 0.953674   | 0.144833   | 0.259238 |  0.781326 |               11370.7  |
|        0.15 | 2143 | 6799 |   32 |  594 |   0.0803463 | 0.948882   | 0.148148   | 0.259238 |  0.781326 |               11060.3  |
|        0.16 | 2354 | 6588 |   34 |  592 |   0.0824513 | 0.945687   | 0.151678   | 0.259238 |  0.781326 |               10754.6  |
|        0.17 | 2536 | 6406 |   37 |  589 |   0.084203  | 0.940895   | 0.154573   | 0.259238 |  0.781326 |               10506.9  |
|        0.18 | 2739 | 6203 |   43 |  583 |   0.0859122 | 0.93131    | 0.157312   | 0.259238 |  0.781326 |               10263.9  |
|        0.19 | 2940 | 6002 |   48 |  578 |   0.0878419 | 0.923323   | 0.160422   | 0.259238 |  0.781326 |               10011.5  |
|        0.2  | 3125 | 5817 |   52 |  574 |   0.0898138 | 0.916933   | 0.163603   | 0.259238 |  0.781326 |                9771.63 |
|        0.21 | 3299 | 5643 |   59 |  567 |   0.0913043 | 0.905751   | 0.165886   | 0.259238 |  0.781326 |                9586.64 |
|        0.22 | 3502 | 5440 |   66 |  560 |   0.0933333 | 0.894569   | 0.169031   | 0.259238 |  0.781326 |                9356.19 |
|        0.23 | 3685 | 5257 |   67 |  559 |   0.0961142 | 0.892971   | 0.173549   | 0.259238 |  0.781326 |                9081.84 |
|        0.24 | 3867 | 5075 |   70 |  556 |   0.0987391 | 0.888179   | 0.177721   | 0.259238 |  0.781326 |                8834.13 |
|        0.25 | 4029 | 4913 |   73 |  553 |   0.101171  | 0.883387   | 0.18155    | 0.259238 |  0.781326 |                8617.79 |
|        0.26 | 4185 | 4757 |   82 |  544 |   0.102622  | 0.86901    | 0.183567   | 0.259238 |  0.781326 |                8486.1  |
|        0.27 | 4359 | 4583 |   88 |  538 |   0.105058  | 0.859425   | 0.187228   | 0.259238 |  0.781326 |                8288.57 |
|        0.28 | 4492 | 4450 |   92 |  534 |   0.107143  | 0.853035   | 0.190374   | 0.259238 |  0.781326 |                8130.23 |
|        0.29 | 4658 | 4284 |   97 |  529 |   0.109911  | 0.845048   | 0.194521   | 0.259238 |  0.781326 |                7932.69 |
|        0.3  | 4818 | 4124 |  101 |  525 |   0.112928  | 0.838658   | 0.199052   | 0.259238 |  0.781326 |                7732.02 |
|        0.31 | 4964 | 3978 |  105 |  521 |   0.115804  | 0.832268   | 0.203317   | 0.259238 |  0.781326 |                7553.3  |
|        0.32 | 5095 | 3847 |  113 |  513 |   0.117661  | 0.819489   | 0.205776   | 0.259238 |  0.781326 |                7448.27 |
|        0.33 | 5211 | 3731 |  118 |  508 |   0.11984   | 0.811502   | 0.208839   | 0.259238 |  0.781326 |                7329.12 |
|        0.34 | 5339 | 3603 |  120 |  506 |   0.123144  | 0.808307   | 0.213728   | 0.259238 |  0.781326 |                7153.53 |
|        0.35 | 5478 | 3464 |  126 |  500 |   0.126135  | 0.798722   | 0.217865   | 0.259238 |  0.781326 |                7010.87 |
|        0.36 | 5600 | 3342 |  133 |  493 |   0.128553  | 0.78754    | 0.221027   | 0.259238 |  0.781326 |                6907.4  |
|        0.37 | 5720 | 3222 |  136 |  490 |   0.132004  | 0.782748   | 0.225911   | 0.259238 |  0.781326 |                6756.9  |
|        0.38 | 5831 | 3111 |  144 |  482 |   0.13415   | 0.769968   | 0.22849    | 0.259238 |  0.781326 |                6683.21 |
|        0.39 | 5946 | 2996 |  152 |  474 |   0.136599  | 0.757188   | 0.231445   | 0.259238 |  0.781326 |                6603.26 |
|        0.4  | 6053 | 2889 |  156 |  470 |   0.139923  | 0.750799   | 0.235885   | 0.259238 |  0.781326 |                6485.68 |
|        0.41 | 6149 | 2793 |  163 |  463 |   0.142199  | 0.739617   | 0.238537   | 0.259238 |  0.781326 |                6422.97 |
|        0.42 | 6262 | 2680 |  168 |  458 |   0.145953  | 0.731629   | 0.243358   | 0.259238 |  0.781326 |                6308.53 |
|        0.43 | 6367 | 2575 |  177 |  449 |   0.148479  | 0.717252   | 0.246027   | 0.259238 |  0.781326 |                6256.79 |
|        0.44 | 6463 | 2479 |  183 |  443 |   0.151608  | 0.707668   | 0.249718   | 0.259238 |  0.781326 |                6181.54 |
|        0.45 | 6582 | 2360 |  186 |  440 |   0.157143  | 0.702875   | 0.256859   | 0.259238 |  0.781326 |                6032.61 |
|        0.46 | 6657 | 2285 |  192 |  434 |   0.159618  | 0.693291   | 0.259492   | 0.259238 |  0.781326 |                5990.28 |
|        0.47 | 6752 | 2190 |  200 |  426 |   0.162844  | 0.680511   | 0.262801   | 0.259238 |  0.781326 |                5941.68 |
|        0.48 | 6850 | 2092 |  208 |  418 |   0.166534  | 0.667732   | 0.266582   | 0.259238 |  0.781326 |                5888.38 |
|        0.49 | 6956 | 1986 |  215 |  411 |   0.171464  | 0.65655    | 0.271915   | 0.259238 |  0.781326 |                5809.99 |
|        0.5  | 7031 | 1911 |  226 |  400 |   0.173085  | 0.638978   | 0.272387   | 0.259238 |  0.781326 |                5830.37 |
|        0.51 | 7099 | 1843 |  232 |  394 |   0.176129  | 0.629393   | 0.275236   | 0.259238 |  0.781326 |                5799.02 |
|        0.52 | 7186 | 1756 |  242 |  384 |   0.179439  | 0.613419   | 0.277657   | 0.259238 |  0.781326 |                5788.04 |
|        0.53 | 7258 | 1684 |  253 |  373 |   0.181332  | 0.595847   | 0.278047   | 0.259238 |  0.781326 |                5813.13 |
|        0.54 | 7323 | 1619 |  261 |  365 |   0.183972  | 0.583067   | 0.279693   | 0.259238 |  0.781326 |                5811.56 |
|        0.55 | 7398 | 1544 |  269 |  357 |   0.187796  | 0.570288   | 0.282548   | 0.259238 |  0.781326 |                5794.31 |
|        0.56 | 7477 | 1465 |  279 |  347 |   0.191501  | 0.554313   | 0.28466    | 0.259238 |  0.781326 |                5795.88 |
|        0.57 | 7560 | 1382 |  287 |  339 |   0.196979  | 0.541534   | 0.288879   | 0.259238 |  0.781326 |                5766.1  |
|        0.58 | 7632 | 1310 |  293 |  333 |   0.202678  | 0.531949   | 0.293521   | 0.259238 |  0.781326 |                5728.47 |
|        0.59 | 7705 | 1237 |  300 |  326 |   0.208573  | 0.520767   | 0.297853   | 0.259238 |  0.781326 |                5701.82 |
|        0.6  | 7756 | 1186 |  309 |  317 |   0.210912  | 0.50639    | 0.297792   | 0.259238 |  0.781326 |                5734.74 |
|        0.61 | 7818 | 1124 |  321 |  305 |   0.213436  | 0.48722    | 0.296837   | 0.259238 |  0.781326 |                5788.04 |
|        0.62 | 7885 | 1057 |  327 |  299 |   0.220501  | 0.477636   | 0.301715   | 0.259238 |  0.781326 |                5758.26 |
|        0.63 | 7947 |  995 |  334 |  292 |   0.226884  | 0.466454   | 0.30528    | 0.259238 |  0.781326 |                5748.85 |
|        0.64 | 8013 |  929 |  347 |  279 |   0.23096   | 0.445687   | 0.304253   | 0.259238 |  0.781326 |                5808.42 |
|        0.65 | 8065 |  877 |  351 |  275 |   0.238715  | 0.439297   | 0.309336   | 0.259238 |  0.781326 |                5777.07 |
|        0.66 | 8134 |  808 |  360 |  266 |   0.247672  | 0.42492    | 0.312941   | 0.259238 |  0.781326 |                5781.77 |
|        0.67 | 8195 |  747 |  373 |  253 |   0.253     | 0.404153   | 0.311193   | 0.259238 |  0.781326 |                5849.18 |
|        0.68 | 8248 |  694 |  382 |  244 |   0.260128  | 0.389776   | 0.31202    | 0.259238 |  0.781326 |                5878.97 |
|        0.69 | 8304 |  638 |  391 |  235 |   0.269187  | 0.375399   | 0.313542   | 0.259238 |  0.781326 |                5904.06 |
|        0.7  | 8344 |  598 |  398 |  228 |   0.276029  | 0.364217   | 0.31405    | 0.259238 |  0.781326 |                5929.14 |
|        0.71 | 8397 |  545 |  407 |  219 |   0.286649  | 0.34984    | 0.315108   | 0.259238 |  0.781326 |                5958.93 |
|        0.72 | 8444 |  498 |  415 |  211 |   0.297602  | 0.337061   | 0.316105   | 0.259238 |  0.781326 |                5985.58 |
|        0.73 | 8491 |  451 |  423 |  203 |   0.310398  | 0.324281   | 0.317188   | 0.259238 |  0.781326 |                6012.23 |
|        0.74 | 8533 |  409 |  429 |  197 |   0.325083  | 0.314696   | 0.319805   | 0.259238 |  0.781326 |                6021.63 |
|        0.75 | 8569 |  373 |  438 |  188 |   0.335116  | 0.300319   | 0.316765   | 0.259238 |  0.781326 |                6078.07 |
|        0.76 | 8601 |  341 |  451 |  175 |   0.339147  | 0.279553   | 0.30648    | 0.259238 |  0.781326 |                6190.95 |
|        0.77 | 8635 |  307 |  465 |  161 |   0.344017  | 0.257188   | 0.294333   | 0.259238 |  0.781326 |                6313.23 |
|        0.78 | 8668 |  274 |  480 |  146 |   0.347619  | 0.233227   | 0.279159   | 0.259238 |  0.781326 |                6449.62 |
|        0.79 | 8696 |  246 |  489 |  137 |   0.357702  | 0.21885    | 0.271556   | 0.259238 |  0.781326 |                6518.6  |
|        0.8  | 8731 |  211 |  500 |  126 |   0.373887  | 0.201278   | 0.261682   | 0.259238 |  0.781326 |                6601.69 |
|        0.81 | 8758 |  184 |  510 |  116 |   0.386667  | 0.185304   | 0.25054    | 0.259238 |  0.781326 |                6684.78 |
|        0.82 | 8788 |  154 |  521 |  105 |   0.405405  | 0.167732   | 0.237288   | 0.259238 |  0.781326 |                6775.71 |
|        0.83 | 8808 |  134 |  525 |  101 |   0.429787  | 0.161342   | 0.234611   | 0.259238 |  0.781326 |                6794.52 |
|        0.84 | 8835 |  107 |  541 |   85 |   0.442708  | 0.135783   | 0.207824   | 0.259238 |  0.781326 |                6952.86 |
|        0.85 | 8857 |   85 |  553 |   73 |   0.462025  | 0.116613   | 0.186224   | 0.259238 |  0.781326 |                7068.88 |
|        0.86 | 8875 |   67 |  563 |   63 |   0.484615  | 0.100639   | 0.166667   | 0.259238 |  0.781326 |                7166.07 |
|        0.87 | 8890 |   52 |  568 |   58 |   0.527273  | 0.0926518  | 0.157609   | 0.259238 |  0.781326 |                7205.27 |
|        0.88 | 8899 |   43 |  577 |   49 |   0.532609  | 0.0782748  | 0.13649    | 0.259238 |  0.781326 |                7304.03 |
|        0.89 | 8913 |   29 |  588 |   38 |   0.567164  | 0.0607029  | 0.109668   | 0.259238 |  0.781326 |                7420.05 |
|        0.9  | 8921 |   21 |  595 |   31 |   0.596154  | 0.0495208  | 0.0914454  | 0.259238 |  0.781326 |                7495.3  |
|        0.91 | 8928 |   14 |  602 |   24 |   0.631579  | 0.0383387  | 0.0722892  | 0.259238 |  0.781326 |                7572.12 |
|        0.92 | 8935 |    7 |  609 |   17 |   0.708333  | 0.0271565  | 0.0523077  | 0.259238 |  0.781326 |                7648.93 |
|        0.93 | 8935 |    7 |  618 |    8 |   0.533333  | 0.0127796  | 0.024961   | 0.259238 |  0.781326 |                7761.81 |
|        0.94 | 8939 |    3 |  621 |    5 |   0.625     | 0.00798722 | 0.0157729  | 0.259238 |  0.781326 |                7793.16 |
|        0.95 | 8941 |    1 |  625 |    1 |   0.5       | 0.00159744 | 0.00318471 | 0.259238 |  0.781326 |                7840.2  |

### Held-out Test Comparison

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |       F1 |   PR-AUC |   ROC-AUC |   Cost per 1000 orders | Policy    |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|---------:|----------:|-----------------------:|:----------|
|        0.5  | 1742 |  493 |   53 |  104 |    0.174204 | 0.66242  | 0.275862 |  0.34262 |   0.79442 |                5750.42 | Default   |
|        0.59 | 1915 |  320 |   64 |   93 |    0.225182 | 0.592357 | 0.326316 |  0.34262 |   0.79442 |                5217.39 | Optimised |

- Default test cost: INR 5750.42

- Optimised test cost: INR 5217.39

- Test cost savings: INR 533.03

- Test savings percentage: 9.27%

The threshold was fixed before test evaluation. Test savings are not guaranteed because training and test distributions can differ.

## 7. SHAP Explainability

SHAP explains the selected production XGBoost classifier.

### Global Feature Importance

| Feature               |   Mean absolute SHAP |
|:----------------------|---------------------:|
| num__rider_load       |             0.472254 |
| cat__payment_mode_cod |             0.42666  |
| num__distance_km      |             0.424115 |
| num__order_value_inr  |             0.415776 |
| num__promo_used       |             0.223738 |

Global importance is measured using mean absolute SHAP values across the test orders.

### Local Risk Explanations

| Risk group   |   Order ID |   Actual cancelled |   Probability |   Base value |   SHAP sum |   Raw margin |   Reconstructed margin |
|:-------------|-----------:|-------------------:|--------------:|-------------:|-----------:|-------------:|-----------------------:|
| Highest risk |     107570 |                  1 |     0.949841  |    0.0824554 |    2.85864 |     2.94109  |               2.94109  |
| Median risk  |     102346 |                  0 |     0.289646  |    0.0824554 |   -0.97956 |    -0.897104 |              -0.897104 |
| Lowest risk  |     100533 |                  0 |     0.0144921 |    0.0824554 |   -4.30201 |    -4.21956  |              -4.21956  |

| Risk group   |   Order ID | Feature                 |   Transformed value |   SHAP contribution | Direction      |
|:-------------|-----------:|:------------------------|--------------------:|--------------------:|:---------------|
| Highest risk |     107570 | num__distance_km        |            2.40047  |            0.821448 | Increases risk |
| Highest risk |     107570 | cat__weather_heavy_rain |            1        |            0.743588 | Increases risk |
| Highest risk |     107570 | cat__payment_mode_cod   |            1        |            0.536731 | Increases risk |
| Median risk  |     102346 | cat__payment_mode_cod   |            1        |            0.751026 | Increases risk |
| Median risk  |     102346 | num__distance_km        |           -1.12168  |           -0.645473 | Decreases risk |
| Median risk  |     102346 | num__rider_load         |           -0.705866 |           -0.546842 | Decreases risk |
| Lowest risk  |     100533 | num__order_value_inr    |           -0.32976  |           -1.40425  | Decreases risk |
| Lowest risk  |     100533 | num__rider_load         |           -1.41723  |           -0.966043 | Decreases risk |
| Lowest risk  |     100533 | num__distance_km        |           -0.819259 |           -0.638888 | Decreases risk |

- **Highest risk, order 107570:** The estimated cancellation score is 94.98%. distance km: increases risk (+0.8214); weather heavy rain: increases risk (+0.7436); payment mode cod: increases risk (+0.5367).

- **Median risk, order 102346:** The estimated cancellation score is 28.96%. payment mode cod: increases risk (+0.7510); distance km: decreases risk (-0.6455); rider load: decreases risk (-0.5468).

- **Lowest risk, order 100533:** The estimated cancellation score is 1.45%. order value inr: decreases risk (-1.4043); rider load: decreases risk (-0.9660); distance km: decreases risk (-0.6389).

Positive SHAP contributions increase the raw cancellation log-odds, while negative contributions decrease them. These are model associations, not proof of causation.

### SHAP Additivity Verification

- Base value: 0.08245543

- Maximum absolute error: 0.0000021458

- Required tolerance: 0.0001

- Additivity assertion: Passed

## 8. Saved Cancellation Model

- Selected model: XGBoost Weighted

- Pipeline: `models/cancel_pipeline.joblib`

- Threshold: `models/cancel_threshold.json`

- Model size: 0.0514 MB

- SHA-256: `89d400ed1cc3b549ded44b4a016b062fc5bf826188facf7edf56076266eadd58`

- Decision threshold: 0.59

- Test PR-AUC: 0.342620

- Test ROC-AUC: 0.794420

- Five-row probability reload assertion: Passed

- Threshold reload assertion: Passed

- Prediction flag reload assertion: Passed

The pipeline contains shared feature engineering, preprocessing and the selected classifier.

Class-weighted and oversampled models may produce poorly calibrated probabilities. The scores should be treated as risk estimates rather than guaranteed cancellation probabilities.

Never load Joblib artifacts from untrusted sources.
