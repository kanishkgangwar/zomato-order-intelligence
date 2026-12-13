# Part A - Data Foundation and Statistical Audit

## Data Cleaning

| Stage                            |   Rows |   Missing cells |
|:---------------------------------|-------:|----------------:|
| Raw data                         |  12400 |            1245 |
| Step 1: Remove duplicates        |  12000 |            1200 |
| Step 2: Standardise strings      |  12000 |            1440 |
| Step 3: Correct types            |  12000 |            1440 |
| Step 4: Remove impossible values |  11960 |            1437 |

## Validation Results

- All duplicate rows removed.
- All five city names verified.
- Item counts and distances validated.
- All timestamps successfully parsed.
- Order values converted to numeric format.
- Cleaned row count: 11960.
- All assertion checks passed.

Missing values are retained at this stage.
Extreme order values are preserved for Part C.