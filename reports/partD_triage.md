# Part D — Support assistant

## Ticket triage

Backend — Qwen/Qwen2.5-0.5B-Instruct

Both prompts use the same 100 tickets (seed 42). All six examples passed the text-disjointness check. Invalid outputs count as errors and missed true labels. They are listed alongside the six-class matrix.

### zero_shot

Accuracy 0.0%, invalid rate 100.0%

| label | precision | recall | invalid |
| --- | --- | --- | --- |
| delivery_delay | 0.00000 | 0.00000 | 18 |
| refund | 0.00000 | 0.00000 | 13 |
| wrong_item | 0.00000 | 0.00000 | 18 |
| payment_failure | 0.00000 | 0.00000 | 23 |
| food_quality | 0.00000 | 0.00000 | 15 |
| account | 0.00000 | 0.00000 | 13 |

Rows are actual labels and columns are predictions.

| category | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 0 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 0 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 0 |

### few_shot

Accuracy 70.0%, invalid rate 3.0%

| label | precision | recall | invalid |
| --- | --- | --- | --- |
| delivery_delay | 0.88235 | 0.83333 | 0 |
| refund | 0.00000 | 0.00000 | 1 |
| wrong_item | 0.56250 | 1.00000 | 0 |
| payment_failure | 0.67647 | 1.00000 | 0 |
| food_quality | 1.00000 | 0.06667 | 2 |
| account | 1.00000 | 1.00000 | 0 |

Rows are actual labels and columns are predictions.

| category | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | --- | --- | --- | --- | --- | --- |
| delivery_delay | 15 | 0 | 3 | 0 | 0 | 0 |
| refund | 1 | 0 | 0 | 11 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 1 | 0 | 11 | 0 | 1 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

The examples changed 97 predictions. They corrected 70 errors and introduced 0 new errors. This comparison measures only the sampled ticket texts. Repeated complaints limit generalisation.
