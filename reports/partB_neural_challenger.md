# Part B Stage 3 - Neural Network Challenger

## 1. Architecture

- Input features: 36

- Hidden layers: 64 and 32 units

- Batch normalisation before ReLU

- Linear output: one logit

- He initialisation

- Manual parameter count: 4673

- Actual parameter count: 4673

- Parameter count assertion: Passed

## 2. Training Configuration

- Optimiser: Adam

- Initial learning rate: 0.001

- Batch size: 256

- Weighted BCEWithLogitsLoss

- Positive weight: 14.277445

- Validation split: 20%, stratified, seed 42

- Scheduler: ReduceLROnPlateau

- Early stopping patience: 8

- Maximum epochs: 60

The fitted Stage 2 feature transformation is reused for all neural inputs. It was fitted on the original training set as required by the assessment; the neural validation subset therefore shares that preprocessing fit. No test orders are used to fit preprocessing or select a threshold.

## 3. Epoch Results

|       Epoch |   Training loss |   Validation PR-AUC |   Learning rate |   Next learning rate |
|------------:|----------------:|--------------------:|----------------:|---------------------:|
|  1.00000000 |      1.29860885 |          0.17897869 |      0.00100000 |           0.00100000 |
|  2.00000000 |      1.13873028 |          0.24288047 |      0.00100000 |           0.00100000 |
|  3.00000000 |      1.08566306 |          0.26705741 |      0.00100000 |           0.00100000 |
|  4.00000000 |      1.05389932 |          0.28174720 |      0.00100000 |           0.00100000 |
|  5.00000000 |      1.02585193 |          0.28559581 |      0.00100000 |           0.00100000 |
|  6.00000000 |      1.00306685 |          0.28912803 |      0.00100000 |           0.00100000 |
|  7.00000000 |      0.98584584 |          0.28629689 |      0.00100000 |           0.00100000 |
|  8.00000000 |      0.96491859 |          0.28534511 |      0.00100000 |           0.00100000 |
|  9.00000000 |      0.94637440 |          0.28202241 |      0.00100000 |           0.00050000 |
| 10.00000000 |      0.93593589 |          0.27635763 |      0.00050000 |           0.00050000 |
| 11.00000000 |      0.93558337 |          0.27760841 |      0.00050000 |           0.00050000 |
| 12.00000000 |      0.92189106 |          0.27278604 |      0.00050000 |           0.00025000 |
| 13.00000000 |      0.91337231 |          0.27191550 |      0.00025000 |           0.00025000 |
| 14.00000000 |      0.91095293 |          0.26852528 |      0.00025000 |           0.00025000 |

- Best epoch: 6

- Best validation PR-AUC: 0.289128

- Early stopping triggered: True

- Epochs completed: 14

- Checkpoint reload assertion: Passed

## 4. Threshold Selection

- Stage 2 threshold: 0.59

- Neural threshold: 0.58

- Neural threshold selected by minimising business cost on validation predictions only.

## 5. Held-out Test Comparison

| Model            |   Threshold |   PR-AUC |   Recall |   Precision |   Cost per 1000 orders |
|:-----------------|------------:|---------:|---------:|------------:|-----------------------:|
| XGBoost Weighted |    0.590000 | 0.342620 | 0.592357 |    0.225182 |            5217.391304 |
| PyTorch MLP      |    0.580000 | 0.262393 | 0.528662 |    0.184035 |            6020.066890 |

## 6. Recommendation

Retain the Stage 2 classifier because the neural challenger does not improve both operating cost and PR-AUC under our selection rule. The existing model is easier to integrate and explain, and avoids additional neural-network deployment complexity.

## 7. Saved Artifact

- models/cancel_mlp.pt

- Saved using torch.save(model.state_dict()).
