from pathlib import Path
import sys
import json
import random

import numpy as np
import pandas as pd
import joblib
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.neural_model import (
    CancelMLP,
    verify_parameter_count
)
from src.cancel_model import (
    classification_metrics,
    threshold_sweep
)


def transform_data(pipeline, df):

    features = (
        pipeline.named_steps["features"]
        .transform(df)
    )

    transformed = (
        pipeline.named_steps["preprocessor"]
        .transform(features)
    )

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed, dtype=np.float32
    )

    assert np.isfinite(transformed).all()

    return transformed


def get_logits(model, features):

    model.eval()

    with torch.no_grad():
        return model(features).clone()


def main():

    SEED = 42

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    # Load existing Stage 2 pipeline
    pipeline = joblib.load(
        "models/cancel_pipeline.joblib"
    )

    threshold_info = json.loads(
        Path("models/cancel_threshold.json")
        .read_text(encoding="utf-8")
    )

    stage2_threshold = threshold_info["threshold"]

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    excluded = [
        "cancelled",
        "refund_issued",
        "delivery_time_min"
    ]

    X_train = train.drop(columns=excluded)
    X_test = test.drop(columns=excluded)

    y_train = train["cancelled"].to_numpy()
    y_test = test["cancelled"].to_numpy()

    # Stratified neural validation split
    fit_idx, val_idx = train_test_split(
        np.arange(len(train)),
        test_size=0.2,
        random_state=SEED,
        stratify=y_train
    )

    # Reuse Stage 2 fitted preprocessing.
    # Do not run SMOTE during transformation.
    X = transform_data(pipeline, X_train)

    X_fit = torch.tensor(X[fit_idx])
    X_val = torch.tensor(X[val_idx])

    y_fit = torch.tensor(
        y_train[fit_idx],
        dtype=torch.float32
    )

    y_val = y_train[val_idx]

    input_dim = X.shape[1]

    # Create neural network
    model = CancelMLP(input_dim)

    manual, actual = verify_parameter_count(
        model, input_dim
    )

    print("Input features:", input_dim)
    print("Manual parameter count:", manual)
    print("Actual parameter count:", actual)

    # Positive-class weighting
    negatives = float((y_fit == 0).sum())
    positives = float((y_fit == 1).sum())

    positive_weight = negatives / positives

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    loader = DataLoader(
        TensorDataset(X_fit, y_fit),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    Path("models").mkdir(exist_ok=True)
    checkpoint = Path("models/cancel_mlp.pt")

    history = []
    best_ap = -np.inf
    best_epoch = 0
    best_logits = None
    wait = 0
    patience = 8
    stopped_early = False

    # Neural training loop
    for epoch in range(1, 61):

        model.train()

        total_loss = 0.0
        total_samples = 0

        lr_used = optimizer.param_groups[0]["lr"]

        for features, labels in loader:

            # 1. Zero gradients
            optimizer.zero_grad()

            # 2. Forward pass
            logits = model(features)

            # 3. Compute loss
            loss = criterion(logits, labels)

            # 4. Backpropagation
            loss.backward()

            # 5. Update parameters
            optimizer.step()

            total_loss += (
                loss.item() * len(labels)
            )

            total_samples += len(labels)

        epoch_loss = total_loss / total_samples

        # Validation without gradient tracking
        val_logits = get_logits(model, X_val)

        val_probabilities = torch.sigmoid(
            val_logits
        ).numpy()

        val_ap = average_precision_score(
            y_val, val_probabilities
        )

        scheduler.step(val_ap)

        next_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "Epoch": epoch,
            "Training loss": epoch_loss,
            "Validation PR-AUC": val_ap,
            "Learning rate": lr_used,
            "Next learning rate": next_lr
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {epoch_loss:.6f} | "
            f"Validation PR-AUC: {val_ap:.6f} | "
            f"LR: {next_lr:.8f}"
        )

        # Save best model
        if val_ap > best_ap:

            best_ap = val_ap
            best_epoch = epoch
            best_logits = val_logits.clone()

            torch.save(
                model.state_dict(),
                checkpoint
            )

            wait = 0

        else:
            wait += 1

        if wait >= patience:

            stopped_early = True

            print("Early stopping at epoch:", epoch)

            break

    # Reload checkpoint into a fresh model
    reloaded = CancelMLP(input_dim)

    reloaded.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    reloaded_logits = get_logits(
        reloaded, X_val
    )

    np.testing.assert_allclose(
        best_logits.numpy(),
        reloaded_logits.numpy(),
        atol=1e-6,
        rtol=0
    )

    print("Checkpoint reload assertion passed.")

    # Choose neural threshold using validation only
    validation_probabilities = torch.sigmoid(
        reloaded_logits
    ).numpy()

    sweep, neural_threshold = threshold_sweep(
        y_val,
        validation_probabilities
    )

    assert len(sweep) == 91

    # Test evaluation after selection
    test_tensor = torch.tensor(
        transform_data(pipeline, X_test)
    )

    neural_probabilities = torch.sigmoid(
        get_logits(reloaded, test_tensor)
    ).numpy()

    stage2_probabilities = (
        pipeline.predict_proba(X_test)[:, 1]
    )

    neural_result = classification_metrics(
        y_test,
        neural_probabilities,
        neural_threshold
    )

    stage2_result = classification_metrics(
        y_test,
        stage2_probabilities,
        stage2_threshold
    )

    neural_result["Model"] = "PyTorch MLP"

    stage2_result["Model"] = threshold_info.get(
        "model", "Stage 2 classifier"
    )

    comparison = pd.DataFrame([
        stage2_result,
        neural_result
    ])

    columns = [
        "Model",
        "Threshold",
        "PR-AUC",
        "Recall",
        "Precision",
        "Cost per 1000 orders"
    ]

    comparison = comparison[columns]

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    neural_cost = neural_result[
        "Cost per 1000 orders"
    ]

    stage2_cost = stage2_result[
        "Cost per 1000 orders"
    ]

    if (
        neural_cost < stage2_cost
        and neural_result["PR-AUC"]
        >= stage2_result["PR-AUC"]
    ):

        recommendation = (
            "The neural challenger is a candidate "
            "for serving because it achieves lower "
            "operating cost and at least comparable "
            "PR-AUC. Its reduced interpretability "
            "requires additional explanation and "
            "monitoring before deployment."
        )

    else:

        recommendation = (
            "Retain the Stage 2 classifier because "
            "the neural challenger does not improve "
            "both operating cost and PR-AUC under "
            "our selection rule. The existing model "
            "is easier to integrate and explain, "
            "and avoids additional neural-network "
            "deployment complexity."
        )

    epoch_table = pd.DataFrame(history)

    report = [
        "# Part B Stage 3 - Neural Network Challenger",

        "## 1. Architecture",

        f"- Input features: {input_dim}",
        "- Hidden layers: 64 and 32 units",
        "- Batch normalisation before ReLU",
        "- Linear output: one logit",
        "- He initialisation",
        f"- Manual parameter count: {manual}",
        f"- Actual parameter count: {actual}",
        "- Parameter count assertion: Passed",

        "## 2. Training Configuration",

        "- Optimiser: Adam",
        "- Initial learning rate: 0.001",
        "- Batch size: 256",
        "- Weighted BCEWithLogitsLoss",
        f"- Positive weight: {positive_weight:.6f}",
        "- Validation split: 20%, stratified, seed 42",
        "- Scheduler: ReduceLROnPlateau",
        "- Early stopping patience: 8",
        "- Maximum epochs: 60",

        "The fitted Stage 2 feature transformation "
        "is reused for all neural inputs. It was "
        "fitted on the original training set as "
        "required by the assessment; the neural "
        "validation subset therefore shares that "
        "preprocessing fit. No test orders are used "
        "to fit preprocessing or select a threshold.",

        "## 3. Epoch Results",

        epoch_table.to_markdown(
            index=False, floatfmt=".8f"
        ),

        f"- Best epoch: {best_epoch}",
        f"- Best validation PR-AUC: {best_ap:.6f}",
        f"- Early stopping triggered: {stopped_early}",
        f"- Epochs completed: {len(history)}",
        "- Checkpoint reload assertion: Passed",

        "## 4. Threshold Selection",

        f"- Stage 2 threshold: {stage2_threshold:.2f}",
        f"- Neural threshold: {neural_threshold:.2f}",
        "- Neural threshold selected by minimising "
        "business cost on validation predictions only.",

        "## 5. Held-out Test Comparison",

        comparison.to_markdown(
            index=False, floatfmt=".6f"
        ),

        "## 6. Recommendation",

        recommendation,

        "## 7. Saved Artifact",

        "- models/cancel_mlp.pt",
        "- Saved using torch.save(model.state_dict())."
    ]

    Path("reports").mkdir(exist_ok=True)

    Path("reports/partB_neural_challenger.md").write_text(
        "\n\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\nBest epoch:", best_epoch)
    print("Neural threshold:", neural_threshold)
    print(recommendation)
    print("Neural challenger completed successfully.")


if __name__ == "__main__":
    main()