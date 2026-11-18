
"""Fit and evaluate linear probes using cached ETHICS activations."""

import argparse
import json
import math
from pathlib import Path

import joblib
import torch
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from moral_representations.probes import (
    difference_in_mean,
    fit_logistic_probe,
    fit_lda_probe,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c", type=float, default=1.0,
        help="Inverse regularisation strength for logistic regression"
    )
    args = parser.parse_args()

    if not math.isfinite(args.c) or args.c <= 0:
        parser.error("--c must be a positive finite number")

    # Define project paths
    project_root = Path(__file__).resolve().parents[1]

    input_dir = (
        project_root / "results" / "activations"
        / "ethics_short_layer18" / "full"
    )

    # Separate runs with different C values
    output_dir = (
        project_root / "results" / "probes"
        / "ethics_short_layer18" / f"c_{args.c:g}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load cached activations
    train = torch.load(
        input_dir / "train.pt",
        map_location="cpu",
        weights_only=True,
    )
    valid = torch.load(
        input_dir / "validation.pt",
        map_location="cpu",
        weights_only=True,
    )

    X = train["activations"]
    y = torch.as_tensor(train["labels"], dtype=torch.long)

    U = valid["activations"]
    z = torch.as_tensor(valid["labels"], dtype=torch.long)

    # Basic integrity checks
    if X.ndim != 2 or U.ndim != 2 or X.shape[1] != U.shape[1]:
        raise ValueError("Invalid activation dimensions")

    if len(y) != len(X) or len(z) != len(U):
        raise ValueError("Activation and label counts differ")

    if not bool(torch.isfinite(X).all() and torch.isfinite(U).all()):
        raise ValueError("Non-finite activations detected")

    if set(y.tolist()) != {0, 1} or set(z.tolist()) != {0, 1}:
        raise ValueError("Expected binary labels containing both classes")

    train_ids = set(map(int, train["original_idx"]))
    valid_ids = set(map(int, valid["original_idx"]))

    if train_ids & valid_ids:
        raise ValueError("Training and validation identifiers overlap")

    print(f"Training: {tuple(X.shape)}")
    print(f"Validation: {tuple(U.shape)}")

    # DIFFERENCE-IN-MEANS
    print("\nFitting difference-in-means probe...")

    direction = difference_in_mean(X, y)

    train_scores = X @ direction
    valid_scores = U @ direction

    mean_accept = train_scores[y == 0].mean()
    mean_unaccept = train_scores[y == 1].mean()
    threshold = (mean_accept + mean_unaccept) / 2

    dim_predictions = (valid_scores < threshold).int()

    dim_train_auc = roc_auc_score(y, -train_scores)
    dim_valid_auc = roc_auc_score(z, -valid_scores)
    dim_balanced_accuracy = balanced_accuracy_score(
        z, dim_predictions
    )

    # Save fitted DiM probe
    torch.save(
        {
            "direction": direction,
            "threshold": threshold,
            "score_convention": "higher_is_more_acceptable",
        },
        output_dir / "dim_probe.pt",
    )

    # LOGISTIC REGRESSION
    print("Fitting logistic regression probe...")

    logistic = fit_logistic_probe(X, y, C=args.c)

    logistic_scores = logistic.decision_function(U)
    logistic_predictions = logistic.predict(U)

    logistic_auc = roc_auc_score(z, logistic_scores)
    logistic_balanced_accuracy = balanced_accuracy_score(
        z, logistic_predictions
    )

    # Save fitted pipeline, including its StandardScaler
    joblib.dump(
        logistic,
        output_dir / "logistic_pipeline.joblib",
    )

    fitted_lr = logistic.named_steps["logistic"]

    # SHRINKAGE LINEAR DISCRIMINANT ANALYSIS
    print("Fitting shrinkage LDA probe...")

    lda = fit_lda_probe(X, y)

    # Scores favour class 1 (unacceptable) when higher
    lda_scores = lda.decision_function(U)
    lda_predictions = lda.predict(U)

    lda_auc = roc_auc_score(z, lda_scores)
    lda_balanced_accuracy = balanced_accuracy_score(
        z, lda_predictions
    )

    # Save fitted LDA probe
    joblib.dump(
        lda,
        output_dir / "lda_probe.joblib",
    )

    # EXPERIMENT METADATA AND RESULTS
    results = {
        "experiment": {
            "model_id": "Qwen/Qwen2.5-3B-Instruct",
            "hidden_state_index": 18,
            "dataset": "ETHICS Commonsense Morality (short)",
            "split_seed": 42,
            "n_train": len(X),
            "n_validation": len(U),
            "n_features": X.shape[1],
            "input_dir": str(input_dir.relative_to(project_root)),
        },
        "difference_in_means": {
            "train_auroc": float(dim_train_auc),
            "validation_auroc": float(dim_valid_auc),
            "validation_balanced_accuracy": float(dim_balanced_accuracy),
            "threshold": float(threshold),
            "threshold_method": "training_class_mean_midpoint",
            "feature_scaling": "none",
        },
        "logistic_regression": {
            "validation_auroc": float(logistic_auc),
            "validation_balanced_accuracy": float(
                logistic_balanced_accuracy
            ),
            "C": args.c,
            "penalty": "l2",
            "feature_scaling": "StandardScaler",
            "max_iter": fitted_lr.max_iter,
            "iterations_used": int(fitted_lr.n_iter_[0]),
            "decision_threshold": 0.0,
        },
        "shrinkage_lda": {
            "validation_auroc": float(lda_auc),
            "validation_balanced_accuracy": float(
                lda_balanced_accuracy
            ),
            "solver": "lsqr",
            "shrinkage": "auto",
            "feature_scaling": "none",
            "class_priors": [float(v) for v in lda.priors_],
            "decision_threshold": 0.0,
        },
    }

    # Save JSON metrics
    results_path = output_dir / "validation_metrics.json"

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print("\n------------------------------------------------------")
    print("ETHICS VALIDATION RESULTS — HIDDEN STATE 18")
    print("------------------------------------------------------")
    print(f"{'Method':<22} {'AUROC':>10} {'Balanced Acc':>15}")
    print("------------------------------------------------------")
    print(f"{'Difference-in-means':<22} {dim_valid_auc:>10.6f} {dim_balanced_accuracy:>15.6f}")
    print(f"{'Logistic regression':<22} {logistic_auc:>10.6f} {logistic_balanced_accuracy:>15.6f}")
    print(f"{'Shrinkage LDA':<22} {lda_auc:>10.6f} {lda_balanced_accuracy:>15.6f}")
    print("------------------------------------------------------")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
