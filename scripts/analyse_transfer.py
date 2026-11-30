import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]

PATH = (ROOT
        / "results" 
        / "evaluation" 
        / "ai_transfer_scores.csv")

def calculate_metrics(df):
    labels = df["labels"]

    return {
        "DIM": {
            "AUROC": roc_auc_score(labels, df["dim_score"]),
            "BA": balanced_accuracy_score(labels, df["dim_prediction"])
        },
        "Logistic": {
            "AUROC": roc_auc_score(labels, df["logistic_scores"]),
            "BA": balanced_accuracy_score(labels, df["logistic_prediction"])
        },
        "LDA": {
            "AUROC": roc_auc_score(labels, df["lda_scores"]),
            "BA": balanced_accuracy_score(labels, df["lda_prediction"])
        }
    }

def analyse_actor_swaps(transfer_df):

    # Match human and AI scenarios
    pivot_df = transfer_df.pivot(
        index=["pair_id", "context_id", "category", "labels"],
        columns="actor_type",
        values=["dim_score", "logistic_scores", "lda_scores"]
    )

    # Calculate paired score differences (AI - human)
    pivot_df["dim_diff", ""] = (
        pivot_df[("dim_score", "ai")]
        - pivot_df[("dim_score", "human")]
    )

    pivot_df["logistic_diff", ""] = (
        pivot_df[("logistic_scores", "ai")]
        - pivot_df[("logistic_scores", "human")]
    )

    pivot_df["lda_diff", ""] = (
        pivot_df[("lda_scores", "ai")]
        - pivot_df[("lda_scores", "human")]
    )

    diff_df = pivot_df[["dim_diff", "logistic_diff", "lda_diff"]]

    # Descriptive statistics by moral label
    summary = diff_df.groupby("labels").agg(
        ["count", "mean", "std", "median", "min", "max"]
    )

    # Count differences by sign and moral label
    negative_counts = (diff_df < 0).groupby("labels").sum()
    positive_counts = (diff_df > 0).groupby("labels").sum()
    zero_counts = (diff_df == 0).groupby("labels").sum()

    return {
        "differences": diff_df,
        "summary": summary,
        "negative_counts": negative_counts,
        "positive_counts": positive_counts,
        "zero_counts": zero_counts
    }

def cluster_bootstrap(transfer_df, n_boot=2000, seed=42):

    df = transfer_df.reset_index(drop=True)
    rng = np.random.default_rng(seed)

    # Identify the rows belonging to each context
    blocks = {
        key: group.index.to_numpy()
        for key, group in df.groupby("context_id")
    }

    # Identify contexts within each category
    strata = [
        group["context_id"].unique()
        for _, group in df.groupby("category")
    ]

    def summarise(sample):

        metrics = calculate_metrics(sample)

        result = {
            f"{probe}_{metric}": value
            for probe, values in metrics.items()
            for metric, value in values.items()
        }

        # Pairwise AUROC differences
        for a, b in [
            ("DIM", "Logistic"),
            ("DIM", "LDA"),
            ("LDA", "Logistic")
        ]:
            result[f"{a}-{b}_AUROC"] = (
                metrics[a]["AUROC"]
                - metrics[b]["AUROC"]
            )

        # Mean actor-swap score differences
        for probe, col in [
            ("DIM", "dim_score"),
            ("Logistic", "logistic_scores"),
            ("LDA", "lda_scores")
        ]:
            result[f"{probe}_mean_swap"] = (
                sample.loc[
                    sample["actor_type"] == "ai", col
                ].mean()
                - sample.loc[
                    sample["actor_type"] == "human", col
                ].mean()
            )

        return result

    # Original point estimates
    observed = pd.Series(summarise(df))

    draws = []

    for _ in range(n_boot):

        # Resample contexts within each category
        contexts = np.concatenate([
            rng.choice(ids, size=len(ids), replace=True)
            for ids in strata
        ])

        # Retain every observation in each sampled context
        rows = np.concatenate([
            blocks[c] for c in contexts
        ])

        draws.append(summarise(df.iloc[rows]))

    bootstrap = pd.DataFrame(draws)

    return pd.DataFrame({
        "estimate": observed,
        "lower_95": bootstrap.quantile(0.025),
        "upper_95": bootstrap.quantile(0.975)
    })


def main():
    transfer_df= pd.read_csv(PATH)

    human_df = transfer_df[transfer_df["actor_type"] == "human"]
    ai_df = transfer_df[transfer_df["actor_type"] == "ai"]

    human_results = calculate_metrics(human_df)
    ai_results = calculate_metrics(ai_df)

    results = pd.concat(
        {
            "Human": pd.DataFrame(human_results).T,
            "AI": pd.DataFrame(ai_results).T
        },
        axis=1
    )

    swap_results = analyse_actor_swaps(transfer_df)
    print(swap_results)

    for key, value in swap_results.items():
        value.to_csv(PATH.parent / f"{key}_results.csv")

    bootstrap_results = cluster_bootstrap(transfer_df)

    print(bootstrap_results.round(4))

    bootstrap_results.to_csv(
        PATH.parent / "bootstrap_results.csv"
    )

if __name__ == "__main__":
    main()