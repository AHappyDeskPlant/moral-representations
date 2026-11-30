import pandas as pd

from pathlib import Path
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]

PATH = (ROOT
        / "results" 
        / "evaluation" 
        / "ai_transfer_scores.csv")

transfer_df= pd.read_csv(PATH)

human_df = transfer_df[transfer_df["actor_type"] == "human"]
ai_df = transfer_df[transfer_df["actor_type"] == "ai"]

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

human_results = calculate_metrics(human_df)
ai_results = calculate_metrics(ai_df)

results = pd.concat(
    {
        "Human": pd.DataFrame(human_results).T,
        "AI": pd.DataFrame(ai_results).T
    },
    axis=1
)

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

swap_results = analyse_actor_swaps(transfer_df)