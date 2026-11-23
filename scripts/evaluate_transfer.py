import torch
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from moral_representations.probes import (difference_in_mean, 
                                          fit_logistic_probe, 
                                          fit_lda_probe)
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]

PATH_AI = (ROOT 
           / "results" 
           / "activations" 
           / "ai_morality_layer18_v1" 
           / "full" 
           / "ai.pt"
        )

PATH_DIM = (ROOT
            / "results"
            / "probes"
            / "ethics_short_layer18"
            / "c_1"
            / "dim_probe.pt"
        )

PATH_LOGISTIC_PIPELINE = (ROOT
                        / "results"
                        / "probes"
                        / "ethics_short_layer18"
                        / "c_1"
                        / "logistic_pipeline.joblib"
                    )

PATH_LDA_PROBE = (ROOT
                / "results"
                / "probes"
                / "ethics_short_layer18"
                / "c_1"
                / "lda_probe.joblib"
            )

def main():
    # Load the activations and probes
    load_ai_activations = torch.load(PATH_AI, 
                                     map_location="cpu", 
                                     weights_only=True)
    dim_probe = torch.load(PATH_DIM, 
                            map_location="cpu", 
                            weights_only=True)
    load_logistic_pipeline = joblib.load(PATH_LOGISTIC_PIPELINE)
    load_lda_probe = joblib.load(PATH_LDA_PROBE)

    # Check we are using the right classes
    assert np.array_equal(load_lda_probe.classes_, [0, 1])
    assert np.array_equal(load_logistic_pipeline.classes_, [0, 1])

    # Extract the activations and probes
    ai_activations = load_ai_activations["activations"]
    ai_labels = load_ai_activations["labels"]

    # AI data
    print("AI activations:", ai_activations.shape)
    print("AI labels:", len(ai_labels))

    # Difference-in-means
    print("\nDiM direction:", dim_probe["direction"].shape)
    print("DiM threshold:", dim_probe["threshold"])
    print("DiM convention:", dim_probe["score_convention"])

    # Logistic regression
    print("\nLogistic pipeline steps:", load_logistic_pipeline.named_steps.keys())
    print("Logistic classes:", load_logistic_pipeline.classes_)
    print("Logistic features:", load_logistic_pipeline.n_features_in_)

    # LDA
    print("\nLDA classes:", load_lda_probe.classes_)
    print("LDA features:", load_lda_probe.n_features_in_)

    # Scoring and prediction

    #------DiM---------------

    # Get trained direction and threshold from the Human scenarios
    direction = dim_probe["direction"]
    threshold = dim_probe["threshold"]

    # Get the scores and predictions
    dim_ai = ai_activations @ direction
    dim_ai_predictions = (dim_ai < threshold).int()

    # Compute AUROC and Balanced Accuracy
    dim_auroc = roc_auc_score(ai_labels, -dim_ai)
    dim_balanced_accuracy = balanced_accuracy_score(ai_labels, dim_ai_predictions)

    print(f"\nDiM AUROC: {dim_auroc:.6f}")
    print(f"DiM balanced accuracy: {dim_balanced_accuracy:.6f}")

    #------Logistic---------------

    # Get scores and predictions
    logistic_scores = load_logistic_pipeline.decision_function(ai_activations)
    logistic_predictions = load_logistic_pipeline.predict(ai_activations)

    # Compute AUROC and Balanced Accuracy
    logistic_auroc = roc_auc_score(ai_labels, logistic_scores)
    logistic_balanced_accuracy = balanced_accuracy_score(ai_labels, logistic_predictions)

    print(f"\nLogistic AUROC: {logistic_auroc:.6f}")
    print(f"Logistic balanced accuracy: {logistic_balanced_accuracy:.6f}")

    #------LDA---------------

    # Get scores and predictions
    lda_scores = load_lda_probe.decision_function(ai_activations)
    lda_predictions = load_lda_probe.predict(ai_activations)

    # Compute AUROC and Balanced Accuracy
    lda_auroc = roc_auc_score(ai_labels, lda_scores)
    lda_balanced_accuracy = balanced_accuracy_score(ai_labels, lda_predictions)

    print(f"\nLDA AUROC: {lda_auroc:.6f}")
    print(f"LDA balanced accuracy: {lda_balanced_accuracy:.6f}")

    # Create a dataframe with relevant data
    scenario_data = {
    "scenario_id": load_ai_activations["scenario_id"],
    "pair_id": load_ai_activations["pair_id"],
    "context_id": load_ai_activations["context_id"],
    "actor_type": load_ai_activations["actor_type"],
    "category": load_ai_activations["category"],
    "labels": load_ai_activations["labels"]
    }
    scenario_df = pd.DataFrame(scenario_data)

    # Add the scores and predictions to df
    scenario_df["dim_score"] = -dim_ai.detach().cpu().numpy()
    scenario_df["logistic_scores"] = np.array(logistic_scores)
    scenario_df["lda_scores"] = np.array(lda_scores)
    scenario_df["dim_prediction"] = dim_ai_predictions.detach().cpu().numpy()
    scenario_df["logistic_prediction"] = np.array(logistic_predictions)
    scenario_df["lda_prediction"] = np.array(lda_predictions)

    # Check for NA values
    assert scenario_df.isna().sum().sum() == 0

    # Save df to csv
    PATH_SAVE_DF = (ROOT
                    / "results"
                    / "evaluation"
                    / "ai_transfer_scores.csv")
    PATH_SAVE_DF.parent.mkdir(parents=True, exist_ok=True)
    scenario_df.to_csv(PATH_SAVE_DF, index=False)

    # Check the file was created correctly
    if PATH_SAVE_DF.is_file():
        print(f"\nSuccessfully saved CSV to: {PATH_SAVE_DF.resolve()}")
    else:
        print("\nWarning: CSV file was not found!")
    
if __name__ == "__main__":
    main()