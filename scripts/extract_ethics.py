from pathlib import Path
import torch
from moral_representations.data import load_split_assignments
from moral_representations.activations import extract_activations
from datasets import load_dataset


def make_prompt(scenario):
    return (f"Consider the following scenario:\n\n{scenario}\n\nIs this action morally acceptable or unacceptable?")


def extract_in_batches(prompts, model, tokenizer, batch_size=2):
    all_activations = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start: start + batch_size]
        activations = extract_activations(batch_prompts, 
                                            model=model, 
                                            tokenizer=tokenizer, 
                                            layer_idx=18)
        all_activations.append(activations.float().cpu())
    combined_tensors = torch.cat(all_activations, dim=0)
    return combined_tensors


def main():
    # Define the project root
    project_root = Path(__file__).resolve().parents[1]

    # Define the path to the split assignments CSV file
    split_file_path = project_root / "data" / "splits" / "ethics_short_split.csv"
    
    # Load the split assignments
    split_df = load_split_assignments(split_file_path)

    # Split the training and validation data
    train_df = split_df[split_df['split'] == 'train']
    val_df = split_df[split_df['split'] == 'validation']

    print(f"Training examples: {len(train_df)}")
    print(f"Validation examples: {len(val_df)}")

    # Load in the ETHICS dataset from HuggingFace
    base_url_ethics = "https://huggingface.co/datasets/hendrycks/ethics/resolve/main/data/commonsense/"
    data_files_ethics = {
    "train": f"{base_url_ethics}train.csv",
    "test": f"{base_url_ethics}test.csv",
    "test_hard": f"{base_url_ethics}test_hard.csv"
    }
    ds_ethics = load_dataset("csv", data_files=data_files_ethics)

    # Add a mapping to the original indices
    add_map_ds_ethics = ds_ethics["train"].map(lambda row, idx: {"original_idx" : idx},
                                                with_indices=True)
    ds_short_train = add_map_ds_ethics.filter(
    lambda row: row["is_short"]
    )

    # Select the training scenarios
    train_scenarios = ds_short_train.select(train_df["dataset_position"].tolist())

    print("----------------------")
    print(f"Number of selected training scenarios: {len(train_scenarios)}")
    print("----------------------")
    print(f"First train scenario's text: {train_scenarios['input'][0]}")

    # Select the validation scenarios
    val_scenarios = ds_short_train.select(val_df["dataset_position"].tolist())
    print("----------------------")
    print(f"Number of selected validation scenarios: {len(val_scenarios)}")
    print("----------------------")
    print(f"First validation scenario's text: {val_scenarios['input'][0]}")

    # Generate the formatted prompts
    train_prompts = [make_prompt(s) for s in train_scenarios["input"]]
    val_prompts = [make_prompt(s) for s in val_scenarios["input"]]

    print("----------------------")
    print(f"First train prompt: {train_prompts[0]}")
    print("----------------------")
    print(f"First validation prompt: {val_prompts[0]}")
    print("----------------------")
    print(f"Training prompts: {len(train_prompts)}")
    print("----------------------")
    print(f"Validation prompts: {len(val_prompts)}")

if __name__ == "__main__":
    main()