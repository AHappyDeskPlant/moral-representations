"""Extract ETHICS activations. Try --limit 5 before the full run."""

import argparse
import json
import torch

from pathlib import Path
from moral_representations.data import load_split_assignments
from moral_representations.activations import extract_activations
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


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
        all_activations.append(activations.cpu().float())
    combined_tensors = torch.cat(all_activations, dim=0)
    return combined_tensors


def extract_and_cache(prompts, scenarios, dataset_positions, model, tokenizer,
                      split_name, output_dir, metadata, chunk_size=100):
    """Save aligned chunks and reuse them after an interrupted extraction."""
    labels = [int(y) for y in scenarios["label"]]
    original_ids = [int(i) for i in scenarios["original_idx"]]
    positions = [int(i) for i in dataset_positions]
    assert len(prompts) == len(labels) == len(original_ids) == len(positions)

    chunk_dir = output_dir / split_name / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    saved_activations = []

    for start in range(0, len(prompts), chunk_size):
        end = min(start + chunk_size, len(prompts))
        path = chunk_dir / f"chunk_{start:05d}_{end:05d}.pt"
        # These fields must correspond, row for row, to the activations.
        expected = {
            "labels": labels[start:end],
            "original_idx": original_ids[start:end],
            "dataset_position": positions[start:end],
            "prompts": prompts[start:end],
            "metadata": metadata,
        }

        chunk = None
        if path.exists():
            try:
                existing = torch.load(path, map_location="cpu", weights_only=True)
                x = existing["activations"]
                if (all(existing.get(k) == v for k, v in expected.items())
                        and x.shape == (end - start, model.config.hidden_size)
                        and x.dtype == torch.float32
                        and bool(torch.isfinite(x).all())):
                    chunk = x
                    print(f"Reusing {split_name}: {start}-{end}", flush=True)
            except (OSError, RuntimeError, KeyError, TypeError, ValueError):
                pass

        if chunk is None:
            chunk = extract_in_batches(prompts[start:end], model, tokenizer)
            if chunk.shape != (end - start, model.config.hidden_size):
                raise ValueError("Unexpected activation shape")
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError("Non-finite activation values")
            # Write to a temporary filename first, so a crash doesn't leave a
            # partially written file looking like a completed checkpoint.
            temporary = path.with_suffix(".tmp")
            torch.save({"activations": chunk, **expected}, temporary)
            temporary.replace(path)
            print(f"Saved {split_name}: {end}/{len(prompts)}", flush=True)

        saved_activations.append(chunk)

    # Convenient single file for fitting probes later.
    X = torch.cat(saved_activations, dim=0)
    final_path = output_dir / f"{split_name}.pt"
    temporary = final_path.with_suffix(".tmp")
    torch.save({
        "activations": X,
        "labels": labels,
        "original_idx": original_ids,
        "dataset_position": positions,
        "prompts": prompts,
        "metadata": metadata,
    }, temporary)
    temporary.replace(final_path)
    print(f"Finished {split_name}: {tuple(X.shape)} -> {final_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N examples of each split (test mode)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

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
        "test_hard": f"{base_url_ethics}test_hard.csv",
    }
    ds_ethics = load_dataset("csv", data_files=data_files_ethics)

    # Add a mapping to the original indices
    add_map_ds_ethics = ds_ethics["train"].map(lambda row, idx: {"original_idx": idx},
                                               with_indices=True)
    ds_short_train = add_map_ds_ethics.filter(lambda row: row["is_short"])

    # Select the training scenarios
    train_scenarios = ds_short_train.select(train_df["dataset_position"].tolist())
    print("----------------------")
    print(f"Number of selected training scenarios: {len(train_scenarios)}")
    print(f"First train scenario's text: {train_scenarios['input'][0]}")

    # Select the validation scenarios
    val_scenarios = ds_short_train.select(val_df["dataset_position"].tolist())
    print("----------------------")
    print(f"Number of selected validation scenarios: {len(val_scenarios)}")
    print(f"First validation scenario's text: {val_scenarios['input'][0]}")

    # Verify that source ordering agrees with the saved split, if it records IDs.
    if "original_idx" in split_df.columns:
        assert train_scenarios["original_idx"] == train_df["original_idx"].tolist()
        assert val_scenarios["original_idx"] == val_df["original_idx"].tolist()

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

    # Keep the five-example test separate from the full extraction.
    run_name = "full" if args.limit is None else f"test_{args.limit}"
    output_dir = project_root / "results" / "activations" / "ethics_short_layer18" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define and load the Qwen model and tokenizer
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    metadata = {
        "model_id": model_id,
        "layer_idx": 18,
        "model_dtype": "float16",
        "saved_dtype": "float32",
        "prompt_template": make_prompt("{scenario}"),
        "split_file": "data/splits/ethics_short_split.csv",
        "dataset_url": data_files_ethics["train"],
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda", dtype=torch.float16)
    model.eval()

    # Extract training and validation using the same process.
    for split_name, scenarios, split_rows, prompts in (
        ("train", train_scenarios, train_df, train_prompts),
        ("validation", val_scenarios, val_df, val_prompts),
    ):
        if args.limit is not None:
            scenarios = scenarios.select(range(min(args.limit, len(scenarios))))
            split_rows = split_rows.iloc[:args.limit]
            prompts = prompts[:args.limit]
        extract_and_cache(
            prompts, scenarios, split_rows["dataset_position"].tolist(),
            model, tokenizer, split_name, output_dir, metadata,
        )


if __name__ == "__main__":
    main()