# Moral Representations in Language Models

Research conducted as part of the Mercial Technical AI Safety Fellowship, November 2026, under the mentorship of Allen Hart.

We investigate whether moral acceptability is linearly decodable from language model activations and how well different probing methods generalise beyond their training dataset. We train three linear probes on human moral scenarios from [ETHICS](https://huggingface.co/datasets/hendrycks/ethics) and evaluate them on held-out ETHICS scenarios and 128 synthetic human and AI scenarios.

**[Read the research article](write_up/draft_article.md)** for the methodology, findings and limitations.

## Main results

| Probe | ETHICS validation AUROC | Transfer AUROC |
| --- | ---: | ---: |
| Difference-in-means (DiM) | 0.7419 | **0.7512** |
| Logistic regression | 0.8685 | 0.6016 |
| Shrinkage LDA | **0.8869** | 0.6265 |

Better in-domain performance did not translate into better transfer performance. DiM performed best on the synthetic dataset, which includes both human and AI actors. These results demonstrate the sensitivity of our findings to probe choice, not that we have isolated morality itself.

## Where to find things

| I want to… | Location |
| --- | --- |
| Read the research | [Article](write_up/draft_article.md) |
| View the datasets | [ETHICS splits](data/splits/) · [Synthetic dataset](data/ai_evaluation/v1/) · [Review guide](docs/AI_EVALUATION_REVIEW_GUIDE.md) |
| View the results | [ETHICS metrics](results/probes/ethics_short_layer18/c_1/validation_metrics.json) · [Transfer scores](results/evaluation/ai_transfer_scores.csv) · [Statistical analyses](results/evaluation/) · [Figures](results/figures/) |
| Inspect the implementation | [Scripts](scripts/) · [Core functions](src/moral_representations/) |
| Explore the research process | [Notebooks](notebooks/) · [Research log](notes/research_log.md) |

## Reproducing the results

Run from the repository root.

```bash
conda env create -f environment.yml
conda activate moral-representations
python -m pip install -e .
```

### Option 1. Analyse the saved results (no GPU required)

```bash
python scripts/analyse_transfer.py
```

Uses the committed transfer scores to reproduce actor-specific metrics, matched actor comparisons and bootstrap intervals in `results/evaluation/`. No model download or probe training is required.

### Option 2. Rerun the full experiment

Requires an NVIDIA CUDA-compatible GPU with sufficient memory for [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) in FP16 and internet access for uncached downloads. The environment may require a compatible CUDA-enabled PyTorch build. Activations are extracted from hidden-state index 18 at the final non-padding token.

```bash
python scripts/extract_ai.py --validate-only
python scripts/extract_ethics.py
python scripts/evaluate_probes.py --c 1.0
python scripts/extract_ai.py
python scripts/evaluate_transfer.py
python scripts/analyse_transfer.py
```

Use the saved ETHICS split and frozen synthetic dataset. Extraction supports `--limit` for small test runs and chunked caching for resuming interrupted runs. Activation caches and fitted probe binaries are generated locally. Dependencies and upstream revisions are not fully pinned, so exact numerical reproduction is not guaranteed.

## AI assistance and research transparency

ChatGPT was used throughout this project to assist with methodological discussions, synthetic dataset development, code generation, debugging and general guidance on the direction of the project. It also provided light editorial feedback on the final write-up.

## Acknowledgements

Thanks to Allen Hart for his mentorship, my fellow group for listening to my ideas and providing great feedback and finally, to Mercial for the opportunity to undertake this investigation as part of the Technical AI Safety Fellowship.
