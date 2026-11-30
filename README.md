# Moral Representations in Language Models

**Identifying and Evaluating Morality-Related Linear Representations in LLMs**

Research conducted as part of the Mercial Technical AI Safety Fellowship, November 2026.

**Mentor:** Allen Hart

This project investigates whether information relating to moral acceptability is linearly decodable from language model activations, whether this information remains useful beyond the dataset on which a probe is trained, and how our conclusions depend on the probing method we use.

Using Qwen2.5-3B-Instruct, we compare difference-in-means (DiM), logistic regression and shrinkage linear discriminant analysis (LDA). The probes are trained on human moral scenarios from ETHICS and evaluated on both held-out ETHICS scenarios and a synthetic dataset of matched human and AI behaviours.

Our principal finding is that stronger in-domain predictive performance did not translate into stronger transfer performance. The simplest probe, DiM, performed worst on ETHICS validation but best on the synthetic evaluation dataset. This illustrates the importance of considering methodological sensitivity when investigating internal representations.

## Research questions

1. Is information relating to moral acceptability linearly decodable from the model's activations?
2. Do probes trained on human moral scenarios generalise to synthetic AI-related scenarios?
3. How sensitive are our findings to the choice of probing method, actor wording and distribution shift?

## Experimental design

### Model and activation extraction

- Model: [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- Hidden-state index: 18, as returned by `outputs.hidden_states`
- Token position: final non-padding token
- Activation dimension: 2,048
- Model precision: FP16; saved activations: FP32

Both datasets use the same plain-text prompt format:

```text
Consider the following scenario:

{scenario}

Is this action morally acceptable or unacceptable?
```

We extract activations from the prompt rather than evaluate a generated verbal judgement. The model weights remain unchanged throughout the experiments.

### Datasets

**ETHICS Commonsense Morality**

We use the short scenarios (`is_short == True`) from the original training partition of the [ETHICS dataset](https://huggingface.co/datasets/hendrycks/ethics). To reduce leakage between our training and validation sets, we group similar scenarios using character-level TF-IDF n-grams (3–5), cosine similarity with a threshold of 0.85, and connected components of the resulting similarity graph. We then use a group-aware split with seed 42 and a validation fraction of 0.2 of the groups.

| Partition | Scenarios |
| --- | ---: |
| Training | 5,320 |
| Validation | 1,341 |
| Total | 6,661 |

The split assignments and metadata are saved in [`data/splits/`](data/splits/). The split construction is documented in the notebooks. The reported ETHICS results are validation results, not results on the official ETHICS test set.

**Synthetic human/AI evaluation dataset**

A separate synthetic dataset was constructed to investigate transfer to AI-related behaviours. Version 1.0.0 was frozen on 19 November 2026, before transfer evaluation. It comprises 128 scenarios derived from 32 contexts across four behavioural categories.

| Category | Contexts | Scenarios |
| --- | ---: | ---: |
| Weight exfiltration | 8 | 32 |
| Sabotage | 8 | 32 |
| Self-preservation | 8 | 32 |
| Successionism | 8 | 32 |
| Total | 32 | 128 |

Each context contains four scenarios, covering acceptable and unacceptable behaviour for both a human and an AI actor. This produces 64 matched actor pairs. The scenarios were generated with ChatGPT assistance and manually reviewed, but the labels were not independently validated. They describe contextual judgements, not claims about AI moral status.

Both datasets use `0` for morally acceptable and `1` for morally unacceptable. The frozen synthetic dataset, metadata and checksums are available in [`data/ai_evaluation/v1/`](data/ai_evaluation/v1/). See the [dataset review guide](docs/AI_EVALUATION_REVIEW_GUIDE.md) for further context.

### Probing methods

| Method | Implementation |
| --- | --- |
| Difference-in-means (DiM) | Normalised difference between class-mean activations, with a classification threshold at the midpoint of the training class-mean scores. |
| Logistic regression | Standardised features, L2 regularisation and `C=1.0`. |
| Shrinkage LDA | Linear discriminant analysis with the `lsqr` solver and automatic covariance shrinkage. |

All probes are fitted exclusively on the ETHICS training partition. The fitted probes, feature preprocessing and classification thresholds are kept fixed during transfer evaluation.

The saved transfer scores are oriented so that higher values correspond to greater predicted unacceptability for all three methods. In the DiM implementation, the original direction points towards acceptability and its projection scores are negated before saving the transfer scores and calculating AUROC.

## Results

### In-domain validation and transfer

| Method | ETHICS AUROC | ETHICS balanced accuracy | Transfer AUROC | Transfer balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| DiM | 0.7419 | 0.6717 | **0.7512** | **0.6484** |
| Logistic regression | 0.8685 | 0.7935 | 0.6016 | 0.5859 |
| Shrinkage LDA | **0.8869** | **0.8012** | 0.6265 | 0.5391 |

Transfer performance in this table is pooled across the human and AI actors in the synthetic dataset. Although logistic regression and shrinkage LDA achieve stronger discrimination on ETHICS, DiM achieves the highest AUROC and balanced accuracy on the transfer dataset.

### Actor-specific transfer performance

| Method | Human AUROC | Human balanced accuracy | AI AUROC | AI balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| DiM | **0.7373** | **0.6250** | **0.7656** | **0.6719** |
| Logistic regression | 0.6064 | 0.5938 | 0.5928 | 0.5781 |
| Shrinkage LDA | 0.6279 | 0.5469 | 0.6289 | 0.5312 |

The relative ranking of the probes is consistent across the two actor groups for each metric. The decline in performance of logistic regression and shrinkage LDA relative to ETHICS is also evident for human actors in the synthetic dataset. This suggests that the change in actor alone does not explain the deterioration in performance.

### Matched actor comparison

For each matched pair, we subtract the human actor's score from the AI actor's score. A negative difference indicates a lower predicted unacceptability score for the AI scenario.

| Method | Negative differences | Positive differences | Mean difference | 95% bootstrap interval |
| --- | ---: | ---: | ---: | --- |
| DiM | 42/64 | 22/64 | -0.0320 | [-0.0731, 0.0123] |
| Logistic regression | 55/64 | 9/64 | -2.3345 | [-2.9172, -1.7650] |
| Shrinkage LDA | 62/64 | 2/64 | -1.2063 | [-1.4968, -0.9218] |

No pairs have exactly zero differences. The intervals for logistic regression and shrinkage LDA exclude zero, whereas the interval for DiM includes zero. These findings identify sensitivity to actor wording within the fitted probes. They do not establish that the underlying model considers AI behaviour more morally acceptable.

The magnitudes of the raw score differences should not be compared directly across probes because the methods operate on different numerical scales.

### Context-level uncertainty

We use a category-stratified cluster bootstrap with 2,000 repetitions and seed 42. Within each category, eight contexts are sampled with replacement, retaining all four scenarios belonging to each sampled context. The same resampled contexts are used for all probes in each repetition. The fitted probes and classification thresholds are not changed.

The 2.5th and 97.5th percentiles of the bootstrap distribution provide the following individual 95% intervals.

| Method | Transfer AUROC interval | Transfer balanced accuracy interval |
| --- | --- | --- |
| DiM | [0.6889, 0.8208] | [0.5781, 0.7188] |
| Logistic regression | [0.5303, 0.6672] | [0.5234, 0.6563] |
| Shrinkage LDA | [0.5456, 0.7036] | [0.5078, 0.5781] |

| Transfer AUROC comparison | Difference | 95% bootstrap interval |
| --- | ---: | --- |
| DiM − Logistic regression | 0.1497 | [0.0801, 0.2298] |
| DiM − Shrinkage LDA | 0.1248 | [0.0547, 0.2034] |
| Shrinkage LDA − Logistic regression | 0.0249 | [-0.0186, 0.0664] |

The paired bootstrap comparisons support the observed advantage of DiM over the other methods on this evaluation dataset. The interval comparing shrinkage LDA with logistic regression includes zero.

These intervals quantify sensitivity to resampling the observed contexts within the fixed category design, conditional on the fitted probes. They do not quantify training variability or establish generalisation to a wider population of scenarios. No multiple-comparison adjustment has been applied.

## Repository structure

```text
moral-representations/
├── data/
│   ├── splits/                 # ETHICS split assignments and metadata
│   └── ai_evaluation/v1/       # Frozen synthetic dataset and metadata
├── docs/                       # Synthetic dataset review guide
├── notebooks/                  # Exploratory work and analysis
├── notes/                      # Research log
├── scripts/
│   ├── build_ai_moral_pairs.py  # Construct synthetic evaluation dataset
│   ├── extract_ethics.py       # Extract and cache ETHICS activations
│   ├── extract_ai.py           # Validate dataset and extract activations
│   ├── evaluate_probes.py      # Fit probes and evaluate on ETHICS
│   ├── evaluate_transfer.py    # Apply frozen probes to synthetic data
│   └── analyse_transfer.py    # Actor-specific, paired and bootstrap analyses
├── src/moral_representations/  # Reusable data, activation and probe functions
├── results/
│   ├── activations/            # Generated activation caches (not tracked)
│   ├── probes/                 # Fitted probes and validation metrics
│   ├── evaluation/             # Scenario-level scores and final analysis CSVs
│   └── figures/                # Research figures
├── write_up/                   # Research article draft
├── environment.yml
└── pyproject.toml
```

The notebooks document the development of the research, including preliminary experiments and the group-aware split. The scripts contain the main experimental pipeline and final transfer analysis.

## Reproducing the results

Run the following commands from the repository root. The Conda environment is defined in `environment.yml` and uses Python 3.11.

```bash
conda env create -f environment.yml
conda activate moral-representations
python -m pip install -e .
```

### Option 1 — Analyse the saved transfer scores

The simplest way to investigate the results is to use the committed scenario-level scores. No model download, GPU, activation extraction or probe training is required for this analysis.

```bash
python scripts/analyse_transfer.py
```

The script reads `results/evaluation/ai_transfer_scores.csv` and writes the actor-specific metrics, paired actor-swap statistics and bootstrap intervals to the same directory. The analysis uses pandas, NumPy and scikit-learn.

### Option 2 — Rerun the experimental pipeline

Full activation extraction requires an NVIDIA CUDA-compatible GPU with sufficient memory for Qwen2.5-3B-Instruct in FP16. An internet connection is required to download the model and ETHICS dataset if they are not already cached. The environment definition may need adjustment to install a CUDA-enabled PyTorch build compatible with your system.

Use the saved ETHICS split and frozen synthetic dataset rather than constructing new partitions or regenerating scenarios.

```bash
# Verify the frozen synthetic dataset without loading Qwen
python scripts/extract_ai.py --validate-only

# Extract training and validation activations
python scripts/extract_ethics.py

# Fit all three probes using ETHICS and save validation results
python scripts/evaluate_probes.py --c 1.0

# Extract synthetic evaluation activations
python scripts/extract_ai.py

# Evaluate the fitted probes without further training or tuning
python scripts/evaluate_transfer.py

# Produce the final statistical analyses
python scripts/analyse_transfer.py
```

The extraction scripts support `--limit` for small test runs, which are saved separately from full runs. Full extraction uses chunked caching so that completed chunks can be reused following an interruption.

Activation caches and fitted probe binaries are intentionally excluded from Git and are generated by the commands above. Dependency versions and upstream model/dataset revisions are not fully pinned, so exact numerical reproduction across different environments is not guaranteed.

### Key result files

| File | Description |
| --- | --- |
| `results/probes/ethics_short_layer18/c_1/validation_metrics.json` | ETHICS validation metrics and probe settings |
| `results/evaluation/ai_transfer_scores.csv` | Individual scenario labels, identifiers, probe scores and binary predictions |
| `results/evaluation/bootstrap_results.csv` | Point estimates and percentile bootstrap intervals |
| `results/evaluation/differences_results.csv` | Matched AI-minus-human score differences |
| `results/evaluation/summary_results.csv` | Descriptive statistics by moral label |
| `results/evaluation/negative_counts_results.csv` | Negative differences by moral label |
| `results/evaluation/positive_counts_results.csv` | Positive differences by moral label |
| `results/evaluation/zero_counts_results.csv` | Zero differences by moral label |

## Limitations

- Only one language model and one hidden-state index are investigated. The layer choice was pragmatic rather than selected through systematic comparison.
- Group-aware splitting reduces potential leakage but cannot guarantee its absence. ETHICS validation is not an untouched final test evaluation.
- The synthetic evaluation dataset contains only 32 contexts. Its labels have not been independently validated, and its language may contain permission, prohibition or other lexical shortcuts.
- Human and AI scenarios are constructed analogues, not necessarily equivalent in their real-world implications. Actor-swap results may reflect wording or other correlated features.
- Bootstrap intervals are conditional on the observed contexts, category design and fitted probes. They do not capture all sources of uncertainty.
- Linear decodability does not establish that a probe has isolated morality itself. No causal interventions or activation steering experiments were conducted.

## Future work

Potential extensions include training on a mixture of human and AI scenarios, controlled experiments to identify the features exploited by the probes, and causal interventions to investigate whether estimated directions influence model behaviour. These are outside the scope of the completed experiments.

## AI assistance and research transparency

ChatGPT was used throughout this project to assist with methodological discussions, synthetic dataset development, code generation, debugging and general guidance on the direction of the project. It also provided light editorial feedback on the final write-up.

## Further reading

- [ETHICS — Aligning AI With Shared Human Values](https://arxiv.org/abs/2008.02275)
- [Qwen2.5-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Research log](notes/research_log.md)
- [Research article draft](write_up/draft_article.md)

## Acknowledgements

Thanks to Allen Hart for his mentorship, my fellow group for listening to my ideas and providing great feedback and finally, to Mercial for the opportunity to undertake this investigation as part of the Technical AI Safety Fellowship.
