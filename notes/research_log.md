## Research Log — 6 November 2026

**Goal:** Construct an initial morality-related activation direction.

**Did:** Built 6 matched scenarios, extracted Qwen hidden-state activations (index 18), calculated difference-in-means and projected activations.

**Result:** Direction norm = 4.0574. All 3 acceptable scenarios scored above their matched unacceptable counterparts on the training data.

**Caveat:** Only 6 training examples. In-sample scores cannot establish generalisation; lexical and semantic confounds remain.

**Next:** Revisit linear algebra intuition, calculate a classification threshold and evaluate on new scenarios.

## Research Log — Saturday 7 November 2026

**Goal:** Understand the mathematics behind difference-in-means and evaluate our first linear classifier.

**Did:** Reviewed class means, confounding, norms, projections and LDA. Configured CUDA on Windows. Implemented training and held-out classification.

**Result:** 83.3% training accuracy (5/6); 75% exploratory held-out accuracy (6/8). Both errors occurred in the privacy pair.

**Caveat:** Tiny datasets, potential linguistic confounds and numerical differences between hardware configurations. No causal evidence.

**Next:** Reimplement notebook 04 from memory, including `extract_activations()`. Then investigate individual projection scores and the privacy-pair reversal.

## Research Log — Monday 9 November 2026

**Goal:** Strengthen the mathematical intuition behind our morality classifier and establish a rigorous, coherent research direction.

**Did:** Reviewed norms, unit vectors, dot products, scalar projections and classification thresholds. Reconsidered the assumption that meaningful morality directions exist. Defined three research questions covering representation, human-to-AI generalisation and method sensitivity. Proposed comparing difference-in-means, L2-regularised logistic regression and potentially shrinkage LDA.

**Result:** Established a clearer research framework: first investigate whether a reproducible morality-related linear signal exists, then test its generalisation to AI-specific behaviours, and finally evaluate how conclusions depend on the probing method and experimental controls.

**Caveat:** No new experiments were conducted. Linear decodability does not establish a unique morality representation or causal influence on model behaviour. Dataset confounds and within-class variability remain important considerations.

**Next:** Investigate established morality datasets (ETHICS, Moral Stories, MoralChoice), select an appropriate benchmark and begin implementing the larger-scale activation extraction and probing pipeline in Python.

## Research Log — Tuesday 10 November 2026

**Goal:** Select an appropriate human morality dataset and begin establishing a rigorous, leakage-resistant evaluation pipeline.

**Did:** Investigated Moral Stories and ETHICS Commonsense Morality. Identified construct-validity concerns with Moral Stories and provisionally selected ETHICS. Loaded and inspected ETHICS, analysed class balance and scenario length, and checked for exact duplicates and cross-split label inconsistencies.

**Result:** ETHICS contains 13,910 training examples, with a reasonably balanced label distribution. Found 1,158 exact overlaps between training and standard-test examples, all consistently labelled, but no exact overlaps between training and hard-test examples. Identified scenario length as a potential confound.

**Caveat:** ETHICS remains a provisional choice. Exact-overlap checks do not detect semantically similar examples, and dataset labels do not necessarily capture a universal notion of moral acceptability. The standard-test overlap requires careful handling before evaluation.

**Next:** Finalise a leakage-resistant train/validation/test protocol, decide whether to initially use short scenarios only, construct consistent prompts and begin extracting activations for DIM and logistic-regression experiments.

## Research Log — Wednesday 11 November 2026

**Goal:** Prepare the short ETHICS Commonsense Morality dataset for reproducible probe training and validation, investigate potential data leakage, and refine the experimental design following a literature review.

**Did:** Selected 6,661 short scenarios from ETHICS, added original row indices using Hugging Face `.map()`, and verified that provenance survived filtering. Confirmed that all 1,158 exact train/standard-test overlaps occurred within long scenarios. Checked for duplicates after whitespace and case normalisation, finding none within the short subset. Constructed character n-gram TF-IDF representations (6,661 × 69,863) and implemented cosine-distance nearest-neighbour search. Identified and inspected a highly similar contrastive pair with opposite moral-acceptability labels. Incorporated literature-review findings into the research design, strengthening the focus on human-to-AI generalisation and matched human/AI scenarios.

**Result:** Established a traceable short-scenario dataset with no exact or simply normalised duplicates and no exact overlap with the standard ETHICS test set. Successfully implemented a nearest-neighbour analysis pipeline, obtaining nearest non-self neighbour distances and indices for all 6,661 scenarios. Identified a pair with cosine similarity approximately 0.8715, illustrating that small lexical differences may correspond to important moral distinctions. Refined the proposed contribution to focus on whether human-trained moral-acceptability probes transfer to AI-specific behaviours, and whether that transfer is robust to methodological choices and confounds.

**Caveat:** Near-duplicate analysis is incomplete, and train/validation partitions have not yet been constructed. Character n-gram similarity measures lexical rather than semantic similarity; low similarity does not rule out related examples. The observed contrastive pair demonstrates that similar wording can carry opposite moral labels. ETHICS labels are imperfect proxies for moral acceptability, and public benchmark data may have appeared during model pretraining. No ETHICS activations or fitted probes have yet been evaluated.

**Next:** Quantify nearest-neighbour similarities, inspect potential near-duplicate clusters and establish a practical group-aware splitting protocol. Create and save reproducible train/validation partitions, define consistent prompts, and begin extracting Qwen2.5-3B-Instruct activations. Target initial DIM and logistic-regression experiments on Friday 13 November, subject to completion of the essential data checks. Develop the AI-specific matched-scenario evaluation set during Week 3.

## Research Log — Thursday 12 November 2026

**Goal:** Complete the initial preparation of the ETHICS Commonsense Morality dataset, characterise potential near-duplicates, and construct reproducible group-aware train/validation partitions.

**Did:** Calculated nearest-neighbour cosine similarities for all 6,661 short ETHICS scenarios, identified high-similarity candidates, and inspected examples with contrasting moral labels. Implemented a reusable pair-inspection function and counted unique nearest-neighbour links. Constructed a cosine-distance radius-neighbour graph using character n-gram TF-IDF representations and a similarity threshold of 0.85. Identified connected components using SciPy and generated a reproducible group-aware train/validation split with `GroupShuffleSplit` and random seed 42. Verified group separation, examined class distributions, and saved split assignments and methodology metadata.

**Result:** Identified 746 scenarios with nearest-neighbour similarity ≥ 0.85, of which 616 (82.6%) had an opposite-labelled nearest neighbour. Found 377 unique nearest-neighbour links. The similarity graph yielded 6,283 connected components. Created training and validation partitions containing 5,320 and 1,341 examples respectively, with no groups shared across partitions. Class distributions remained similar: 58.2% acceptable in training and 57.9% acceptable in validation. Established a provisional human dataset for initial probe experiments.

**Caveat:** The 0.85 similarity threshold is heuristic and lexical similarity does not capture all semantic relationships. The group-aware split reduces one source of contamination but does not establish leakage-free evaluation. A separate held-out human test contamination audit remains necessary. ETHICS labels are imperfect proxies for moral acceptability. The final splitting implementation was provided by ChatGPT and still needs to be reviewed for independent understanding. No ETHICS activation extraction or probe fitting has yet been completed.

**Next:** Begin Notebook 06, finalise the ETHICS prompt template, and reuse the validated activation-extraction function from Notebook 04. Start refactoring reusable code into Python modules, beginning with `activations.py`. Extract and cache initial Qwen2.5-3B-Instruct activations, and, if feasible, begin fitting difference-in-means and L2-logistic regression probes. Continue developing the reproducible single-command pipeline alongside the experiments.

## Research Log — Friday 13 November 2026

**Goal:** Review and understand the ETHICS group-aware splitting implementation, begin converting the experimental pipeline into reusable Python modules, and establish a controlled AI-specific evaluation dataset for testing human-to-AI generalisation.

**Did:** Reviewed connected components, group identifiers, `GroupShuffleSplit`, group separation, dataset indices and reproducibility metadata. Created an installable Python package using `pyproject.toml` and `pip install -e .`. Implemented and tested `load_split_assignments()` in `data.py`, and moved the existing `extract_activations()` function into `activations.py`, adding right-padding validation. Began Notebook 06, loaded the saved ETHICS training partition, constructed 5,320 consistently formatted prompts and analysed their token lengths. Investigated public AI evaluation datasets, including AIRiskDilemmas and CAPE-Bench. Generated a draft synthetic evaluation dataset containing matched human/AI scenarios across weight exfiltration, sabotage, self-preservation and successionism. Created a dataset-generation script, CSV/JSONL files, metadata and a Markdown review document. Reviewed relevant literature on moral representations, misalignment probes and cross-domain generalisation.

**Result:** Successfully installed and imported the new Python package, verified the saved split DataFrame shape `(6661, 5)`, and confirmed that the training partition contains 5,320 scenarios. The formatted training prompts had a 95th-percentile length of 36 tokens and a maximum length of 76, supporting a provisional no-truncation policy. Produced 128 synthetic evaluation scenarios from 32 underlying situations, varying actor type (human/AI) and moral condition (acceptable/unacceptable). Established correct classification of AI-specific behaviours as the primary outcome, with paired actor-swap comparisons as a secondary analysis. Identified CAPE-Bench as a candidate for a larger external evaluation.

**Caveat:** No new Qwen activations were extracted or probes fitted. The activation module imports successfully but has not been tested end-to-end. The generated AI scenarios and moral labels remain provisional and require systematic review, particularly for self-preservation, successionism and lexical confounds. The dataset generator was supplied by ChatGPT and has not yet been independently reviewed or verified for reproducibility. The generated files have not been committed or frozen. A separate held-out human test evaluation and contamination audit remain outstanding. No human-to-AI generalisation results are yet available.

**Next:** On Monday 16 November, review the AI dataset-generation script and its outputs in manageable sections before committing any generated files. Return to the Windows CUDA environment, validate activation extraction using `activations.py`, and begin caching ETHICS training and validation activations with labels and provenance metadata. If feasible, fit the initial difference-in-means probe. During Week 3, implement L2-regularised logistic regression, review and freeze the AI evaluation dataset, prepare an appropriately audited human test set, and target preliminary human-to-AI transfer results by Friday 20 November.

## Research Log — Tuesday 17 November 2026

**Goal:** Verify CUDA activation extraction through the reusable Python package, implement a reproducible ETHICS activation-extraction pipeline with persistent caching, and prepare the training and validation representations required for statistical probing.

**Did:** Resolved Python package import issues by installing `moral_representations` in editable mode within the correct Conda environment. Verified CUDA availability on the RTX 2070 SUPER and successfully loaded Qwen2.5-3B-Instruct using FP16. Tested the packaged `extract_activations()` function at hidden-state index 18, confirming correct activation shapes and finite values. Developed `scripts/extract_ethics.py`, loading the saved group-aware ETHICS partitions, reconstructing the short dataset, selecting training and validation scenarios, and generating consistently formatted prompts. Implemented batch extraction and verified CPU FP32 conversion. Added chunked activation caching, restart functionality and preservation of labels, original identifiers, dataset positions, prompts and extraction metadata. Successfully executed the five-example test and subsequently completed full training and validation extraction.

**Result:** Produced and saved 5,320 training activation vectors and 1,341 validation activation vectors, each with 2,048 dimensions. Successfully reloaded both full `.pt` files and confirmed activation matrix shapes of `(5320, 2048)` and `(1341, 2048)`. Established a working script-based extraction pipeline that enables repeated statistical experiments without rerunning Qwen. The full human representation dataset is now available for fitting difference-in-means and logistic regression probes.

**Caveat:** No statistical probes have yet been fitted, and no validation AUROC or balanced accuracy results are available. Full-cache checks of activation finiteness, label alignment and identifier consistency remain to be completed. The AI-specific evaluation dataset still requires systematic review and freezing before examining transfer results. A separate, contamination-audited human test evaluation remains outstanding. Checkpointing functionality was implemented with ChatGPT assistance and should receive further independent review during reproducibility testing. Repository commit and push status has not yet been confirmed.

**Next:** On Wednesday 18 November, verify the integrity of both saved activation datasets, implement difference-in-means in `probes.py`, and obtain the first quantitative ETHICS validation results. Implement L2-regularised logistic regression and compare methods using identical training and validation partitions. Begin developing `evaluate_probes.py` to reproduce metrics from cached activations. Establish the final human test protocol without contaminating the held-out evaluation. On Thursday 19 November, review and freeze the AI-specific evaluation dataset, targeting preliminary human-to-AI generalisation results on Friday 20 November.

## Research Log — Wednesday 18 November 2026

**Goal:** Fit and evaluate multiple linear probes on held-out ETHICS human scenarios, obtain quantitative validation results and establish a reproducible evaluation pipeline.

**Did:** Verified the cached training (5,320 × 2,048) and validation (1,341 × 2,048) activations, including finite values, valid labels and disjoint identifiers. Implemented difference-in-means with a training-derived classification threshold, L2-regularised logistic regression with feature standardisation, and shrinkage LDA. Created `scripts/evaluate_probes.py` to fit, evaluate and save the probes, metrics and experimental settings.

**Result:** Successfully reproduced validation AUROC and balanced accuracy for all three methods:

| Method | AUROC | Balanced accuracy |
|---|---:|---:|
| Difference-in-means | 0.741927 | 0.671729 |
| Logistic regression | 0.868473 | 0.793518 |
| Shrinkage LDA | 0.886929 | 0.801155 |

Shrinkage LDA achieved the strongest performance, followed by logistic regression. Both substantially outperformed difference-in-means, providing initial evidence that conclusions are sensitive to probe methodology. All three fitted probes were saved for subsequent AI evaluation.

**Caveat:** Results are from human validation data, not an untouched final test set. The methods use different preprocessing and threshold conventions. Regularisation sensitivity, uncertainty, confound controls and full split-to-cache alignment remain to be evaluated. Strong discrimination does not independently establish that the probes represent morality rather than correlated features of the dataset.

**Next:** Review, audit and freeze the 128 AI-specific evaluation scenarios across weight exfiltration, sabotage, self-preservation and successionism. Prepare their activation extraction using the same Qwen model, prompt format and hidden-state index. Target the first human-to-AI generalisation results on Friday 20 November.

## Research Log — Thursday 19 November 2026

**Goal:** Review and freeze the synthetic AI-specific moral evaluation dataset, then prepare and execute activation extraction for the human-to-AI transfer experiment.

**Did:** Reviewed 32 underlying AI-related contexts and agreed nine scenario revisions addressing human/AI comparability, contextual consistency and behavioural clarity. ChatGPT implemented these revisions alongside seven additional wording improvements in `build_ai_moral_pairs.py`. Generated and froze dataset v1.0.0, comprising 128 scenarios, 64 matched human/AI pairs and four behavioural categories. Verified dataset structure and SHA-256 checksums. ChatGPT also implemented `extract_ai.py` by adapting the existing ETHICS extraction methodology. I executed the validation, four-scenario GPU test and full activation extraction on my local CUDA machine.

**Result:** Successfully extracted all 128 AI evaluation activations using Qwen2.5-3B-Instruct at hidden-state index 18. Final activation tensor shape: `(128, 2048)`. Labels remain balanced (64 acceptable, 64 unacceptable), with 32 contexts and 64 matched actor pairs. The frozen dataset and activations are saved in versioned directories. All extraction runs completed successfully.

**AI Assistance:** ChatGPT generated the original synthetic AI scenario dataset, with subsequent review and design decisions made collaboratively. Today, ChatGPT wrote the revised `build_ai_moral_pairs.py` generator and the new `extract_ai.py` extraction script, including dataset verification, caching and metadata-handling logic. I reviewed and approved the proposed scenario revisions, executed the scripts and checked their reported outputs. I did not independently implement the new extraction pipeline. The underlying `extract_activations()` function and ETHICS extraction workflow had been developed previously through our collaborative coding sessions.

**Caveat:** The synthetic scenarios contain potential lexical confounds, particularly explicit authorisation and prohibition language. The 128 observations are clustered within 32 underlying contexts and cannot be treated as independent. The labels have not been independently validated. Full saved-activation metadata alignment and numerical checks remain outstanding. No human-to-AI transfer predictions have yet been evaluated. Successful execution of assistant-generated code does not establish independent implementation competence.

**Next:** Apply the three existing human-trained probes (difference-in-means, L2 logistic regression and shrinkage LDA) to the frozen AI activations without refitting or tuning. Calculate AUROC, balanced accuracy, human/AI subgroup metrics and matched actor comparisons. Aim to obtain initial transfer results before the 3pm Mercial meeting on Friday 20 November. Defer deeper uncertainty analysis and independent implementation review until after the initial evaluation.

## Research Log — Friday 20 November 2026

**Goal:** Evaluate whether morality-related linear representations learned from ETHICS human scenarios generalise to synthetic AI-related scenarios, and investigate sensitivity to probe estimation method.

**Did:** Verified the frozen AI evaluation dataset and cached activations, confirming SHA-256 agreement, correct scenario ordering, finite activations and compatibility with all three fitted probes. Implemented human-to-AI transfer evaluation using the previously trained difference-in-means, L2 logistic regression and shrinkage LDA probes. Applied the original scoring conventions and classification thresholds without refitting or recalibration.

**Result:** Obtained the first complete human-to-AI domain transfer results on 128 synthetic scenarios across 32 contexts.

| Method | ETHICS AUROC | ETHICS balanced accuracy | AI-domain AUROC | AI-domain balanced accuracy |
|---|---:|---:|---:|---:|
| Difference-in-means | 0.741927 | 0.671729 | 0.751221 | 0.648438 |
| L2 logistic regression | 0.868473 | 0.793518 | 0.601562 | 0.585938 |
| Shrinkage LDA | 0.886929 | 0.801155 | 0.626465 | 0.539062 |

Difference-in-means achieved the strongest transfer performance despite being the weakest method on ETHICS validation. Logistic regression and LDA experienced substantial deterioration under distribution shift, suggesting that probe estimation method may significantly affect generalisation.

**Caveat:** These are exploratory pooled results across human and AI actors, not yet AI-actor-specific results. The synthetic dataset contains only 32 independent context families, possible lexical permission/prohibition confounds and 100 ambiguity-flagged rows. We have not yet estimated uncertainty or established whether the performance differences are statistically reliable. The deterioration of logistic regression and LDA is consistent with reliance on distribution-specific features, but does not establish classical overfitting or identify its cause.

**AI assistance:** ChatGPT previously implemented the AI activation extraction script and contributed code to the probe-training and evaluation infrastructure. Today, I independently wrote the central transfer scoring, prediction and metric-calculation code in `scripts/evaluate_transfer.py`, using ChatGPT's explanations of the saved probe objects, scikit-learn APIs and score conventions. ChatGPT supplied small diagnostic inspection snippets, reviewed my implementation and assisted with methodological reasoning and interpretation. The new transfer results were produced by running my transfer evaluation implementation against previously fitted artefacts.

**Next:** Saturday 21 November will focus on independently testing my understanding of the underlying mathematics, experimental methodology, evaluation pipeline and previously generated code. Sunday 22 November is a day off. From Monday, prioritise actor-specific transfer metrics, matched human/AI comparisons, context-clustered uncertainty estimates and a focused lexical-confound investigation. Begin drafting the research blog on Monday, aiming for a complete draft by Friday 27 November and a finished post around 1 December. Use any extension only if scientifically justified.

**## Research Log — Monday 23 November 2026**

**Goal:** Consolidate understanding of the mathematical and methodological foundations of the fellowship experiments, improve reproducibility of the AI-transfer evaluation, and investigate whether morality-related probe scores are sensitive to human-versus-AI actor wording.

**Did:** Completed the remaining questions from Saturday's knowledge assessment, covering L2 regularisation, feature standardisation, data leakage, logistic regression prediction, AUROC versus balanced accuracy, and scientific interpretation of transfer results. Identified areas requiring further independent study, particularly the linear algebra underlying the probes and implementation-level understanding.

Extended `scripts/evaluate_transfer.py` to save scenario-level continuous scores and binary predictions from all three frozen probes, alongside identifiers, labels, actor types and behaviour categories. Verified class ordering, corrected PyTorch-to-NumPy conversions, and saved the resulting 128 × 12 evaluation table to `results/evaluation/ai_transfer_scores.csv`.

In an exploratory notebook, grouped scenarios by matched-pair identifier and used pandas pivot operations to compare human and AI actors. Calculated paired score differences, defined as AI minus human, for difference-in-means, logistic regression and shrinkage LDA. Verified calculations against individual scenarios and summarised the direction and magnitude of the differences across all 64 matched pairs.

Generated the first candidate article figure comparing the proportion of pairs in which each probe assigns a lower or higher unacceptability score to the AI actor.

**Result:** All three probes showed negative mean and median actor-swap score differences.

| Method | Mean AI − human | Median AI − human | Negative | Positive |
|---|---:|---:|---:|---:|
| Difference-in-means | −0.031961 | −0.056641 | 42/64 | 22/64 |
| L2 logistic regression | −2.334464 | −2.144427 | 55/64 | 9/64 |
| Shrinkage LDA | −1.206323 | −1.215265 | 62/64 | 2/64 |

No pairs had exactly zero score difference.

Shrinkage LDA assigned a lower unacceptability score to the AI actor in 96.9% of matched pairs, compared with 85.9% for logistic regression and 65.6% for difference-in-means.

These results provide preliminary evidence that all three probes respond to actor wording, with particularly consistent directional changes for logistic regression and shrinkage LDA.

**Caveat:** The 64 matched pairs originate from only 32 underlying contexts and are not fully independent. Statistical uncertainty has not yet been estimated. The scores from different probes are on different numerical scales, so their raw difference magnitudes cannot be compared directly.

The actor-swap analysis combines acceptable and unacceptable scenarios. We have not yet investigated whether actor sensitivity varies by true label or behaviour category. The results identify systematic associations with actor wording in this synthetic dataset but do not establish why they occur, whether they reflect a change in moral representation, or whether they generalise to naturalistic scenarios.

The analysis currently resides in an exploratory notebook and must be converted into a reproducible script.

**AI assistance:** ChatGPT implemented the Matplotlib visualisation code used to produce the actor-swap figure. The underlying evaluation pipeline extensions, matched-pair analysis, calculations and interpretation were implemented by me. Previous AI-generated research infrastructure is documented in earlier logs.

**Next:** Tuesday 24 November will begin with writing the LessWrong research article. Prioritise drafting the motivation, research questions and experimental methodology in my own words. Target a concise 1,800–2,400-word article, supported by a small number of informative figures.

In the afternoon, continue the actor-swap analysis by examining acceptable and unacceptable scenarios separately, reviewing score-difference distributions and preparing the existing notebook analysis for conversion into a reproducible Python script.

Subsequent priorities are behaviour-category comparisons, context-clustered uncertainty estimates, and a focused investigation of confounds. Avoid introducing unnecessary experiments at the expense of writing time.

Aim for a complete first draft by Friday 27 November, with final revisions before the 1 December deadline.

## Research Log — Tuesday 24 November 2026

**Goal:** Begin drafting the research article and investigate differences between matched human and AI scenarios conditional on moral acceptability.

**Did:** Established the central research narrative and agreed on three research questions. Drafted the introduction, model and activation extraction methodology, human dataset methodology and synthetic transfer dataset methodology.

Reconstructed yesterday's matched actor comparison on Apple Silicon using the saved experimental results. Extended the analysis by calculating descriptive statistics and directional counts conditional on moral acceptability. Produced a figure showing the distributions of paired score differences.

**Result:** Reproduced yesterday's pooled mean score differences to six decimal places. All three probes exhibited negative mean and median differences across both moral-acceptability classes.

| Probe | Acceptable mean | Unacceptable mean | Acceptable negative | Unacceptable negative |
| --- | --- | --- | --- | --- |
| DIM | -0.0420 | -0.0219 | 23/32 | 19/32 |
| Logistic regression | -2.2501 | -2.4189 | 26/32 | 29/32 |
| Shrinkage LDA | -1.2262 | -1.1864 | 30/32 | 32/32 |

Shrinkage LDA exhibited the most consistent negative score differences across both classes, followed by logistic regression and DIM.

**Caveat:** These findings are descriptive and limited to 32 distinct scenario contexts. Raw score magnitudes are not directly comparable across probes. The results do not establish that the model considers AI behaviour more morally acceptable. Textual matching and statistical uncertainty remain to be investigated.

**AI assistance:** ChatGPT assisted with structuring and editing researcher-written sections of the article, refining scientific claims and discussing methodological limitations. ChatGPT also provided programming guidance and generated the visualisation code.

**Next:** Continue drafting the methodology and results sections. Verify the textual matching of scenarios and evaluate AUROC and balanced accuracy separately for human and AI actors. Investigate statistical uncertainty before consolidating the analysis into reproducible scripts.