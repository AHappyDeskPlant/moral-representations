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