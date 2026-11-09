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