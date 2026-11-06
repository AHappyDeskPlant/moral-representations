# Research Log — 6 November 2026

**Goal:** Construct an initial morality-related activation direction.

**Did:** Built 6 matched scenarios, extracted Qwen hidden-state activations (index 18), calculated difference-in-means and projected activations.

**Result:** Direction norm = 4.0574. All 3 acceptable scenarios scored above their matched unacceptable counterparts on the training data.

**Caveat:** Only 6 training examples. In-sample scores cannot establish generalisation; lexical and semantic confounds remain.

**Next:** Revisit linear algebra intuition, calculate a classification threshold and evaluate on new scenarios.
