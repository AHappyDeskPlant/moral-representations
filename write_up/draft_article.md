## Introduction

Despite considerable advances in the capabilities of large language models (LLMs), much remains unknown about their internal workings. In this article, we investigate how information relating to moral acceptability is represented within the activations of an LLM and whether our understanding of this information depends on the tools we use to investigate it.

Understanding whether and how LLMs internally represent morally relevant concepts is of interest from an AI safety perspective. Whilst understanding these representations does not necessarily tell us how a model will behave, it may provide a useful starting point for investigating the relationship between internal representations and behaviour.

This raises two important questions. If we identify morality-related information using human moral scenarios, does this information remain useful when evaluating AI-related behaviours? Furthermore, to what extent does our answer depend on the method used to identify this information?

AI safety researchers, like all researchers, should care about whether their findings are robust or an artefact of their experimental methodology. Comparing different linear probing methods can help us assess the extent to which our findings depend on the tools we use, whilst providing future researchers with a better understanding of their limitations.

To investigate these questions, we trained three linear probes namely, difference-in-means, L2-regularised logistic regression and shrinkage linear discriminant analysis (LDA), on activations extracted from Qwen2.5-3B-Instruct using short scenarios from the Commonsense Morality subset of ETHICS.

We first evaluated the probes on held-out human moral scenarios before applying them, without further training, to a synthetic dataset covering several categories of AI-related behaviour. By keeping the training data, evaluation data and extracted activations identical across all three methods, we investigate the extent to which our results depend on the choice of linear probe.

Our investigation is deliberately limited in scope, examining a single model, a single hidden-state layer and a synthetic transfer dataset constructed from 32 distinct scenario contexts. Our aim is not to draw general conclusions about morality in LLMs, but to explore the methodological sensitivity and generalisability of linear probes within this experimental setting.

## Research questions

Our investigation focuses on three research questions:

1. **Linear decodability.** To what extent can moral acceptability be linearly decoded from the internal activations of an LLM?
2. **Generalisation.** To what extent do probes trained on human moral scenarios generalise to unseen scenarios involving AI-related behaviours?
3. **Methodological sensitivity.** How sensitive are our findings to the choice of linear probing method?

## Experimental methodology

### Model and activation extraction

We selected Qwen2.5-3B-Instruct for this experiment because its weights are publicly available and its relatively small size makes it practical to run locally, whilst remaining capable of producing coherent responses.

The model consists of 36 transformer decoder layers, from which we selected hidden-state index 18, corresponding to the midpoint of the model. This was a pragmatic choice rather than an empirically motivated one, and we did not investigate alternative layers.

During tokenisation, sequences were padded on the right and activations were extracted from the final non-padding token. This position was chosen because, under causal attention, the token can attend to all preceding tokens in the input sequence. This procedure produces a 2,048-dimensional activation vector for each scenario, which we subsequently use to train and evaluate our linear probes. The parameters of the language model remain unchanged throughout the experiment.