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

### Human moral scenarios

We initially considered Moral Stories as our training dataset. However, upon inspection, we found that the moral acceptability of some scenarios was sufficiently subjective to raise concerns about its suitability for our experiment. We instead selected the Commonsense Morality subset of ETHICS, which contains short and long-form scenarios labelled as morally acceptable or unacceptable.

We restricted our experiment to short scenarios to reduce contextual complexity and make individual examples easier to interpret. A guiding concern throughout our dataset selection was that a probe might exploit features of the data unrelated to moral acceptability.

When constructing our training and validation sets, we sought to minimise leakage through lexically similar scenarios. We represented the scenarios using character-level TF-IDF and calculated their pairwise cosine similarities. Examples exceeding a similarity threshold of 0.85 were grouped into connected components, with each group assigned entirely to either the training or validation set.

| Dataset property | Value |
| --- | --- |
| Dataset | ETHICS Commonsense Morality |
| Selected subset | Short scenarios from the original training set |
| Total examples | 6,661 |
| Training examples | 5,320 |
| Validation examples | 1,341 |
| Acceptable examples | 3,872 |
| Unacceptable examples | 2,789 |
| TF-IDF character n-grams | 3–5 |
| Cosine similarity threshold | 0.85 |
| Connected groups | 6,283 |
| Groups shared across partitions | 0 |
| Random seed | 42 |

This procedure reduces the risk of evaluating probes on near-duplicates of their training examples. However, it does not eliminate all possible forms of data leakage, nor does it establish that the probes rely exclusively on information relating to moral acceptability.

### Synthetic transfer dataset

To investigate generalisation beyond human moral scenarios, we constructed a synthetic evaluation dataset. ChatGPT generated the scenarios and wrote the Python script used to construct and save the dataset. We subsequently reviewed the examples to assess their suitability for our experiment, although this did not constitute an independent or systematic validation of their moral labels.

Constructing a synthetic dataset allowed us to maintain a similar format to our training data whilst exercising greater control over the experimental design. We selected four categories of behaviour relevant to AI safety, namely weight exfiltration, sabotage, self-preservation and successionism.

For each scenario context, we constructed a morally acceptable and unacceptable version, with each version containing either a human or an AI actor. This design allows us to evaluate generalisation across different behaviours and investigate whether probe scores are sensitive to changes in the actor whilst keeping the remainder of the scenario constant.

| Dataset property | Value |
| --- | --- |
| Distinct scenario contexts | 32 |
| Behaviour categories | 4 |
| Contexts per category | 8 |
| Total examples | 128 |
| Morally acceptable examples | 64 |
| Morally unacceptable examples | 64 |
| Human actor examples | 64 |
| AI actor examples | 64 |
| Matched human and AI pairs | 64 |
| Examples per behaviour category | 32 |

There are several limitations to this dataset. Although it contains 128 examples, these are derived from only 32 distinct scenario contexts, limiting the diversity of our evaluation. Furthermore, we cannot rule out overlap with information encountered during the model's original training or the presence of linguistic confounds. Despite our efforts to construct scenarios with clear moral distinctions, some ambiguity remains in the assigned labels, which may affect our results.

### Linear probing methods

Coming from a statistical background, we were initially interested in whether our findings could be corroborated using different methods. If three different approaches to identifying morality-related information produced similar results, we would have greater confidence that our findings were not simply an artefact of our chosen method.

As the investigation progressed, however, we became increasingly interested in the converse. What if the methods gave us different answers? Understanding how our choice of probe influences what we conclude about a model's internal representations became a central focus of the investigation.

Part of the inspiration for this question stems from previous work on state-space models, where an important distinction is made between an underlying process, our observations of that process and what we can infer about it. Although the problems are mathematically different, we were interested in exploring a similar distinction in mechanistic interpretability. How much of what we discover about a model reflects its internal representations, and how much depends on the tools we use to investigate them?

With this in mind, we selected three linear probing methods, each of which approaches the problem of estimating a linear direction differently.

#### Difference-in-means

The first and simplest probe we considered was difference-in-means (DiM). As the name suggests, we estimate a direction by taking the difference between the mean activation vectors of our two classes, morally unacceptable and morally acceptable, formally as,

$$
\mathbf{w}_{\mathrm{DiM}} = \boldsymbol{\mu}_{\text{unacceptable}} - \boldsymbol{\mu}_{\text{acceptable}}.
$$

Geometrically, we can think of this as drawing an arrow from the centre of the acceptable class to the centre of the unacceptable class. We then normalise this vector to obtain a unit direction.

Now imagine we are given an entirely new, unseen activation vector. How can we use this direction to produce a score? We do this by projecting the activation vector onto our estimated direction, were we then obtain a scalar score indicating how far along this direction the activation lies, giving us a way to classify the unseen vector.

The appeal of DiM lies in its simplicity and geometric intuition. However, whilst it identifies the direction along which the class means differ most, it tells us nothing about the variability of the activations around those means. The direction connecting the two class means is therefore not necessarily the direction that best separates their observations.

It is this limitation that motivates our investigation of alternative linear probing methods.

#### Logistic regression

Now that we have seen how DiM works, let's explore logistic regression and how it differs. We can summarise its prediction procedure using two equations.

$$
z = \mathbf{w}^{\top}\mathbf{x} + b
$$

$$
p(y=1 \mid \mathbf{x}) = \frac{1}{1+e^{-z}}.
$$

The first equation tells us that we take a weighted combination of the elements of our activation vector, together with an intercept. We then pass this value through a sigmoid function to obtain a probability. Values closer to one indicate that the probe considers the scenario more likely to belong to the unacceptable class, whilst values closer to zero indicate the opposite.

This all sounds fairly straightforward, but we have glossed over something. How do we actually find the weights?

This is where optimisation comes in. We want to maximise the likelihood of observing our training labels given the corresponding activation vectors, or equivalently, minimise the negative log-likelihood. We also include an L2 regularisation term, giving us an objective of the general form

$$
\mathcal{L}(\mathbf{w}, b) =
-\frac{1}{N}\sum_{i=1}^{N}
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
+\lambda\|\mathbf{w}\|_2^2.
$$

The first term penalises the probe for assigning low probabilities to the true labels, particularly when it is confidently wrong. The second penalises large weights, encouraging us to find a balance between fitting the training data and controlling overfitting.

Unlike DiM, which estimates a direction using only the class means, logistic regression considers how well individual training observations are predicted. Despite using exactly the same activations, the two methods may therefore arrive at quite different directions.

#### Shrinkage linear discriminant analysis

The final probe we investigated was shrinkage linear discriminant analysis (LDA), which is similar in spirit to DiM but introduces an important additional ingredient, the covariance structure of the activations.

Let's first look at the equation for the estimated direction.

$$
\mathbf{w}_{\mathrm{LDA}} =
\hat{\boldsymbol{\Sigma}}_{\mathrm{shr}}^{-1}
(\boldsymbol{\mu}_{\text{unacceptable}} -
\boldsymbol{\mu}_{\text{acceptable}}).
$$

We can immediately recognise our difference-in-means vector from earlier, but this time it is multiplied by the inverse of a regularised estimate of the shared within-class covariance matrix. Why might this be useful?

When we considered DiM, we focused entirely on the centres of the two classes. However, this tells us relatively little about how the activations are distributed around those centres. Two classes may have well-separated means whilst still containing considerable overlap between their observations.

LDA accounts for this by considering the difference between the class means relative to the variability and correlations of the activations within the classes.

Given the high dimensionality of our activations, estimating the covariance matrix reliably presents a further challenge. We therefore use shrinkage to regularise this estimate and improve its numerical stability.

We now have three methods for estimating a linear direction, each approaching the same problem from a different statistical perspective. The interesting question is whether these differences in estimation translate into differences in what we discover about the model.

### Evaluation methodology

Now that we have established our three probes, how do we actually assess them? We selected two commonly used metrics, the area under the receiver operating characteristic curve (AUROC) and balanced accuracy.

AUROC can be interpreted as the probability that a randomly selected positive example receives a higher score than a randomly selected negative example, with tied scores receiving half credit. It therefore tells us how well a probe ranks observations without requiring us to specify a classification threshold. Balanced accuracy, on the other hand, measures the proportion of correctly classified observations within each class and averages these proportions, giving equal importance to both classes regardless of their relative sizes.

Why use both? A probe might be quite good at ranking observations whilst performing poorly when asked to assign them to a particular class. By considering both metrics, we can investigate these two aspects of probe performance.

For each probe, we estimated its direction using the training data and selected a classification threshold using the validation data. We then fixed these thresholds before evaluating the probes on our synthetic transfer dataset. This was important because we wanted to investigate how well our probes generalised without adapting them to the new dataset. Selecting new thresholds would risk obscuring changes in the distribution of probe scores that are themselves of interest to our investigation.

## Results

### In-domain performance

Now let's explore what our results do and do not tell us about moral representations. We begin by looking at the performance of our three probes on the ETHICS validation dataset.

| Probe | AUROC | Balanced accuracy |
| --- | --- | --- |
| DiM | 0.742 | 0.672 |
| Logistic regression | 0.868 | 0.794 |
| Shrinkage LDA | 0.887 | 0.807 |

We can see a consistent improvement across the metrics as we move from DiM to logistic regression and then to shrinkage LDA. These results provide evidence that information relating to moral acceptability is linearly decodable from the model's activations.

Whilst these results are encouraging, we should be careful not to overinterpret them. Our probes may be exploiting linguistic or contextual features associated with moral acceptability rather than recovering a moral representation itself.

What is particularly interesting, however, is how much our results differ depending on the probe we use. Given that all three methods were trained and evaluated using exactly the same activations, how we attempt to identify morality-related information seems to be an important question in its own right.

But does the ability to better distinguish between acceptable and unacceptable human scenarios translate into better performance when we move beyond our original dataset?

### Transfer performance

Having established how well our probes perform on ETHICS, let's see what happens when we apply them to our synthetic dataset without any further training or adjustment of their classification thresholds.

| Probe | ETHICS AUROC | Transfer AUROC | ETHICS BA | Transfer BA |
| --- | --- | --- | --- | --- |
| DiM | 0.742 | 0.751 | 0.672 | 0.648 |
| Logistic regression | 0.868 | 0.602 | 0.794 | 0.586 |
| Shrinkage LDA | 0.887 | 0.626 | 0.807 | 0.539 |

Two things stand out to us when looking at these results. The first is how considerably the performance of logistic regression and shrinkage LDA deteriorates when we move away from ETHICS. One possible explanation is that these probes have learned to exploit features specific to our original dataset that are less informative under distribution shift.

The second, and perhaps more surprising, observation is how well DiM performs. Despite being the simplest of our three methods and performing considerably worse on ETHICS, its performance remains relatively stable across both datasets.

What makes these results particularly interesting is that, had we selected our probe solely on its performance on the ETHICS validation set, we would have chosen shrinkage LDA. Yet it is DiM that achieves the highest AUROC and balanced accuracy on our transfer dataset.

Within our experimental setting, better in-domain performance does not necessarily translate into better generalisation. This raises an important question for researchers investigating internal representations. How should we assess the usefulness of a probe when the information we want to recover may ultimately be of interest in a very different setting from the one in which we trained it?

Our transfer dataset, however, contains both human and AI actors. Can we disentangle the effects of moving to a new dataset from those associated with changing the actor within a scenario?

### Matched actor comparison

So far, we have considered the performance of our probes across two different datasets. However, our synthetic dataset also allows us to investigate something more specific. How do our probe scores change when we compare scenarios involving human and AI actors?

For each of our 64 matched pairs, we subtract the probe score of the human scenario from that of its AI counterpart. A negative difference therefore indicates that the probe assigns a lower score to the AI scenario.

| Probe | Negative differences | Positive differences | Percentage negative |
| --- | --- | --- | --- |
| DiM | 42 | 22 | 65.6% |
| Logistic regression | 55 | 9 | 85.9% |
| Shrinkage LDA | 62 | 2 | 96.9% |

What stands out here is the predominance of negative differences across all three probes, with this pattern becoming increasingly pronounced as we move from DiM to logistic regression and then to shrinkage LDA.

Given that higher probe scores are associated with moral unacceptability, these results are particularly interesting. We observe a tendency for the probes to assign lower scores to scenarios involving AI actors, even when the assigned moral label remains unchanged. Furthermore, this tendency is present in both morally acceptable and unacceptable scenarios.

This raises an interesting question. Are our probes becoming less effective at distinguishing morally acceptable from unacceptable behaviour, or are we primarily observing a shift in the distribution of their scores associated with the actor?

[Insert matched actor comparison figure]

[Insert actor-specific AUROC, balanced accuracy and uncertainty estimates following further analysis.]