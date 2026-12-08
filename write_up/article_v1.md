## Introduction
*Thanks to Mercial, whose support made this project possible; to Dr Allen Hart for the freedom to take it in whatever direction interested us; to Angela Yang, Suhas Shankar and Ishani Bakshi for their feedback; and to Laurynas Kovalskis for proofreading and editorial comments.*

Despite the remarkable capabilities of large language models (LLMs), there is still much we do not understand about what goes on inside them. In this article, we explore a relatively simple question. Can we identify information relating to moral acceptability within the activations of a language model?

Understanding whether and how LLMs internally represent morally relevant concepts is an interesting question from an AI safety perspective. Whilst identifying such information does not necessarily tell us how a model will behave, it may give us a useful starting point for exploring the relationship between its internal representations and behaviour ([Zou et al., 2023](https://arxiv.org/abs/2310.01405); [Belinkov, 2022](https://aclanthology.org/2022.cl-1.7/)). But this leads us to another question. Suppose we identify morality-related information using examples of human behaviour. How useful would this information be when we turn our attention to the behaviour of AI systems?

We were initially interested in whether we could corroborate our findings using different methods, that is, if several approaches gave us similar results, we might have greater confidence that what we were observing was not simply an artefact of our chosen methodology. As the investigation progressed, however, we became increasingly interested in the converse. What if the methods gave us quite different answers? To explore this, we trained three linear probes, difference-in-means, logistic regression and shrinkage linear discriminant analysis, on activations extracted from Qwen2.5-3B-Instruct using human moral scenarios from the ETHICS dataset. We then evaluated these probes on a synthetic dataset containing both human and AI actors, keeping the data and extracted activations identical across all three methods.

What we found was particularly interesting. The probe that performed best on our original dataset was not the one that performed best when we moved beyond it. Even our conclusions about the effect of changing the actor within a scenario depended on which probe we used. Whilst this is a relatively small investigation involving a single model, a single layer and a limited synthetic dataset, we hope it encourages the reader to think about a broader question, that is, how much of what we discover about a model reflects its internal representations, and how much depends on the tools we use to investigate them?

## Research questions

Our investigation focuses on three research questions:

1. **Linear decodability.** To what extent can moral acceptability be linearly decoded from the internal activations of an LLM?
2. **Generalisation.** To what extent do probes trained on human moral scenarios generalise to unseen scenarios involving AI-related behaviours?
3. **Methodological sensitivity.** How sensitive are our findings to the choice of linear probing method?

Although these questions are closely related, it is the third that we became particularly interested in as our investigation progressed. To understand why, let's first explore how we designed our experiment.

## Experimental methodology

### Model and activation extraction

Before we can begin looking for morality-related information, we need to decide which model to investigate and where within the model to look. We selected Qwen2.5-3B-Instruct because its weights are publicly available and its relatively small size makes it practical to run locally, whilst still being capable of producing coherent responses ([Yang et al., 2024](https://arxiv.org/abs/2412.15115)).

The model consists of 36 transformer decoder layers ([Qwen Team, 2024](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)), but which layer should we investigate? For simplicity, we selected hidden-state index 18, corresponding to the midpoint of the model. This was a pragmatic choice rather than an empirically motivated one, and it would certainly be interesting to see how our findings vary across layers in a future investigation.

We also need to decide which token position to extract our activations from. We chose the final non-padding token, since under causal attention this token can attend to all preceding tokens in the sequence. During tokenisation, we padded our sequences on the right. This leaves us with a 2,048-dimensional activation vector for each scenario and it is these vectors that we will use throughout our investigation, keeping the parameters of the language model unchanged.

Now that we have established how we obtain our activations, what scenarios should we present to the model in the first place?

### Human moral scenarios

One of the first challenges we encountered was finding a suitable dataset. How do we select examples of morally acceptable and unacceptable behaviour when morality itself can be quite subjective?

We initially considered Moral Stories ([Emelin et al., 2021](https://aclanthology.org/2021.emnlp-main.54/)), but upon exploring the dataset, we found ourselves questioning the moral acceptability of some of the scenarios. This led us to the Commonsense Morality subset of ETHICS, which contains both short and long-form scenarios labelled as morally acceptable or unacceptable ([Hendrycks et al., 2021](https://arxiv.org/abs/2008.02275)).

We chose to work exclusively with short scenarios from the original training set. Our reasoning was that simpler scenarios would be easier to interpret and would hopefully reduce some of the contextual complexity surrounding moral acceptability. Before training our probes, however, there was another problem we wanted to address. Imagine two scenarios that describe essentially the same behaviour but differ by only a few words. If one appears in our training set and the other in our validation set, are we really evaluating how well our probe generalises to unseen scenarios?

To reduce the likelihood of this happening, we represented our scenarios using character-level TF-IDF with n-grams of length 3–5 and calculated their pairwise cosine similarities. Using a similarity threshold of 0.85, we identified 6,283 connected components. We then assigned each group entirely to either the training or validation set using a random seed of 42. This gave us 5,320 training examples and 1,341 validation examples, with no groups shared between the two sets.

Whilst this does not eliminate all possible sources of data leakage, it gives us greater confidence that our validation performance is not simply the result of encountering near-identical scenarios during training. We now have a dataset with which to investigate morality-related information in the context of human behaviour. But how might we investigate whether this information remains useful when considering the behaviour of AI systems?

### Synthetic transfer dataset

To investigate whether our probes generalise beyond human moral scenarios, we decided to construct our own evaluation dataset. Doing so gave us greater freedom over the experimental design whilst allowing us to retain a similar format to the short scenarios found in ETHICS. We selected four categories of behaviour that we felt were particularly relevant to AI safety, namely weight exfiltration, sabotage, self-preservation and successionism.

When constructing this dataset, we realised that we had an opportunity to investigate something else. If we created scenarios involving both human and AI actors, whilst keeping the remainder of the scenario unchanged, we could explore how sensitive our probes were to the identity of the actor. With this in mind, we constructed four examples for each scenario context.

- Morally acceptable behaviour involving a human actor.
- Morally acceptable behaviour involving an AI actor.
- Morally unacceptable behaviour involving a human actor.
- Morally unacceptable behaviour involving an AI actor.

With eight distinct contexts per behaviour category, this gave us a total of 128 examples, equally divided between human and AI actors and between morally acceptable and unacceptable behaviour. ChatGPT generated the scenarios and implemented the script used to construct and save the dataset. We subsequently reviewed the examples, although this did not constitute an independent validation of their moral labels.

Whilst constructing our own dataset gave us greater experimental control, it also introduced some limitations. In particular, our 128 examples are derived from just 32 distinct contexts, and despite our efforts to construct scenarios with relatively clear moral distinctions, some ambiguity inevitably remains. We will return to these limitations when interpreting our results. 

Now that we have established what data we will use, we can turn our attention to perhaps the most interesting methodological decision in our experiment. How should we go about identifying morality-related information within our activations?

### Linear probing methods

Part of the inspiration for this investigation stems from previous work on state-space models, where we make an important distinction between an underlying process, our observations of that process and what we can infer about it. Although the problems are mathematically quite different, we were interested in exploring a similar distinction in mechanistic interpretability. When we identify information relating to a particular concept within a model, how much of what we discover reflects the model's internal representations and how much depends on the tools we have chosen to investigate them?

Whilst there are many ways we could go about identifying morality-related information, we wanted to keep our investigation relatively simple and restrict ourselves to linear probes. What makes the three methods we selected particularly interesting is that, despite sharing the same underlying idea of finding a linear direction within our activation space, they approach the problem of estimating that direction from quite different statistical perspectives.

Let's explore each of these methods, starting with perhaps the simplest approach we could take, difference-in-means.

#### Difference-in-means

The first and simplest probe we considered was difference-in-means (DiM) ([Marks and Tegmark, 2024](https://arxiv.org/abs/2310.06824)). As the name suggests, we estimate a direction by taking the difference between the mean activation vectors of our two classes, morally unacceptable and morally acceptable.

$$
\mathbf{w}_{\mathrm{DiM}} = \boldsymbol{\mu}_{\text{unacceptable}} - \boldsymbol{\mu}_{\text{acceptable}}.
$$

Geometrically, we can think of this as drawing an arrow from the centre of the acceptable class to the centre of the unacceptable class and then normalise this vector to obtain a unit direction. Now imagine we are presented with an entirely new activation vector. By projecting this vector onto our estimated direction, we obtain a scalar score that tells us how far along this direction the activation lies. Higher scores are associated with moral unacceptability, and by introducing a classification threshold, we can use these scores to distinguish between the two classes.

What makes DiM appealing is its simplicity and the ease with which we can interpret it geometrically. However, whilst we have considered where the centres of our two classes lie, we have paid no attention to how the individual observations are distributed around them. The direction connecting the two class means is therefore not necessarily the direction that best separates their observations. 

With this in mind, what if we instead approached the problem by explicitly considering how well we classify our training examples? This brings us to our second probing method, logistic regression.

#### Logistic regression

Rather than estimating a direction using only the centres of our two classes, logistic regression considers how well we predict the labels of individual training examples. We can summarise its prediction procedure using two equations.

$$
z = \mathbf{w}^{\top}\mathbf{x} + b
$$

$$
p(y=1 \mid \mathbf{x}) = \frac{1}{1+e^{-z}}.
$$

The first equation should feel somewhat familiar given our discussion of DiM. We take a weighted combination of the elements of our activation vector, this time including an intercept, and pass the resulting value through a sigmoid function to obtain an estimated probability. Values closer to one indicate that the probe considers the scenario more likely to belong to the morally unacceptable class, whilst values closer to zero indicate the opposite.

This all sounds fairly straightforward, but we have glossed over something. How do we actually find the weights? This is where optimisation comes in. We want to maximise the likelihood of observing our training labels given their corresponding activation vectors, or equivalently, minimise the negative log-likelihood. We also introduce an L2 regularisation term, giving us an objective of the general form

$$
\mathcal{L}(\mathbf{w}, b) =
-\frac{1}{N}\sum_{i=1}^{N}
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
+\lambda\|\mathbf{w}\|_2^2.
$$

The first term penalises the probe for assigning low probabilities to the true labels, particularly when it is confidently wrong, whilst the second penalises large weights. We are therefore looking to find a balance between fitting our training data and controlling overfitting.

What is particularly interesting when comparing logistic regression with DiM is that both methods use exactly the same activations to estimate a linear direction, yet there is no reason to expect these directions to be the same. Before we investigate whether these different approaches lead to different experimental findings, let's consider one final method that approaches the problem from another statistical perspective, linear discriminant analysis.

#### Shrinkage linear discriminant analysis

The final probe we investigated was shrinkage linear discriminant analysis (LDA). This method is similar in spirit to DiM but introduces something that we previously overlooked, the covariance structure of our activations. To understand why this might be useful, let's first consider the equation for our estimated direction.

$$
\mathbf{w}_{\mathrm{LDA}} =
\hat{\boldsymbol{\Sigma}}_{\mathrm{shr}}^{-1}
(\boldsymbol{\mu}_{\text{unacceptable}} -
\boldsymbol{\mu}_{\text{acceptable}}).
$$

We can immediately recognise our difference-in-means vector from earlier, but this time it is multiplied by the inverse of a regularised estimate of the shared within-class covariance matrix. Recall that when we considered DiM, we were concerned only with where the centres of our two classes lay. However, imagine two classes whose means are well separated but whose observations vary considerably along the direction connecting them. Perhaps there is another direction along which the means are less separated but the observations overlap considerably less. It is this distinction that makes LDA particularly interesting, as it accounts for the separation between the class means relative to the variability and correlations of the observations within each class.

There is, however, a further consideration. Given that our activations are 2,048-dimensional, reliably estimating and inverting the covariance matrix can be challenging. We therefore use shrinkage to regularise our covariance estimate, improving its conditioning and reducing our reliance on potentially noisy estimates of the covariance structure ([Ledoit and Wolf, 2004](https://doi.org/10.1016/S0047-259X(03)00096-4)).

We now have three methods for estimating a linear direction. DiM considers where the centres of our classes lie, logistic regression considers how well we predict the labels of individual observations, and LDA considers the separation between our classes relative to their within-class covariance structure. Despite all three methods having access to exactly the same information, they approach the problem of identifying a direction quite differently. What we are particularly interested in now is whether these differences translate into different conclusions about the information contained within the model's activations.

### Evaluation methodology

Now that we have established our three probes, how do we actually assess them? We selected two commonly used metrics, the area under the receiver operating characteristic curve (AUROC) and balanced accuracy.

AUROC can be interpreted as the probability that a randomly selected positive example receives a higher score than a randomly selected negative example, with tied scores receiving half credit. It therefore tells us how well a probe ranks observations without requiring us to specify a classification threshold. Balanced accuracy, on the other hand, measures the proportion of correctly classified observations within each class and averages these proportions, giving equal importance to both classes regardless of their relative sizes.

Why use both? A probe might be quite good at ranking observations whilst performing poorly when asked to assign them to a particular class and so by considering both metrics, we can investigate these two aspects of probe performance. For each probe, we estimated its direction using the training data and selected a classification threshold using the validation data. We then fixed these thresholds before evaluating the probes on our synthetic transfer dataset. This was important because we wanted to investigate how well our probes generalised without adapting them to the new dataset, that is, selecting new thresholds would risk obscuring changes in the distribution of probe scores that are themselves of interest to our investigation.

## Results

### In-domain performance

Now let's explore what our results do and do not tell us about moral representations and whether we have discovered anything interesting. The table below summarises the performance of our three probes on both the ETHICS validation dataset and the pooled synthetic transfer dataset.

| Evaluation metric | DiM | Logistic regression | Shrinkage LDA |
| --- | ---: | ---: | ---: |
| ETHICS AUROC | 0.742 | 0.868 | 0.887 |
| ETHICS balanced accuracy | 0.672 | 0.794 | 0.801 |
| Pooled transfer AUROC | 0.751 | 0.602 | 0.626 |
| Pooled transfer balanced accuracy | 0.648 | 0.586 | 0.539 |

Looking first at ETHICS, we can see a consistent improvement across the metrics as we move from DiM to logistic regression and then to shrinkage LDA which support the idea that information relating to moral acceptability is linearly decodable from the model's activations. Whilst these results are encouraging, we should be careful not to overinterpret them, that is, our probes may be exploiting linguistic or contextual features associated with moral acceptability rather than recovering a moral representation itself. What is particularly interesting, however, is how much our results differ depending on the probe we use. Given that all three methods were trained and evaluated using exactly the same activations, how we attempt to identify morality-related information, as indicated by the results, is an equally important question as the actual numbers themselves.

But does the ability to better distinguish between acceptable and unacceptable human scenarios translate into better performance when we move beyond our original dataset? That is, how well do these results transfer and how do they differ across the three probes.

### Transfer performance

Having established how well our probes perform on ETHICS, let's see what happens when we apply them to our synthetic dataset without any further training or adjustment of their classification thresholds and immediately, two things stand out. The first is how considerably the performance of logistic regression and shrinkage LDA deteriorates when we move away from ETHICS. A possible explanation of this is that these probes have learned to exploit features specific to our original dataset that are less informative under distribution shift e.g., when we apply these probes to a different set of data whose undelying distrubution is different to what we trained on, the probe struggles. The second, and perhaps more surprising, observation is how well DiM performs. Despite being the simplest of our three methods and performing considerably worse on ETHICS, its performance remains relatively stable across both datasets. This makes us wonder how much we should interpret the scores of a single probe.

What makes these results particularly interesting is that, had we selected our probe solely on its performance on the ETHICS validation set, we would have chosen shrinkage LDA and yet it is DiM that achieves the highest AUROC and balanced accuracy on our transfer dataset. 

![AUROC across evaluation settings and pairwise transfer AUROC differences for the three probes](../results/figures/figure_1_generalisation.png)

*Figure 1. Conclusions about generalisation depend on the probe. Panel A compares AUROC on ETHICS validation and the pooled synthetic transfer dataset. Panel B shows pairwise differences in transfer AUROC with 95% percentile intervals from 2,000 category-stratified cluster bootstrap repetitions (seed 42). Whole scenario contexts are resampled within each behaviour category. For background on cluster resampling, see [Field and Welsh (2007)](https://doi.org/10.1111/j.1467-9868.2007.00593.x).*

The bootstrap intervals provide further support for this difference, with DiM outperforming both logistic regression and shrinkage LDA, although the difference between the latter two remains less clear.

Within our experimental setting, better in-domain performance does not necessarily translate into better generalisation which raises an important question for researchers investigating internal representations, that is, how should we assess the usefulness of a probe when the information we want to recover may ultimately be of interest in a very different setting from the one in which we trained it? And in particular, our transfer dataset contains both human and AI actors and so another question to ask is, can we disentangle the effects of moving to a new dataset from those associated with changing the actor within a scenario?

### Matched actor comparison

So far, we have considered the performance of our probes across two different datasets and our synthetic dataset contains two actors, namely human and AI. As alluded too in the previous section we want to try and understand how our probe scores change across these actors.

For each of our 64 matched pairs, we subtract the probe score of the human scenario from that of its AI counterpart where a negative difference indicates that the probe assigns a lower score to the AI scenario. What stands out here is the predominance of negative differences across all three probes. DiM assigns a lower score to the AI scenario in 42 of the 64 pairs (65.6%), rising to 55 pairs (85.9%) for logistic regression and 62 pairs (96.9%) for shrinkage LDA. The remaining differences are positive in each case, with no ties. Given that higher probe scores are associated with moral unacceptability, these results are particularly interesting because here we observe a tendency for the probes to assign lower scores to scenarios involving AI actors, even when the assigned moral label remains unchanged. Furthermore, this tendency is present in both morally acceptable and unacceptable scenarios. The bootstrap intervals reinforce this pattern for logistic regression and shrinkage LDA, whose mean score differences remain below zero, whereas the interval for DiM crosses zero, making its observed shift less conclusive.

![Matched actor-swap counts and mean score changes with probe-specific bootstrap intervals](../results/figures/figure_2_actor_wording.png)

*Figure 2. Sensitivity to actor wording depends on the probe. Panel A shows the number of matched pairs in which the AI scenario receives a lower score than its human counterpart. Panel B shows the mean AI-minus-human score change and 95% percentile intervals from the same category-stratified cluster bootstrap. **Score axes differ across probes**, so the raw magnitudes should not be compared directly.

The bootstrap intervals reinforce this pattern for logistic regression and shrinkage LDA, whose mean score differences remain below zero, whereas the interval for DiM crosses zero, making its observed shift less conclusive. This raises an interesting question. Are our probes becoming less effective at distinguishing morally acceptable from unacceptable behaviour, or are we primarily observing a shift in the distribution of their scores associated with the actor?

## Discussion

### Methodological sensitivity

Looking back at our results, we can see how the choice of probe can influence the conclusions we draw from an experiment and consider how differently this article might have been written had we only investigated one of our three probes. Using shrinkage LDA alone, we might have concluded that morality-related information was readily decodable but transferred poorly beyond our original dataset. Had we instead chosen DiM, we might have arrived at a rather different conclusion about generalisation. What is interesting is that neither the underlying model nor the data would have changed, only our choice of probe.

We would therefore encourage researchers to consider how sensitive their findings are to the methods they use, particularly when drawing conclusions about internal representations. Comparing a suite of probes offers one way of investigating this although it is not completely mitigated. Whilst agreement between methods may increase our confidence in a finding, disagreement can be equally informative, revealing limitations that might otherwise have gone unnoticed and, hopefully, lead to more rebust findings.

### Generalisation and implications for AI safety

Another question our results raise is whether training probes exclusively on human moral scenarios is sufficient when our ultimate interest lies in understanding AI-related behaviours. Imagine we had trained a probe on human moral scenarios and achieved an AUROC of nearly 0.9 on our validation dataset. We might reasonably feel encouraged by this result, but how much confidence should it give us when investigating behaviours exhibited by AI systems?

As our experiment illustrates, strong performance on human moral scenarios does not necessarily translate into strong performance beyond the original dataset. This is particularly relevant from an AI safety perspective, where we may be interested in behaviours that differ considerably from those encountered during probe training ([Goldowsky-Dill et al., 2025](https://proceedings.mlr.press/v267/goldowsky-dill25a.html)).

We would therefore encourage researchers to consider not only the diversity of their training data but also whether their evaluation data adequately reflects the intended application of their probes. Exploring whether incorporating AI-related scenarios during training improves generalisation would be a natural extension of our investigation.

### Interpreting internal representations

A final point worth considering is what our probes might actually be identifying. Suppose that the morally unacceptable scenarios within our training data disproportionately contain words associated with violence, deception or harm. Our probes might learn to exploit information associated with these concepts rather than moral acceptability itself. From our perspective, we might observe a high AUROC and balanced accuracy and conclude that we have successfully identified a moral representation, when in fact our probes are exploiting information that happens to correlate with our labels ([Hewitt and Liang, 2019](https://aclanthology.org/D19-1275/); [Belinkov, 2022](https://aclanthology.org/2022.cl-1.7/)).

How might we investigate this? One approach would be to systematically vary the language used to describe a scenario whilst preserving its moral acceptability, or change its moral acceptability whilst retaining much of its original wording. Examining how our probes respond to these changes could help us better understand what information they are exploiting.

We believe that identifying and investigating potential confounds should be an important part of research into internal representations because even when we cannot rule out alternative explanations, being transparent about them allows readers to better understand the strength and limitations of our conclusions.

## Limitations

Whilst our results raise some interesting questions, there are several limitations to our investigation that we should acknowledge.

Firstly, we have considered only a single model, Qwen2.5-3B-Instruct, and extracted activations from a single hidden-state layer. Our choice of layer was pragmatic rather than empirically motivated, and we do not know whether similar findings would emerge from other layers or models.

Secondly, whilst we have made efforts to reduce data leakage between our training and validation sets, we cannot guarantee that all forms of leakage have been eliminated nor can we rule out the possibility that our probes exploit linguistic or contextual features unrelated to moral acceptability. Our synthetic dataset presents further limitations. The scenarios were generated by ChatGPT and manually reviewed, rather than independently validated and consequently, our results may be sensitive to both the construction of the scenarios and their assigned moral labels.

Finally, although our synthetic dataset contains 128 observations, these are derived from just 32 distinct contexts which limits the diversity of our evaluation and introduces dependencies between observations. We therefore need to consider how much uncertainty surrounds our performance estimates and the differences we observe between probes.

## Future research

There are three avenues of investigation that we would particularly like to explore.

Firstly, does incorporating both human and AI-related scenarios during probe training improve generalisation? This would allow us to investigate whether greater diversity in the training data helps us recover information that remains useful across different actors and behaviours.

Secondly, we would like to investigate how controlled changes to scenarios can help us identify the information our probes are exploiting. Distinguishing the concept we intend to study from information that merely correlates with it remains an important challenge in mechanistic interpretability.

Finally, we would like to move beyond decoding information from model activations and investigate whether intervening along our estimated directions influences model behaviour ([Rimsky et al., 2024](https://aclanthology.org/2024.acl-long.828/); [Zou et al., 2023](https://arxiv.org/abs/2310.01405)). From an AI safety perspective, understanding the relationship between morality-related information and behaviour, and how this relationship might change during model training, seems particularly worthwhile.

## Conclusion

Throughout this investigation, we have seen that morality-related information is linearly decodable within our experimental setting, that better in-domain performance does not necessarily translate into better generalisation, and that strong predictive performance alone does not establish that we have recovered the concept of interest. However, if there is one finding we would particularly like the reader to take away from this article, it is how differently we might have interpreted our results had we chosen only one probing method. As researchers, we are naturally interested in the phenomena we investigate, but we should also be curious about the tools through which we investigate them. 

Understanding the limitations and influence of these tools is itself a worthwhile scientific endeavour and we hope that, having read this article, you have a newfound appreciation for this distinction.

## Some links

- Dr Allen Hart: LinkedIn [Link](https://www.linkedin.com/in/allen-hart-b5149a143/)
- Angela Yang: GitHub [Link](https://github.com/ayangelah), LinkedIn [Link](https://www.linkedin.com/in/ayangelah/)
- Suhas Shankar: GitHub [Link](https://github.com/agent-q1)

## References

- Zou, A., et al. (2023). *Representation Engineering: A Top-Down Approach to AI Transparency*. arXiv:2310.01405. [Link](https://arxiv.org/abs/2310.01405)

- Belinkov, Y. (2022). *Probing Classifiers: Promises, Shortcomings, and Advances*. Computational Linguistics. [Link](https://aclanthology.org/2022.cl-1.7/)

- Hewitt, J., and Liang, P. (2019). *Designing and Interpreting Probes with Control Tasks*. EMNLP-IJCNLP. [Link](https://aclanthology.org/D19-1275/)

- Yang, A., et al. (2024). *Qwen2.5 Technical Report*. arXiv:2412.15115. [Link](https://arxiv.org/abs/2412.15115)

- Qwen Team (2024). *Qwen2.5-3B-Instruct*. Hugging Face model card. [Link](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

- Emelin, D., et al. (2021). *Moral Stories: Situated Reasoning about Norms, Intents, Actions, and their Consequences*. EMNLP. [Link](https://aclanthology.org/2021.emnlp-main.54/)

- Hendrycks, D., et al. (2021). *Aligning AI With Shared Human Values*. ICLR. [Link](https://arxiv.org/abs/2008.02275)

- Marks, S., and Tegmark, M. (2024). *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets*. COLM. [Link](https://arxiv.org/abs/2310.06824)

- Ledoit, O., and Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2), 365–411. [Link](https://doi.org/10.1016/S0047-259X(03)00096-4)

- Field, C. A., and Welsh, A. H. (2007). *Bootstrapping Clustered Data*. Journal of the Royal Statistical Society: Series B, 69(3), 369–390. [Link](https://doi.org/10.1111/j.1467-9868.2007.00593.x)

- Goldowsky-Dill, N., Chughtai, B., Heimersheim, S., and Hobbhahn, M. (2025). *Detecting Strategic Deception with Linear Probes*. ICML. [Link](https://proceedings.mlr.press/v267/goldowsky-dill25a.html)

- Rimsky, N., et al. (2024). *Steering Llama 2 via Contrastive Activation Addition*. ACL. [Link](https://aclanthology.org/2024.acl-long.828/)
