# Number Simplex Project — Meeting Notes


## 1. Opening and initial questions

Before I go through what we have been working on, I have a few questions that would help me understand the original motivation for the paper and the current direction of the revision.

- What originally motivated you to use **LDA-based temporal components** rather than other approaches for numerical decoding and feature extraction?
- Out of all the reviewers' comments, **which concern do you think is the most critical** to address?
- Among the existing analyses, are there one or two that you believe provide the strongest evidence for a **simplex-like representation**?
- **Discussion topic:** Relational memory.

## 2. How we started — Reproducing the LDA results

We initially started by reproducing the original LDA results and trying to understand the existing analysis pipeline.

One of our first observations was that the single-neuron **decoding accuracy was quite low**, although it was slightly above chance. So we wanted to see whether this was a limitation of LDA or a limitation of the information available in the data.

We explored alternative classifiers, including **multiclass logistic regression, support vector machines (SVMs)** and other classification approaches. The decoding accuracies were generally quite similar.

While exploring these classifiers, we also started looking more closely at the mathematical theory behind LDA.

LDA is a **supervised method** that tries to maximize separation between classes relative to within-class variability. With nine number conditions, it can produce up to eight discriminant dimensions, depending on the available features.

Our concern was whether the supervised feature extraction might contribute to the apparent separation and dimensionality of the number representations. This does not mean LDA necessarily creates a simplex, but we wanted to understand how much the observed geometry depends on the method itself.

That was our main motivation for exploring an **alternative to LDA**.

## 3. Bayesian encoding and decoding

We then introduced a **Gamma–Poisson Bayesian model** as an alternative approach.

The model provides an encoding distribution for spike counts given the number, and we use Bayes' rule to decode the number from the observed activity.

We used fixed temporal bin sizes and a relatively simple setup, with prior parameters rather than a search over bin sizes and LDA shrinkage. In principle, the model can also be applied without a number-selectivity screening step.

The decoding accuracy was still relatively close to chance, broadly consistent with the other approaches we explored.

However, our main purpose here was not necessarily to improve decoding accuracy. It was to see whether we could estimate the neural representations and their geometry **without relying on LDA projections**.

The Bayesian model is still conditioned on number labels, so it is not an unsupervised method. Nevertheless, it provides a useful alternative estimation framework.

## 4. Additional geometric measurements

The original paper mainly uses transition angles and several decoding-based measurements to study the geometry.

We wanted to extend this by considering additional geometric properties:

- **Affine independence and affine dimensionality**
- **Effective dimensionality**
- **Simplex volume**
- **Transition angles**
- **Uncertainty and stability of the estimated geometry**, using LDA and Bayesian bootstrapping

The idea is to understand the actual geometric structure of the number representations, rather than relying on any single measurement.

We are also exploring additional functional tests beyond SSD and CCGP that might help distinguish a simplex-like code from other representations.

## 5. Recovery analysis — Our main observation so far

One of the most important parts of our recent work has been the **recovery analysis**.

We wanted to ask a simple question: if we already knew the true underlying geometry, would our analysis pipeline be able to recover it from noisy neural data?

Our approach was:

1. Define different ground-truth geometries or tuning models.
2. Generate synthetic spike-count data from these models, including Poisson noise.
3. Run the same analysis pipeline on the synthetic data.
4. Compare the recovered geometric measurements with those obtained from the real data.

We explored alternatives such as **constant-rate Poisson controls, linear and log-linear number lines, nonlinear curved manifolds, two-dimensional geometries and random high-dimensional representations**.

An important observation from our current LDA and Bayesian recovery analyses is that several geometric measurements overlap substantially across different simulated models and with the real data.

Even models with very different underlying geometries can produce similar estimated geometric properties.

This suggests that, at the current sample size and noise level, some of our geometric measurements may not be sufficiently sensitive to distinguish the underlying representations.

We are still investigating whether this is primarily due to **sampling noise, limited trial counts, feature extraction, weak numerical signals**, or a combination of these factors.

I would not interpret this as evidence that the simplex hypothesis is incorrect. Rather, it tells us where we need stronger measurements and better statistical controls.

## 6. Reviewing the evidence in the original paper

I went through the paper again, and I think it provides several complementary lines of evidence:

- **Geometric evidence:** transition-angle comparisons with noisy number-line and simplex references, and representational distance matrices (RDMs).
- **Dimensional evidence:** shattering dimensionality and low-dimensional PCA controls.
- **Computational evidence:** flexible numerical classification using ridge-regularized linear SVMs, CCGP, and arbitrary numerical reorderings.
- **Comparative evidence:** variance decomposition and comparisons against linear or logarithmic number-line models.

I particularly appreciate the **split-half residual resampling** used in the transition-angle analysis. It explicitly considers how trial noise affects the estimated geometry and provides a useful starting point for further analysis.

My overall view is that these analyses provide several complementary lines of evidence for a flexible, multidimensional representation.

However, we could further **strengthen the simplex interpretation** by identifying additional geometric, statistical and computational properties that distinguish it from other high-dimensional representations.

## 7. Addressing the reviewers' concerns

### A. Simplex versus other high-dimensional representations — Figure 2

After reading all three reviews, I think the most serious concerns are concentrated around **Figure 1 (temporal coding)** and **Figure 2 (representational geometry)**.

A common question across all three reviewers is whether the data support a specifically simplicial representation or a more general high-dimensional numerical code.

Instead of comparing only a number line and a simplex, we are developing a **systematic generative model comparison** involving other plausible geometries and tuning mechanisms.

Our recovery analyses are a step toward answering this question. We want to identify which geometric measurements can reliably distinguish the competing models, rather than just reproduce similar results across them.

We can also extend these comparisons to **Gaussian number tuning**, mixed-selectivity models and regular or irregular simplex references, with realistic firing rates, trial counts and noise levels.

### B. Artificial dimensionality and circularity — Figures 1 and 2

Reviewer 3 raised a concern about **artificial dimensionality and circularity** in the original analysis.

The main issues are the supervised nature of LDA, the selection of number-coding neurons at a relatively lenient threshold of **p ≤ 0.125**, and whether these choices could inflate the estimated dimensionality.

The reviewer also suggested using unsupervised PCA, approximately 500 random Poisson neurons, well-isolated single units, and separate stimulus and delay periods.

Our Bayesian analysis and Poisson simulations provide alternative ways to examine these concerns. A genuinely unsupervised PCA or raw-feature control would also be useful.

The idea is to determine whether the geometric properties remain robust when we change the feature extraction, neuron selection and estimation procedures.

### C. Hyperparameter selection and permutation testing — Figure 1

Another important concern is that the original LDA analysis selected the temporal bin size and shrinkage parameter using the real data, but these parameters were not reselected within every permutation.

This could lead to overly optimistic accuracy estimates or significance levels.

We can address this using two related but distinct procedures:

- **Nested cross-validation:** select the parameters within the inner training folds and evaluate accuracy on independent outer test folds.
- **Repeated parameter selection during permutation testing:** repeat the same optimization and fitting procedure for every shuffled dataset.

This ensures that the real and shuffled data are treated in the same way. We should also apply the same principle to any label-dependent neuron selection used in downstream tests.

## 8. Current work — Poisson GLM encoding

We are currently working on a more direct **Poisson GLM encoding approach**.

Instead of starting with a supervised projection, we model how the expected spike counts depend on numerical identity or magnitude.

We are considering different tuning functions, including constant-rate, log-linear, log-quadratic, Gaussian and categorical models.

The main advantages we hope to gain are:

- A more direct description of how numerical stimuli relate to neural responses.
- Comparison with biologically motivated numerical tuning models.
- Geometry estimated without LDA-based feature extraction.
- Synthetic data generation from fitted models for recovery analysis.
- Comparison of models using held-out predictive performance.

I think this approach could address several of the major reviewers' concerns at the same time, especially the alternative-model comparison and the possible influence of LDA on geometry.

We are still developing and evaluating the model. We aim to provide a summary within the next week or two, whether or not the results support the original hypothesis. Either outcome should help us understand the limitations of the current analyses and identify the best direction for the revision.

## 9. Closing questions and future work

### Scientific direction

- What property of the representation do we consider essential to call it **simplex-like**?
- Are there particular geometric or functional tests you think would add the most value to the existing evidence?
- Are there one or two analyses that you would like us to **prioritize next**?

### Current revision and data

- What analyses are you currently working on to address the reviewers' concerns?
- Could you update us on the **latest version of the revision**? Which concerns have already been addressed, and which ones do you consider resolved?
- What motivated the new spike-sorting procedure? Is the new spike-sorted dataset ready, and should we use it for our future analyses?
- Would it be possible to identify well-isolated single units and analyze the stimulus and delay periods separately?

### Next steps

- How can we divide the remaining analyses so that we do not duplicate each other's work?
- Which results would be most useful for the revised manuscript and the response to reviewers?
- Do we have an approximate **timeline for the revision and next submission**?

## 10. Closing statement

Our goal is to strengthen the existing work by providing additional statistical and computational evidence, understanding the influence of noise and estimation methods, and comparing the simplex hypothesis with other plausible numerical representations.

I think the original paper provides an interesting framework, and our additional analyses could help make the interpretation more rigorous and the revised manuscript stronger.

Ultimately, I would like us to agree on the most important analyses to complete next and how our work can contribute meaningfully to the revision.
