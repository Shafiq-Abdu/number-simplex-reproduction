![alt text](image-21.png)


![alt text](image-22.png)

![alt text](image-23.png)
![alt text](image-24.png)

![alt text](image-25.png)

![alt text](image-26.png)

![alt text](image-27.png)

![alt text](image-28.png)

![alt text](image-29.png)

# LDA Sampling Geometry — Results and Conclusions

## Objective

The objective of this analysis was to investigate the stability of simplex-like numerical representations under different sampling procedures and determine whether similar geometry can emerge from number-independent neural activity.

## Experiments

Seven experimental conditions were considered across four subjects (YFM, YFS, YFT and YGE):

1. Original LDA centroid geometry.
2. Individual population response sampling.
3. Fixed-feature cluster bootstrap.
4. Grouped LDA reference geometry.
5. Full pipeline bootstrap.
6. Number-independent Poisson null model.
7. Full pipeline Poisson bootstrap.

A total of 8,247 valid geometric configurations were analyzed.

## Major findings

- All valid configurations exhibited an affine rank of eight.
- Mean transition angles remained close to 120° across experimental conditions.
- Individual response sampling produced considerably larger pairwise distances than centroid-based representations.
- Fixed-feature bootstrapping preserved much of the original centroid geometry.
- Full pipeline bootstrapping increased dimension-normalized pairwise distances by approximately 33–40%.
- Number-independent Poisson activity produced simplex-like geometry comparable to the real neural data.
- Real and Poisson bootstrap distributions showed substantial overlap across all geometric metrics.
- Approximately 41–48% of neurons were selected from the Poisson null datasets despite the absence of numerical tuning.

Although the original real configurations of YFM and YFT exhibited greater geometric regularity than their corresponding Poisson null configurations, this difference was not consistently maintained after full pipeline bootstrapping.

## Limitations

- The LDA representations were constructed using numerical labels, and the geometry was evaluated in the fitted feature space.
- Permutation testing did not account for the preceding hyperparameter optimization.
- The full pipeline experiments were limited to 20 attempted iterations per subject.
- YFM exhibited covariance estimation warnings due to limited class observations. One Poisson bootstrap iteration failed grouped cross-validation.
- The independent Poisson model does not preserve neural correlations, overdispersion or dependencies between presentations.
- Grouped cross-validation and trial-level permutations differ from the original LDA procedure.
- The empirical transition angle is calculated within each configuration rather than using a cross-split estimator.

## Conclusion

The results demonstrate that simplex-like geometry can emerge from number-independent neural activity when passed through the adaptive LDA pipeline. The persistence of high dimensionality, relatively uniform pairwise distances and transition angles near 120° is therefore insufficient to establish a genuine simplex-based numerical representation.

These findings do not rule out numerical representations in the recorded neural populations. Instead, they highlight the need for geometric measures that distinguish reproducible representational structure from sampling variability and effects introduced by the analysis procedure.


# LDA Sampling and Bootstrap Geometry Analysis

## 1. Objective

The objective of this analysis is to investigate whether the observed
simplex-like representation of numbers is stable under different
sampling procedures and whether similar geometry can arise from
neural activity without numerical information.

## 2. Dataset

We considered four subjects and numerical stimuli from 1 to 9.

| Subject | Presentations | Total neurons | Selected neurons | LDA features |
|---|---:|---:|---:|---:|
| YFM | 114 | 129 | 47 | 132 |
| YFS | 264 | 144 | 64 | 178 |
| YFT | 477 | 91 | 42 | 119 |
| YGE | 376 | 140 | 64 | 176 |
| Total | 1231 | 504 | 217 | 605 |

### Experimental parameters

- Time window: 50–950 ms after stimulus onset.
- Bin sizes: 60, 75, 90, 100, 150, 180, 225, 300, 450 and 900 ms.
- Shrinkage parameters: 0.2, 0.5 and 0.8.
- Permutations per neuron: 200.
- Neuron selection threshold: p ≤ 0.125.
- Maximum LDA components per neuron: 3.
- Population features standardized using Z-score normalization.

## 3. Geometric Measures

| Metric | Ideal regular simplex |
|---|---:|
| Affine rank | 8 |
| Effective rank | 8 |
| Participation ratio | 8 |
| Mean pairwise distance | Scale-dependent |
| Distance CV | 0 |
| Mean transition angle | 120° |

We additionally calculated the dimension-normalized pairwise distance
to account for changes in the number of LDA features.

```math
d_{\mathrm{normalized}}=\frac{\bar{d}}{\sqrt{D}}
```

## 4. Sampling Methods

### Method 1 — Individual Response Sampling

Instead of averaging all responses corresponding to a number,
we randomly selected one complete population response for each
number and calculated the geometry of the resulting nine points.

- 1,000 configurations per subject.
- LDA transformations and selected neurons remained fixed.

### Method 2 — Fixed-Feature Bootstrap

We resampled complete arithmetic trials with replacement and
recalculated the class centroids.

- 1,000 configurations per subject.
- Neuron selection, LDA transformations and standardization remained fixed.
- Samples with missing numerical classes were rejected.

### Method 3 — Full Pipeline Bootstrap

We resampled complete arithmetic trials and reconstructed the
entire LDA representation.

For every iteration:

1. Resample arithmetic trials.
2. Optimize bin size and shrinkage for each neuron.
3. Perform permutation testing.
4. Select neurons.
5. Extract LDA components.
6. Standardize population features.
7. Calculate class centroids and geometric measures.

Grouped cross-validation was used to prevent duplicate copies
of the same trial from appearing in both training and testing sets.

- 20 iterations per subject.
- Neuron selection and feature dimensionality varied across iterations.

## 5. Comparison of Sampling Methods

### Effective Rank

| Subject | Original centroid | Individual sampling | Fixed bootstrap | Full bootstrap |
|---|---:|---:|---:|---:|
| YFM | 6.8056 | 7.5983 | 6.7899 | 6.6216 |
| YFS | 7.7633 | 7.1691 | 7.6356 | 7.4505 |
| YFT | 7.7230 | 7.2196 | 7.6415 | 7.6286 |
| YGE | 7.8698 | 7.0037 | 7.7292 | 7.6481 |

### Mean Pairwise Distance

| Subject | Original centroid | Individual sampling | Fixed bootstrap | Full bootstrap |
|---|---:|---:|---:|---:|
| YFM | 7.5315 | 16.5233 | 8.8410 | 10.7090 |
| YFS | 5.3957 | 18.7612 | 6.3884 | 7.0088 |
| YFT | 3.1128 | 15.2429 | 3.7525 | 4.2500 |
| YGE | 4.3905 | 18.3746 | 5.2258 | 5.8416 |

The simplex-like geometry persists across all three sampling methods.
However, individual response sampling produces much larger pairwise
distances because it retains within-class variability.

Note that the full pipeline bootstrap uses grouped cross-validation,
whereas the first two methods use the original fitted LDA features.

![Effective rank](figures2/lda_sampling_effective_rank.png)

![Pairwise distance](figures2/lda_sampling_mean_pairwise_distance.png)

![Transition angle](figures2/lda_sampling_mean_transition_angle.png)

## 6. Poisson Null Model

We generated synthetic spike counts using the pooled temporal
firing profile of each neuron, without introducing any
number-dependent activity.

```math
X_{ijt}^{\mathrm{null}}\sim\operatorname{Poisson}(\hat{\lambda}_{jt})
```

The simulated data were passed through the same grouped LDA
optimization, neuron selection and geometry construction pipeline.

Two experiments were performed:

- Poisson null without bootstrapping.
- Poisson null with full pipeline bootstrapping.

Each experiment consisted of 20 attempted iterations per subject.

## 7. Real vs. Poisson Null Geometry

| Subject | Effective rank (Real / Null) | Distance CV (Real / Null) | Transition angle (Real / Null) |
|---|---:|---:|---:|
| YFM | 6.844 / 6.438 | 0.201 / 0.245 | 118.39 / 119.21 |
| YFS | 7.722 / 7.753 | 0.070 / 0.073 | 119.81 / 119.97 |
| YFT | 7.807 / 7.687 | 0.059 / 0.071 | 119.40 / 120.83 |
| YGE | 7.823 / 7.849 | 0.054 / 0.047 | 118.63 / 120.37 |

The Poisson null model produces simplex-like configurations even
though no numerical information was introduced.

![Real vs Poisson effective rank](figures2/lda_reference_vs_poisson_effective_rank.png)

![Real vs Poisson distance CV](figures2/lda_reference_vs_poisson_distance_cv.png)

![Real vs Poisson transition angle](figures2/lda_reference_vs_poisson_mean_transition_angle.png)

## 8. Real vs. Poisson Full Pipeline Bootstrap

Each entry represents the mean across successful iterations.

| Subject | Effective rank (Real / Null) | Normalized distance (Real / Null) | Distance CV (Real / Null) |
|---|---:|---:|---:|
| YFM | 6.622 / 6.502 | 0.874 / 0.874 | 0.225 / 0.237 |
| YFS | 7.451 / 7.678 | 0.547 / 0.534 | 0.123 / 0.086 |
| YFT | 7.629 / 7.640 | 0.404 / 0.410 | 0.088 / 0.086 |
| YGE | 7.648 / 7.774 | 0.450 / 0.460 | 0.092 / 0.067 |

The real and Poisson bootstrap distributions overlap across all
geometric measures. In YFS and YGE, the Poisson configurations
are more regular than the real configurations on average.

![Bootstrap effective rank](figures2/lda_bootstrap_real_vs_poisson_effective_rank.png)

![Bootstrap normalized distance](figures2/lda_bootstrap_real_vs_poisson_normalized_distance.png)

![Bootstrap distance CV](figures2/lda_bootstrap_real_vs_poisson_distance_cv.png)

![Bootstrap transition angle](figures2/lda_bootstrap_real_vs_poisson_mean_transition_angle.png)

## 9. Total Experiments

| Experiment | Valid configurations |
|---|---:|
| Original centroids | 4 |
| Individual response sampling | 4000 |
| Fixed-feature bootstrap | 4000 |
| Grouped reference | 4 |
| Full pipeline bootstrap | 80 |
| Poisson null | 80 |
| Poisson bootstrap | 79 |
| **Total** | **8247** |

One YFM Poisson bootstrap iteration failed because valid grouped
cross-validation could not be constructed.

## 10. Main Observations

- All 8,247 valid configurations have an affine rank of 8.
- Mean transition angles remain close to 120°.
- Sampling and bootstrapping increase apparent pairwise separation.
- Reconstructing the entire LDA pipeline does not eliminate
  simplex-like geometry.
- Number-independent Poisson activity produces geometry comparable
  to real neural activity.
- Approximately 41–48% of neurons are selected from the Poisson
  null datasets using the grouped LDA procedure.
- Similar observations were obtained in our Bayesian posterior
  geometry analysis.

## 11. Limitations

- LDA is supervised, and geometry is evaluated in the fitted feature space.
- Permutation testing does not account for hyperparameter optimization.
- Full pipeline experiments contain only 20 attempted iterations
  per subject.
- YFM has limited class observations and covariance estimation warnings.
- The Poisson null does not preserve neural correlations or overdispersion.
- Real bootstrap and Poisson bootstrap distributions represent
  different sources of variability.
- Transition angles are calculated within each configuration,
  rather than using a cross-split estimator.

## 12. Conclusion

Simplex-like geometry is observed across different sampling methods,
including simulations with no number-dependent neural activity.

Therefore, high dimensionality, approximately uniform pairwise
distances and transition angles close to 120° are not sufficient
to establish a genuine simplex representation of numbers.

This does not rule out numerical representations in the brain.
However, it suggests that sampling variability and the adaptive
LDA pipeline may contribute substantially to the observed geometry.

Further investigations using cross-validated distances,
representational similarity analysis and recovery experiments
are necessary to distinguish genuine representational structure
from noise.


![alt text](image-30.png)

![alt text](image-31.png)



![alt text](image-32.png)

![alt text](image-33.png)