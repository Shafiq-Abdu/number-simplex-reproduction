# Number Simplex Project — LDA Sampling and Bootstrap Geometry

**Final experimental summary | December 6, 2026**

Notebook: `notebooks2/lda_sampling_geometry.ipynb`  
Subjects: YFM, YFS, YFT and YGE  
Status: Completed under the current exploratory simulation budget.

## 1. Why did we do this analysis?

Our main goal was to understand the internal representation of numbers, rather than to improve decoding accuracy. In the previous analysis, the nine numerical representations appeared to form a simplex-like geometry. However, we also observed similar geometry when analyzing simulated neural activity without numerical tuning using the Bayesian approach.

The question for this analysis was therefore:

**Does simplex-like geometry reflect a reproducible representation of numbers, or can it also arise from sampling variability and the LDA construction procedure?**

We started with the original LDA representation, studied three different sampling methods, and then repeated the complete adaptive LDA pipeline on number-independent Poisson data.

## 2. Dataset and preprocessing

We used all available medial temporal lobe neurons in the four selected subjects before neuron selection. Each retained operand presentation was labeled with a number from 1 to 9. We retained the arithmetic trial identity for every presentation so that we could resample complete trials rather than treat both operands as independent observations.

| Subject | Presentations | Original neurons | Unique arithmetic trials | 5 ms spike-count matrix |
|---|---:|---:|---:|---|
| YFM | 114 | 129 | 78 | 114 × 129 × 180 |
| YFS | 264 | 144 | 156 | 264 × 144 × 180 |
| YFT | 477 | 91 | 290 | 477 × 91 × 180 |
| YGE | 376 | 140 | 207 | 376 × 140 × 180 |
| **Total** | **1,231** | **504** | **731** | Separate subject matrices |

### Number of presentations per class

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YFM | 19 | 17 | 14 | 4 | 14 | 16 | 10 | 12 | 8 |
| YFS | 32 | 33 | 24 | 33 | 32 | 24 | 27 | 30 | 29 |
| YFT | 62 | 48 | 52 | 57 | 53 | 56 | 43 | 50 | 56 |
| YGE | 42 | 42 | 42 | 42 | 41 | 42 | 42 | 42 | 41 |

**Preprocessing settings:**

| Parameter | Value |
|---|---|
| Numerical classes | 1–9 |
| Analysis window | 50–950 ms after operand onset |
| Window duration | 900 ms |
| Candidate temporal bin sizes (ms) | 60, 75, 90, 100, 150, 180, 225, 300, 450, 900 |
| Candidate LDA shrinkages | 0.2, 0.5, 0.8 |
| Hyperparameter combinations per neuron | 30 |
| LDA class priors | Uniform, 1/9 |
| Permutations per neuron | 200 |
| Neuron-selection threshold | p ≤ 0.125 |
| Maximum LDA components per neuron | 3 |
| Sampling seed | 42; separate reproducible streams for different experiments |

For the server experiments, we exported the spike counts in 5 ms bins. Every candidate bin size was reconstructed by summing consecutive bins, and the results were verified to agree exactly with directly computed spike counts. The four compressed input files together occupied approximately 639 KB. No full continuous recording was needed on the server for these experiments.

## 3. Constructing the original LDA population space

For every neuron, we tested the 30 combinations of temporal bin size and shrinkage. We selected the combination giving the highest cross-validation decoding accuracy. The original procedure used stratified CV (up to 10 folds; YFM had 4 folds).

We then fixed these optimized parameters and shuffled the number labels 200 times to estimate a permutation p-value:

```math
p = \frac{1+\#\{a_{\mathrm{null}}\geq a_{\mathrm{observed}}\}}{201}.
```

Neurons with p ≤ 0.125 were selected for constructing the population representation. We extracted up to three informative LDA components per selected neuron; a single retained temporal feature was passed through directly. The multi-feature components were obtained using the generalized eigenvalue problem for between-class and regularized within-class covariance. This was our reconstruction of the LDA projection procedure, not a separately verified exact reproduction of the original MATLAB implementation.

We concatenated the components, removed constant features and standardized each feature across the presentations. This gave a matrix with one row per presentation and one column per retained LDA feature.

| Subject | Total neurons | Selected neurons | Contributing neurons | Population matrix |
|---|---:|---:|---:|---|
| YFM | 129 | 47 | 47 | 114 × 132 |
| YFS | 144 | 64 | 64 | 264 × 178 |
| YFT | 91 | 42 | 42 | 477 × 119 |
| YGE | 140 | 64 | 64 | 376 × 176 |
| **Total** | **504** | **217** | **217** | 605 features across four separate spaces |

The original YGE neuron selection was computed using 32 CPU workers on the university server. Its 28,000 permutations took about 60 seconds; 64 neurons met the selection threshold, and 33 had nominal p ≤ 0.05.

**Important:** The optimized parameters were not reoptimized on each shuffled dataset. Consequently, these p-values do not correct for the previous search over 30 parameter combinations. They are exploratory selection scores, not calibrated evidence of number-selective neurons.

### Original centroid representation

Let $Z\in\mathbb{R}^{M\times D}$ be the standardized LDA matrix. For each number $k$, we calculated the average population response over the presentations of that number:

```math
\mu_k=\frac{1}{n_k}\sum_{i:y_i=k}z_i.
```

The nine centroids form a configuration of nine points in a subject-specific feature space. LDA is supervised: both the projection and the centroid calculation use the numerical labels, so this geometry is evaluated in the fitted feature space, not an independent test set.

## 4. Geometric measures

We used the same six core geometric measures as in the Bayesian geometry analysis. In addition, we report the dimension-normalized distance because the number of LDA features changes when the full pipeline is refitted.

| Metric | What it measures | Ideal regular 8-simplex |
|---|---|---:|
| Affine rank | Number of independent directions spanned by the nine points | 8 |
| Effective rank | How evenly the geometric variance is distributed among the nonzero directions | 8 |
| Participation ratio | Another measure of how many directions contribute to the geometry | 8 |
| Mean pairwise distance | Average Euclidean separation across the 36 distinct pairs | Scale-dependent |
| Normalized distance | Mean pairwise distance divided by √D | Scale-dependent |
| Distance CV | Standard deviation of pairwise distances divided by their mean | 0 |
| Mean transition angle | Average angle between consecutive number-to-number displacement vectors | 120° |

For effective rank and participation ratio, we used the nonzero eigenvalues of the centered Gram matrix, normalized by their sum. With normalized eigenvalues $p_j$, the measures are:

```math
r_{\mathrm{eff}}=\exp\left(-\sum_jp_j\log p_j\right),\qquad r_{\mathrm{PR}}=\frac{1}{\sum_jp_j^2}.
```

The mean transition angle uses the seven angles between consecutive displacement vectors (1→2 and 2→3, and so on). This is not the original paper's cross-split transition-angle estimator.

Nine points can have an affine rank of at most eight. Therefore, obtaining rank eight in a large feature space is not by itself evidence of a regular simplex. Effective rank, participation ratio and distance CV provide additional information about regularity.

## 5. The three sampling methods

| Property | Method 1: individual sampling | Method 2: fixed-feature bootstrap | Method 3: full pipeline bootstrap |
|---|---|---|---|
| Sampling unit | Entire population response | Complete arithmetic trial | Complete arithmetic trial |
| One point per number | One observed response | Resampled class mean | Resampled class mean in refitted space |
| Reoptimize bin size/shrinkage | No | No | Yes |
| Recompute permutation p-values | No | No | Yes |
| Reselect neurons | No | No | Yes |
| Refit LDA and standardization | No | No | Yes |
| Feature dimension | Fixed | Fixed | Variable |
| Attempted configurations per subject | 1,000 | At least 1,000 | 20 |
| Main purpose | Test geometry without averaging | Test centroid variability | Test variability of the whole pipeline |

### Method 1 — Individual response sampling

Instead of averaging the responses for each number, we randomly selected one full population response from each of the nine classes. We repeated this 1,000 times per subject.

The individual LDA features were never sampled separately. Selecting the complete response vector preserves the observed relationships between features within that presentation. The classes were sampled independently; this method does not preserve dependencies between operands belonging to the same arithmetic trial.

**Result:** All configurations had affine rank eight, and average transition angles were close to 120°. However, individual responses were separated by much larger distances than the class centroids. This is expected when within-class response variability is retained rather than averaged away. The increased distances do not imply stronger number coding.

### Method 2 — Fixed-feature cluster bootstrap

For a subject with $T$ unique arithmetic trials, we sampled $T$ trials with replacement. Each selected trial contributed all its retained operand presentations. If a trial was sampled more than once, all its presentations were included the same number of times.

We then recalculated the nine class centroids in the existing standardized LDA space. Neuron selection, hyperparameters, fitted projections and standardization remained fixed. We generated 1,000 valid configurations per subject. Configurations missing any numerical class were rejected and counted.

| Subject | Accepted | Rejected | Rejection rate |
|---|---:|---:|---:|
| YFM | 1,000 | 21 | 2.06% |
| YFS | 1,000 | 0 | 0% |
| YFT | 1,000 | 0 | 0% |
| YGE | 1,000 | 0 | 0% |

**Result:** Centroid geometry was broadly similar to the original geometry. Mean pairwise distances increased by approximately 17–21%, reflecting the extra variability in the estimated means. This bootstrap describes uncertainty conditional on the existing fitted feature space; it does not measure uncertainty in LDA itself.

### Comparison of Methods 1 and 2

| Subject | Original centroid distance | Individual response distance | Fixed-feature bootstrap distance |
|---|---:|---:|---:|
| YFM | 7.5315 | 16.5233 | 8.8410 |
| YFS | 5.3957 | 18.7612 | 6.3884 |
| YFT | 3.1128 | 15.2429 | 3.7525 |
| YGE | 4.3905 | 18.3746 | 5.2258 |

![Comparison of original centroids, individual sampling and fixed-feature bootstrap](figures2/lda_summary_local_sampling.png)

*Figure 1. Original values and sampling means for six nonconstant metrics. Both sampling methods used 1,000 valid configurations per subject. Affine rank was always eight. This summary figure shows means only; full distributions are saved by the notebook.*

### Method 3 — Full pipeline cluster bootstrap

This time we did not keep the LDA feature space fixed. For every resampled dataset, we repeated the entire pipeline:

```mermaid
flowchart TD
    A[Original temporal spike counts] --> B[Resample complete arithmetic trials]
    B --> C[Construct grouped CV folds]
    C --> D[Optimize 30 LDA parameter combinations per neuron]
    D --> E[200 grouped label permutations at optimized parameters]
    E --> F[Select neurons with p at most 0.125]
    F --> G[Refit LDA components and standardize]
    G --> H[Calculate nine class centroids]
    H --> I[Compute geometry and save checkpoint]
```

#### Changes needed for bootstrapping

Resampling with replacement creates duplicate observations. If one copy of an original trial appears in the training set and another copy appears in the test set, this creates leakage. To avoid this, we used `StratifiedGroupKFold`, grouping all copies by their original arithmetic trial identity.

For permutations, we shuffled complete ordered label vectors among original trials containing the same number of retained presentations. The shuffling was done before bootstrap indexing so that duplicate copies inherited the same permuted labels. The permutation fold count was kept equal to the observed fold count within each dataset; invalid fold constructions were rejected. The same valid permutations were shared across neurons within an iteration.

We also calculated a **grouped reference** on the original, unresampled real data using this new procedure. This is the appropriate baseline for the grouped full-pipeline experiments. The earlier ungrouped original centroid is retained for the comparison with Methods 1 and 2.

We benchmarked one reference and one bootstrap per subject, then expanded the bootstrap to 20 attempts per subject (including the benchmark iteration). Each iteration started from all original neurons, not just the neurons selected in the original pipeline. The full pipeline used 32 CPU workers with numerical-library threads limited to one per process and saved checkpoints after each iteration. All 80 real bootstrap attempts succeeded. Their summed recorded runtime was approximately 75 minutes.

| Subject | Grouped reference selected neurons | Bootstrap selected neurons (mean ± SD) | Reference features | Bootstrap features (mean ± SD) |
|---|---:|---:|---:|---:|
| YFM | 53 | 53.35 ± 6.13 | 147 | 150.65 ± 16.50 |
| YFS | 60 | 59.80 ± 5.00 | 161 | 164.50 ± 13.72 |
| YFT | 43 | 41.45 ± 4.01 | 125 | 111.10 ± 10.70 |
| YGE | 64 | 61.60 ± 6.74 | 179 | 169.20 ± 17.81 |

| Subject | Reference normalized distance | Bootstrap normalized distance | Increase |
|---|---:|---:|---:|
| YFM | 0.6549 | 0.8740 | 33.5% |
| YFS | 0.3969 | 0.5473 | 37.9% |
| YFT | 0.2884 | 0.4037 | 40.0% |
| YGE | 0.3294 | 0.4496 | 36.5% |

**Result:** The affine rank remained eight in all 80 configurations. Mean effective rank and participation ratio decreased, distance CV increased, and transition angles remained near 120°. Even after dividing by √D, the distances increased by roughly 33–40%. The geometry is broadly simplex-like after refitting, but the apparent separation is affected by resampling and reconstruction.

## 6. Number-independent Poisson control

The three sampling experiments tell us how the observed geometry varies, but they do not tell us whether that geometry is specific to real numerical representations. We therefore generated datasets with no number-dependent expected spike counts and applied the same grouped adaptive LDA pipeline to them.

For every neuron $j$ and 5 ms bin $t$, we estimated the pooled expected count across all original presentations:

```math
\widehat\lambda_{jt}=\frac{1}{M}\sum_{i=1}^M X_{ijt}.
```

We then independently generated a new count for each presentation, neuron and time bin:

```math
X^{\mathrm{null}}_{ijt}\sim\operatorname{Poisson}(\widehat\lambda_{jt}).
```

Here $\widehat\lambda_{jt}$ is an expected count per 5 ms bin, not a firing rate in Hz. We aggregated these same simulated fine bins to obtain all ten candidate bin sizes. The expected temporal firing profile is independent of the number labels.

| Preserved | Not preserved |
|---|---|
| Number of original presentations and neurons | Number-dependent expected firing rates |
| Original number labels and class counts before resampling | Empirical neural correlations |
| Trial identities and retained presentation structure | Overdispersion and dependencies across presentations |
| Pooled temporal firing profiles in expectation | Spike continuity across overlapping presentation windows |
| Adaptive LDA optimization and selection | Other unmodeled biological structure |

Two controls were performed:

- **Poisson null:** Generate a new independent simulated dataset and fit the grouped LDA pipeline without bootstrapping, 20 times per subject.
- **Poisson bootstrap:** Generate a new simulated dataset, resample its trials with replacement, then reconstruct the grouped LDA pipeline, 20 attempts per subject. This combines simulation variability and bootstrap variability. It is not a conditional bootstrap of a single fixed simulated dataset.

The simulations and real bootstraps use separate reproducible random streams; iterations are not paired observations.

### 6.1 Real grouped reference versus Poisson null

All 80 unbootstrapped Poisson simulations succeeded.

| Subject | Effective rank (real / null mean) | Participation ratio (real / null mean) | Distance CV (real / null mean) | Angle (real / null mean) |
|---|---|---|---|---|
| YFM | 6.8440 / 6.4381 | 5.8617 / 5.2093 | 0.2015 / 0.2446 | 118.3863° / 119.2072° |
| YFS | 7.7222 / 7.7528 | 7.4874 / 7.5248 | 0.0701 / 0.0725 | 119.8145° / 119.9697° |
| YFT | 7.8074 / 7.6866 | 7.6369 / 7.4114 | 0.0585 / 0.0710 | 119.4038° / 120.8347° |
| YGE | 7.8227 / 7.8490 | 7.6599 / 7.7088 | 0.0537 / 0.0469 | 118.6320° / 120.3731° |

![Real grouped reference versus Poisson null](figures2/lda_summary_reference_vs_poisson.png)

*Figure 2. Real grouped reference and Poisson means with central 95% empirical null ranges (2.5th–97.5th percentiles). Each null range is based on only 20 simulations. All configurations had affine rank eight.*

YFS and YGE real metrics fall within the corresponding empirical null ranges. YFM and YFT exhibit greater regularity than the null simulations in effective rank, participation ratio and distance CV; these three metrics are related. Their real values are even outside the simulated minimum–maximum ranges in the direction of greater regularity. This is worth further investigation, but the small null budget and multiple comparisons prevent a strong inferential conclusion. Real raw and normalized pairwise distances lie within the corresponding estimated null ranges for all subjects.

### 6.2 Neuron selection on number-independent data

| Subject | Total neurons | Real selected | Null selected (mean ± SD) | Null selected proportion |
|---|---:|---:|---:|---:|
| YFM | 129 | 53 | 55.90 ± 5.48 | 43.33% |
| YFS | 144 | 60 | 61.40 ± 4.91 | 42.64% |
| YFT | 91 | 43 | 36.90 ± 3.74 | 40.55% |
| YGE | 140 | 64 | 66.75 ± 6.50 | 47.68% |

Despite having no number-dependent expected activity, approximately 41–48% of the simulated neurons were selected with the p ≤ 0.125 threshold. This demonstrates that the selection procedure itself can identify many apparent number-decoding neurons on number-independent data. The prior parameter search is not corrected for by the fixed-parameter permutation procedure, and trial exchangeability and CV constraints may also affect calibration.

### 6.3 Real full pipeline bootstrap versus Poisson bootstrap

The real and Poisson bootstrap experiments both repeat optimization, selection, LDA fitting and standardization after trial resampling.

| Subject | Real selected neurons (mean) | Poisson selected neurons (mean) | Real features (mean) | Poisson features (mean) |
|---|---:|---:|---:|---:|
| YFM | 53.35 | 55.11 | 150.65 | 155.00 |
| YFS | 59.80 | 59.90 | 164.50 | 163.30 |
| YFT | 41.45 | 39.00 | 111.10 | 106.40 |
| YGE | 61.60 | 65.60 | 169.20 | 178.95 |

| Subject | Real normalized distance (mean ± SD) | Poisson normalized distance (mean ± SD) | Real distance CV (mean ± SD) | Poisson distance CV (mean ± SD) |
|---|---|---|---|---|
| YFM | 0.8740 ± 0.0521 | 0.8739 ± 0.0516 | 0.2247 ± 0.0409 | 0.2369 ± 0.0478 |
| YFS | 0.5473 ± 0.0190 | 0.5341 ± 0.0179 | 0.1230 ± 0.0377 | 0.0859 ± 0.0220 |
| YFT | 0.4037 ± 0.0108 | 0.4102 ± 0.0109 | 0.0879 ± 0.0198 | 0.0861 ± 0.0170 |
| YGE | 0.4496 ± 0.0167 | 0.4598 ± 0.0151 | 0.0917 ± 0.0202 | 0.0671 ± 0.0142 |

![Real and Poisson full pipeline bootstrap comparison](figures2/lda_summary_bootstrap_vs_poisson.png)

*Figure 3. Means and central 95% empirical ranges of the real and Poisson bootstrap metrics. Each real distribution contains 20 configurations. Each Poisson distribution contains 20, except YFM which contains 19 valid configurations. These ranges describe configuration variability, not confidence intervals for the real–null difference.*

All corresponding real and Poisson empirical 95% ranges overlap. The mean normalized distances differ by less than 2.5% relative to the null means. YFS and YGE actually show more regular mean geometry under the Poisson bootstrap than under the real bootstrap, based on effective rank, participation ratio and distance CV. YFT has nearly identical mean regularity metrics in both conditions; YFM is slightly more regular on real data.

Overlap of these ranges is not a test of statistical equivalence. However, the results demonstrate that a number-independent model is sufficient to produce much of the observed simplex-like structure and the increase in distance after resampling and refitting.

## 7. Consolidated results — all seven conditions

All values are means across the indicated valid configurations, except the two single-reference conditions, which report their individual value. Distances are in standardized LDA feature units; the normalized distance is calculated for each configuration before averaging. ER = effective rank, PR = participation ratio, CV = coefficient of variation of pairwise distances.

| Subject | Condition | n | Rank | ER | PR | Mean distance | Normalized distance | Distance CV | Angle (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YFM | Original centroid | 1 | 8 | 6.8056 | 5.8001 | 7.5315 | 0.6555 | 0.2089 | 119.7177 |
| YFM | Individual sampling | 1,000 | 8 | 7.5983 | 7.2521 | 16.5233 | 1.4382 | 0.0916 | 119.9753 |
| YFM | Fixed-feature bootstrap | 1,000 | 8 | 6.7899 | 5.8431 | 8.8410 | 0.7695 | 0.2047 | 119.6518 |
| YFM | Grouped reference | 1 | 8 | 6.8440 | 5.8617 | 7.9402 | 0.6549 | 0.2015 | 118.3863 |
| YFM | Full pipeline bootstrap | 20 | 8 | 6.6216 | 5.6089 | 10.7090 | 0.8740 | 0.2247 | 118.8311 |
| YFM | Poisson null | 20 | 8 | 6.4381 | 5.2093 | 8.3581 | 0.6696 | 0.2446 | 119.2072 |
| YFM | Poisson bootstrap | 19 | 8 | 6.5022 | 5.4119 | 10.8742 | 0.8739 | 0.2369 | 119.6913 |
| YFS | Original centroid | 1 | 8 | 7.7633 | 7.5511 | 5.3957 | 0.4044 | 0.0721 | 120.3853 |
| YFS | Individual sampling | 1,000 | 8 | 7.1691 | 6.5290 | 18.7612 | 1.4062 | 0.1565 | 119.8975 |
| YFS | Fixed-feature bootstrap | 1,000 | 8 | 7.6356 | 7.3089 | 6.3884 | 0.4788 | 0.0925 | 120.2612 |
| YFS | Grouped reference | 1 | 8 | 7.7222 | 7.4874 | 5.0358 | 0.3969 | 0.0701 | 119.8145 |
| YFS | Full pipeline bootstrap | 20 | 8 | 7.4505 | 6.9762 | 7.0088 | 0.5473 | 0.1230 | 120.1271 |
| YFS | Poisson null | 20 | 8 | 7.7528 | 7.5248 | 5.0560 | 0.3906 | 0.0725 | 119.9697 |
| YFS | Poisson bootstrap | 20 | 8 | 7.6784 | 7.3906 | 6.8108 | 0.5341 | 0.0859 | 120.1017 |
| YFT | Original centroid | 1 | 8 | 7.7230 | 7.4707 | 3.1128 | 0.2853 | 0.0733 | 120.6234 |
| YFT | Individual sampling | 1,000 | 8 | 7.2196 | 6.5898 | 15.2429 | 1.3973 | 0.1419 | 120.0139 |
| YFT | Fixed-feature bootstrap | 1,000 | 8 | 7.6415 | 7.3204 | 3.7525 | 0.3440 | 0.0838 | 120.5630 |
| YFT | Grouped reference | 1 | 8 | 7.8074 | 7.6369 | 3.2248 | 0.2884 | 0.0585 | 119.4038 |
| YFT | Full pipeline bootstrap | 20 | 8 | 7.6286 | 7.3005 | 4.2500 | 0.4037 | 0.0879 | 120.2636 |
| YFT | Poisson null | 20 | 8 | 7.6866 | 7.4114 | 2.9454 | 0.2935 | 0.0710 | 120.8347 |
| YFT | Poisson bootstrap | 20 | 8 | 7.6398 | 7.3211 | 4.2213 | 0.4102 | 0.0861 | 120.8717 |
| YGE | Original centroid | 1 | 8 | 7.8698 | 7.7452 | 4.3905 | 0.3309 | 0.0413 | 120.1837 |
| YGE | Individual sampling | 1,000 | 8 | 7.0037 | 6.2544 | 18.3746 | 1.3850 | 0.1748 | 119.9971 |
| YGE | Fixed-feature bootstrap | 1,000 | 8 | 7.7292 | 7.4770 | 5.2258 | 0.3939 | 0.0716 | 120.0568 |
| YGE | Grouped reference | 1 | 8 | 7.8227 | 7.6599 | 4.4074 | 0.3294 | 0.0537 | 118.6320 |
| YGE | Full pipeline bootstrap | 20 | 8 | 7.6481 | 7.3254 | 5.8416 | 0.4496 | 0.0917 | 120.2840 |
| YGE | Poisson null | 20 | 8 | 7.8490 | 7.7088 | 4.5387 | 0.3350 | 0.0469 | 120.3731 |
| YGE | Poisson bootstrap | 20 | 8 | 7.7743 | 7.5677 | 6.1453 | 0.4598 | 0.0671 | 119.9651 |

### Number of completed configurations

| Experiment | YFM | YFS | YFT | YGE | Total valid |
|---|---:|---:|---:|---:|---:|
| Original centroid | 1 | 1 | 1 | 1 | 4 |
| Individual sampling | 1,000 | 1,000 | 1,000 | 1,000 | 4,000 |
| Fixed-feature bootstrap | 1,000 | 1,000 | 1,000 | 1,000 | 4,000 |
| Grouped reference | 1 | 1 | 1 | 1 | 4 |
| Full pipeline bootstrap | 20 | 20 | 20 | 20 | 80 |
| Poisson null | 20 | 20 | 20 | 20 | 80 |
| Poisson bootstrap | 19 | 20 | 20 | 20 | 79 |
| **Total** | **2,061** | **2,062** | **2,062** | **2,062** | **8,247** |

Of the 244 server configurations attempted, 243 succeeded. The 8,247 valid configurations are repeated analyses of four subjects, not 8,247 independent biological observations.

## 8. What problems did we encounter?

### Limited observations in YFM

YFM had only four original presentations of number 4. Its real full-pipeline bootstrap used two folds in 8 iterations, three folds in 10 iterations, and four folds in 2 iterations. YFS used nine folds in 3 iterations and ten folds in 17; YFT and YGE used ten folds in all 20 iterations.

The real-bootstrap pilot log reported singleton covariance warnings for YFM iterations 1–19 (iteration 0 was run in the earlier benchmark); no such warnings were reported for the other three subjects in that pilot log. The implementation checks that every training fold contains each class but permits a class containing only one observation. That class cannot provide independent covariance information; regularization and the pooled covariance can still permit fitting. Duplicate copies are also not independent observations. We retained these exploratory results but YFM must be interpreted cautiously.

One Poisson bootstrap iteration (YFM, iteration 8) failed with `invalid_grouped_cv`. Number 4 occurred five times, all from the same source trial. It could not be separated across grouped folds without losing that class from a training set. We recorded the failed iteration instead of replacing it with another successful result.

### Other important limitations

- **Supervised, in-sample geometry:** The same number labels were used to optimize and fit the LDA projections and to calculate the centroids. Grouped CV reduces duplicate leakage during decoding but does not turn this centroid geometry into held-out geometry.
- **Adaptive selection:** The 200 permutation evaluations hold the optimized bin size and shrinkage fixed. Selection-aware tests would need to repeat the parameter search within the null procedure to address that source of selection bias.
- **Grouped procedure:** Trial-level permutations assume exchangeability among trials of the same retained size and condition on valid fold construction. Bootstrap class frequencies and CV fold counts can vary. The grouped analysis is deliberately different from the original ungrouped procedure.
- **Limited Monte Carlo budget:** The 19–20 full-pipeline configurations per distribution provide useful descriptive results but imprecise tail quantiles. We did not conduct a formal real-versus-null significance or equivalence test.
- **Null model limitations:** Independent Poisson counts cannot represent all real neural noise processes. They do not preserve neural correlations, overdispersion or all timing dependencies.
- **Feature normalization:** Dividing distances by √D makes the scale more comparable when feature counts change, but does not make different learned feature spaces biologically identical.
- **Geometry metrics:** Affine rank eight is generic for nine points in a sufficiently large space. The within-configuration transition angles also differ from the cross-split angle estimator used in the original paper.

## 9. Final conclusion

The original LDA centroids showed simplex-like geometry for the four subjects. That geometry persisted when we sampled individual responses, bootstrapped the class means in the fixed feature space, and reconstructed the entire LDA pipeline after resampling arithmetic trials.

However, similar geometry also appeared when we used number-independent Poisson spike counts and repeated the same adaptive analysis. All simulated configurations had affine rank eight, high effective rank and participation ratio, and mean transition angles close to 120°. In particular, real and Poisson full-pipeline bootstraps showed comparable apparent separation after normalization by feature dimension. The null pipeline also selected many apparent number-decoding neurons.

This agrees qualitatively with the earlier Gamma–Poisson Bayesian geometry analysis, where number-independent simulated data also generated simplex-like geometry. Bayesian posterior sampling is a different type of uncertainty analysis, not a trial bootstrap; it is documented separately in `notebooks2/bayesian_posterior_geometry.ipynb`.

**Our main finding is that simplex-like geometry alone is not sufficient evidence that the brain represents numbers as a simplex.** Sampling variability, high dimensionality and the adaptive analysis procedure can generate similar configurations without numerical tuning.

This does not establish that the real data contain no numerical information or that all observed structure is noise. Instead, the analysis shows that the current geometric metrics are not uniquely diagnostic of a biological simplex representation. A natural next step is to use independent-trial estimates of representational separation, such as crossnobis distances, and compare reproducible geometries with explicit representational models.

## 10. Saved outputs and reproducibility

Place this Markdown file in `notebooks2/` and merge the accompanying `figures2/` folder with the existing `notebooks2/figures2/` directory. The three embedded summary figures in this report are newly generated from the reported numerical results. They are included with the report. The full histogram figures were created in the local notebook and are referenced below; their original image files are not included in this report package.

| Output | Location relative to `notebooks2/` |
|---|---|
| Population summary | `tables2/lda_population_summary.csv` |
| Original centroid metrics | `tables2/lda_baseline_geometry.csv` |
| Local sampling distributions | `tables2/lda_local_sampling_distributions.csv` |
| Bootstrap diagnostics | `tables2/lda_bootstrap_diagnostics.csv` |
| Sampled centroid and response arrays | `tables2/lda_sampled_configurations.npz` |
| Local sampling statistics | `tables2/lda_sampling_statistics.csv` |
| Complete server results (including one failure) | `tables2/full_pipeline_summary_grouped_v1.csv` |
| Full bootstrap real–Poisson comparison | `tables2/lda_full_bootstrap_real_vs_poisson.csv` |
| All valid geometric configurations | `tables2/lda_all_geometry_configurations.csv` |
| Consolidated means and counts | `tables2/lda_final_geometry_summary.csv` |
| Consolidated standard deviations | `tables2/lda_final_geometry_sd.csv` |
| Server script | `../server_lda/full_pipeline_sampling/run_full_pipeline.py` |

### Detailed notebook figures

These links resolve when this report is placed in `notebooks2/` alongside the original saved figures. Each figure has four subject-specific panels. PNG and PDF versions were saved locally.

| Metric | Local sampling distributions | Real reference vs. Poisson null | Real vs. Poisson bootstrap |
|---|---|---|---|
| Affine rank | [PNG](figures2/lda_sampling_affine_rank.png) · [PDF](figures2/lda_sampling_affine_rank.pdf) | [PNG](figures2/lda_reference_vs_poisson_affine_rank.png) · [PDF](figures2/lda_reference_vs_poisson_affine_rank.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_affine_rank.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_affine_rank.pdf) |
| Effective rank | [PNG](figures2/lda_sampling_effective_rank.png) · [PDF](figures2/lda_sampling_effective_rank.pdf) | [PNG](figures2/lda_reference_vs_poisson_effective_rank.png) · [PDF](figures2/lda_reference_vs_poisson_effective_rank.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_effective_rank.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_effective_rank.pdf) |
| Participation ratio | [PNG](figures2/lda_sampling_participation_ratio.png) · [PDF](figures2/lda_sampling_participation_ratio.pdf) | [PNG](figures2/lda_reference_vs_poisson_participation_ratio.png) · [PDF](figures2/lda_reference_vs_poisson_participation_ratio.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_participation_ratio.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_participation_ratio.pdf) |
| Mean pairwise distance | [PNG](figures2/lda_sampling_mean_pairwise_distance.png) · [PDF](figures2/lda_sampling_mean_pairwise_distance.pdf) | [PNG](figures2/lda_reference_vs_poisson_mean_pairwise_distance.png) · [PDF](figures2/lda_reference_vs_poisson_mean_pairwise_distance.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_mean_pairwise_distance.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_mean_pairwise_distance.pdf) |
| Normalized distance | Not generated in Cell 14 | [PNG](figures2/lda_reference_vs_poisson_normalized_distance.png) · [PDF](figures2/lda_reference_vs_poisson_normalized_distance.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_normalized_distance.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_normalized_distance.pdf) |
| Distance CV | [PNG](figures2/lda_sampling_distance_cv.png) · [PDF](figures2/lda_sampling_distance_cv.pdf) | [PNG](figures2/lda_reference_vs_poisson_distance_cv.png) · [PDF](figures2/lda_reference_vs_poisson_distance_cv.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_distance_cv.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_distance_cv.pdf) |
| Mean transition angle | [PNG](figures2/lda_sampling_mean_transition_angle.png) · [PDF](figures2/lda_sampling_mean_transition_angle.pdf) | [PNG](figures2/lda_reference_vs_poisson_mean_transition_angle.png) · [PDF](figures2/lda_reference_vs_poisson_mean_transition_angle.pdf) | [PNG](figures2/lda_bootstrap_real_vs_poisson_mean_transition_angle.png) · [PDF](figures2/lda_bootstrap_real_vs_poisson_mean_transition_angle.pdf) |

> Report basis: the numerical outputs shared during the December 2026 notebook/server workflow and the `grouped_v1` server script. The summary plots use reported rounded means and percentile endpoints, not reconstructed raw sampling distributions. No additional statistical tests or simulations were performed for this report.
