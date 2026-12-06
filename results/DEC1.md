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