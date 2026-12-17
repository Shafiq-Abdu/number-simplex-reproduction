# Research Meeting — December 17, 2026

## Main idea: What does the hippocampus represent during arithmetic?

- Two directions I want to work on in parallel:
  - Spike-count correlations and population covariance.
  - Relational memory and relational representations in the hippocampus (HPC).
- Continue developing the Poisson GLM encoding model in PyTorch alongside these analyses.
- I am still figuring out the geometry part. I want to explore what the population represents before assuming a particular geometry.
- I started some population-level analysis, but found mistakes in how I extracted trials and constructed population vectors. I need to fix and verify those before interpreting any results.
- I have also been reading about the biological functions of the hippocampus, particularly how it connects information across different events.
- These are ideas I want to discuss, not conclusions. I would like your suggestions on how to frame the relational memory question and which experiments to prioritize.

## 1. Spike-count correlations and covariance

- So far, we have mainly looked at population means when studying representations and geometry.
- Following our discussion during Anna's talk, I started thinking about whether the mean alone is enough.
- Two conditions can have similar mean firing rates but different relationships between neurons.

$$
\mu_A \approx \mu_B, \qquad \Sigma_A \neq \Sigma_B
$$

- Here, $\mu$ is the mean population vector and $\Sigma$ is the covariance matrix.
- For example, two neurons could increase their activity together in one condition but fluctuate in opposite directions in another.
- The mean population vectors might look similar even if these patterns are different.

**How can we test this?**

- Calculate spike-count correlations between simultaneously recorded neurons across repeated trials.
- Separate correlations due to shared numerical tuning from correlations in trial-to-trial fluctuations within the same condition.
- Compare correlation and covariance patterns across operands, operators and computation periods.
- Later, compare decoding performance with the original trials and with trials shuffled independently across neurons within each condition. This preserves individual tuning while disrupting shared trial-to-trial fluctuations.
- Check whether correlations help, hurt or have little effect on decoding performance.
- I am still figuring out how to estimate covariance reliably, especially if we have many neurons and few trials.

**Discussion:** Can we use covariance or other population statistics, rather than only the mean, to study geometry? How should we connect spike-count correlations with decoding accuracy?

## 2. Relational memory — how we started

- Instead of asking how each number is represented, I want to ask how the **relationship between numbers** is represented in the HPC.
- The hippocampus is involved in connecting items, events and their contexts, not just representing individual items.
- Does the population represent numerical identity, distance, ordering, the arithmetic rule, or a combination of these?
- I want to begin with two approaches using raw population activity, without LDA or an encoding or decoding model.

```mermaid
flowchart LR
    A[Operand 1] --> O[Operator] --> B[Operand 2] --> C[Computation period] --> F[Feedback]
    A -.-> R1[Population vector R1]
    B -.-> R2[Population vector R2]
    B -.-> W[Post-operand activity]
    C -.-> W
```

*Conceptual task timeline; exact extraction windows still need to be checked.*

### 2.1 Operand-level relational analysis

- Let $a$ and $b$ be the first and second operands.
- Extract population spike-count vectors $R_1$ and $R_2$ from the same trial using matched time windows.
- Each entry corresponds to the same neuron in both vectors.
- Define a numerical function $f(a,b)$ and a neural function $F(R_1,R_2)$.
- Ask whether pairs with the same numerical relationship have similar neural relational vectors.

| Numerical relationship | Possible neural function |
| --- | --- |
| Sum: $a+b$ | $R_1+R_2$ |
| Signed difference: $b-a$ | $R_2-R_1$ |
| Absolute difference: $\lvert b-a\rvert$ | $\lvert R_2-R_1\rvert$ (componentwise) |
| Distance: $\lvert b-a\rvert$ | $\lVert R_2-R_1\rVert_2$ |
| Ordering: $\operatorname{sign}(b-a)$ | Direction of $R_2-R_1$ |

- Example: $(1,3)$, $(4,6)$ and $(5,7)$ all have a difference of 2.
- Do their neural difference vectors have similar directions or magnitudes?
- Similarly, $(1,4)$ and $(2,3)$ have the same sum. Are the sums of their population vectors similar?

**How can we test this?**

- Group trials by each numerical relationship.
- Compare neural vectors within the same group and across different groups using distances or similarity measures.
- Also compare with a simple number-tuning null model, because ordinary magnitude tuning could produce these patterns without a separate relational code.
- Keep the first and second operand positions separate, since the same number might be represented differently in each position.

**Discussion:** I am still figuring out what the best neural function would be and how to frame this mathematically. Is there a better way to connect the numerical and neural relationships?

### 2.2 Post-operand relational analysis

- Once the second operand is shown, the subject has both operands and the operator available for the calculation.
- Instead of adding or subtracting population vectors ourselves, examine the activity that the brain actually produces during this period.
- Extract a population vector from the second operand onset until just before feedback.
- Also examine shorter windows: early and late second operand, after the second operand, and before the response if its timestamp is available.
- Use firing rates when window lengths differ.

**How can we test this?**

- Compare population vectors for trials with the same numerical distance, signed difference, sum or operator.
- Compare correct trials with the same solution but different expressions, such as $2+3=5$, $4+1=5$ and $7-2=5$.
- Check whether a common solution representation exists even when the operands or operators are different.
- Keep sum and solution separate where possible; they are the same in addition trials.
- Make sure we distinguish the mathematical result from any answer shown or reported in the task.

## 3. Contextual representations

- One idea from the literature is that hippocampal activity may represent an item together with its context.
- The same second operand could have a different representation depending on what came before it.

| First operand | Operator | Second operand |
| ---: | :---: | ---: |
| 2 | + | **3** |
| 4 | + | **3** |
| 7 | - | **3** |
| 8 | - | **3** |

- The second operand is always 3, but its context changes.
- Instead of assuming its representation depends only on the number, we can consider:

$$
\mu_b(t) \quad \longrightarrow \quad \mu_{b\mid a,o}(t)
$$

- Perhaps averaging all presentations of 3 together hides some of this information.

**How can we test this?**

- Fix the second operand and compare its population representation across different first operands and operators.
- Change one part of the context at a time where possible.
- Check whether the same context gives a reproducible representation across repeated trials.
- Look for contextual differences after accounting for simple operand and operator effects.

**Discussion:** Could context-dependent representations explain some of the weak or noisy number representations in our previous analyses?

## 4. Working memory and retention of the first operand

- When the second operand appears, the first operand is no longer visible, but the subject still needs it to solve the problem.
- Some studies suggest that persistent hippocampal activity supports working memory and may also be related to long-term memory formation.
- I also came across work on population trajectories and attractor stability during working memory.
- I want to see whether the representation of the first operand remains, disappears or returns during computation.

**How can we test this?**

- Estimate a reference population vector for each number using independent first-operand trials.
- Compare the activity at later time points with the reference for the actual first operand and with references for other numbers.
- Construct a similarity matrix across time and across numbers.
- Check whether the first operand is still represented when the operator or second operand is shown.
- Compare with the representation of the currently visible number.

**Discussion:** I am not sure whether the recordings are sufficient to study attractor dynamics. Is a time-dependent similarity analysis a reasonable first step? Also, our task can test short-term retention more directly than long-term memory formation.

## 5. Time cells and neural trajectories

- The HPC contains time cells as well as place cells. Some neurons respond at particular moments in a sequence, including during waiting periods.
- Perhaps our population does not represent only numbers, but also the progression of the arithmetic task.
- Instead of using one mean vector for an entire interval, we could consider a population vector at each time point, $X_i(t)$.
- A trial can then be viewed as a trajectory in the original neural population space.
- Different arithmetic expressions with the same solution might become more similar as the computation progresses.

```mermaid
flowchart LR
    A[2 + 3] --> A1[Trajectory A] --> R[Possible shared state: 5]
    B[4 + 1] --> B1[Trajectory B] --> R
    C[7 - 2] --> C1[Trajectory C] --> R
    D[2 + 4] --> D1[Trajectory D] --> S[Possible state: 6]
```

*Hypothesis only; the trajectories and shared states have not been observed in our data.*

**How can we test this?**

- Extract population activity over short time bins across the trial.
- Construct a time-by-time population similarity matrix to examine the progression of the task.
- Compare distances over time for distinct expressions with the same solution and those with different solutions, initially using correct trials.
- Check whether same-solution trajectories become more similar after the second operand is shown.
- Separate elapsed time from stimulus responses, and separate computation from response and feedback where possible.
- Convergence would be interesting, but it would not by itself establish an attractor.

**Discussion:** Can we study this without dimensionality reduction initially? What additional evidence would we need to make an attractor interpretation?

## 6. A broader representation hypothesis

- Previously, we mainly grouped population activity by the numerical identity $k$:

$$
X\mid k
$$

- Perhaps the neural population depends on several variables together:

$$
X(t)\mid a,o,b,r,c,h
$$

| Variable | Meaning |
| --- | --- |
| $a$ | First operand |
| $o$ | Operator |
| $b$ | Second operand |
| $r$ | Mathematical solution |
| $c$ | Correctness and other task context |
| $h$ | Previous trial history |
| $t$ | Time within the trial |

- Some variables are related by definition, so we need to be careful about interpreting them separately.
- We may also need to look beyond the population mean to covariance and temporal structure.
- Kutter et al. found arithmetic-rule information in human hippocampal activity, which is another reason not to focus only on individual number identity.
- I want to understand which of these variables or combinations are reliably represented in our data.

## 7. Next steps

- Fix the trial extraction and population-vector construction; verify neuron identities, event timestamps, trial counts and repeat availability.
- Start with raw population activity: operand relationships, contextual representations and first-operand retention.
- In parallel, study spike-count correlations and continue the PyTorch Poisson GLM encoding implementation.
- Extend the relational analyses later using Poisson GLM encoding and Bayesian decoding, if useful.
- Check reliability, use matched comparisons and appropriate null models before interpreting geometry or differences between groups.
- Main winter goal: work through the biologically motivated hypotheses and relevant papers, then develop the research over the coming year.

**Main question for discussion:** Which of these ideas is worth starting with, and how should we frame the relational memory question given our experimental design?

## References

- [Relational Memory and the Hippocampus: Representations and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC2751650/)
- [Measuring and interpreting neuronal correlations](https://www.nature.com/articles/nn.2842)
- [Information-limiting correlations](https://www.nature.com/articles/nn.3807)
- [Abstract representations emerge in human hippocampal neurons during inference](https://www.nature.com/articles/s41586-024-07799-x)
- [Distinct neuronal populations in the human brain combine content and context](https://www.nature.com/articles/s41586-025-09910-2)
- [Neuronal codes for arithmetic rule processing in the human brain — Kutter et al.](https://doi.org/10.1016/j.cub.2022.01.054)
- [Persistent activity during working memory maintenance predicts long-term memory formation in the human hippocampus](https://doi.org/10.1016/j.neuron.2024.09.013)
- [Hippocampal stimulation reveals causal role of persistent neural activity in human working memory](https://pubmed.ncbi.nlm.nih.gov/40894650/)
- [Human Hippocampal Neurons Track Moments in a Sequence of Events](https://pubmed.ncbi.nlm.nih.gov/34183446/)

## Other discussion points

- GCC TCS (Gulf Coast Consortium)
- Overleaf content
