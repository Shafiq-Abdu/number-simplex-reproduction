- # Meeting notes  , Dec 17

##  To do 

-
  - 
  - Relational memory and relational representations in hpc
  - spike count correlation 
  - Poisson GLM encoding model alongside these analyses.


## .notes on  Relational memory 
**relationship between numbers** is represented in the HPC.

- [Relational Memory and the Hippocampus: Representations and Methods — Konkel & Cohen, 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2751650/)
- [A map of abstract relational knowledge in the human hippocampal-entorhinal cortex — Garvert et al., 2017](https://elifesciences.org/articles/17086)

 - Does the population represent numerical identity, distance, ordering, the arithmetic rule, or a combination of these? or Can different arithmetic expressions with the same solution have a common representation?


```mermaid
flowchart LR
    A[Operand 1] --> O[Operator] --> B[Operand 2] --> C[Computation period] --> F[Feedback]
    A -.-> R1[Population vector R1]
    B -.-> R2[Population vector R2]
    B -.-> W[Post-operand activity]
    C -.-> W
```


![alt text](arithmetic_task_timeline.png)





 - Which time window would be most meaningful for studying relational information?
 - Should we consider the entire computation period or smaller temporal windows?


### 1. Operand-level relational analysis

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

# 
- Example: $(1,3)$, $(4,6)$ and $(5,7)$ all have a difference of 2.
- Do their neural difference vectors have similar directions or magnitudes?
- Similarly, $(1,4)$ and $(2,3)$ have the same sum. Are the sums of their population vectors similar?



**How  to test this?**

- Group trials by each numerical relationship.

- Compare neural vectors within the same group and across different groups using distances or similarity measures.

- Should i do the same geometry analysis ?

#

### 2. Post-operand relational analysis

- Once the second operand is shown, the subject has both operands and the operator available for the calculation.
- Instead of adding or subtracting population vectors ourselves, examine the activity that the brain actually produces during this period.
- Extract a population vector from the second operand onset until just before feedback.

- repeat idea 1 again 

## 3. Contextual representations
- [Distinct neuronal populations in the human brain combine content and context , Nature, 2026](https://www.nature.com/articles/s41586-025-09910-2)
- [Abstract representations emerge in human hippocampal neurons during inference , Nature, 2024](https://www.nature.com/articles/s41586-024-07799-x)

# 

- One idea from the literature is that hippocampal activity may represent an item together with its context (and content).
- The same second operand could have a different representation depending on what came before it.

for example , 


| First operand | Operator | Second operand |
| ---: | :---: | ---: |
| 2 | + | **3** |
| 4 | + | **3** |
| 7 | - | **3** |
| 8 | - | **3** |

- The second operand is always 3, but its context changes.
- Instead of assuming its representation ( mu ) depends only on the number, we can consider:

$$
\mu_b(t) \quad \longrightarrow \quad \mu_{b\mid a,o}(t)
$$

- and  averaging all presentations of 3 together  might carry some  information.

to do : 

- Fix the second operand and compare its population representation across different first operands and operators.
-
- Check whether the same context gives a reproducible representation across repeated trials.

## 4. Working memory and retention of the first operand

- When the second operand appears, the first operand is no longer visible, but the subject still needs it to solve the problem.

- Some papers suggest that persistent hippocampal activity supports working memory and may also be related to long-term memory formation.

- another idea is  the :  population trajectories and attractor stability during working memory. ( not sure whether the recordings are sufficient to study attractor dynamics.)

- Want  to see whether the representation of the first operand remains, disappears or returns during computation.

**How to test this one?**

Read references :
- [Persistent activity during working memory maintenance predicts long-term memory formation in the human hippocampus ,Neuron, 2024](https://doi.org/10.1016/j.neuron.2024.09.013)
- [Persistently active neurons in human medial frontal and medial temporal lobe support working memory ,Nature, 2017](https://www.nature.com/articles/nn.4509)
- [Hippocampal stimulation reveals causal role of persistent neural activity in human working memory ](https://pubmed.ncbi.nlm.nih.gov/40894650/)

#
- Estimate a reference population vector for each number using independent first-operand trials.
- Compare the activity at later time points with the reference for the actual first operand and with references for other numbers.
- Construct a similarity matrix across time and across numbers.
- Check whether the first operand is still represented when the operator or second operand is shown.
- Compare with the representation of the currently visible number.


neural trajectory possiblilty : 
```mermaid
flowchart LR
    A[2 + 3] --> A1[Trajectory A] --> R[Possible shared state: 5]
    B[4 + 1] --> B1[Trajectory B] --> R
    C[7 - 2] --> C1[Trajectory C] --> R
    D[2 + 4] --> D1[Trajectory D] --> S[Possible state: 6]
```


 - Check whether same-solution trajectories become more similar after the second operand is shown.

 to read : '

- [Human Hippocampal Neurons Track Moments in a Sequence of Events , Journal of Neuroscience, 2021](https://pubmed.ncbi.nlm.nih.gov/34183446/)
- [Hippocampal stimulation reveals causal role of persistent neural activity in human working memory , 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12393521/)
- [Attractor and integrator networks in the brain , Khona & Fiete, 2022](https://www.nature.com/articles/s41583-022-00642-0)
- [Geometry of abstract learned knowledge in the hippocampus . Nature, 2021](https://www.nature.com/articles/s41586-021-03652-7)


 ## 5. representation hypothesis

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
| $c$ | Correctness and  context |
| $h$ | Previous trial history |
| $t$ | Time within the trial |


##


- Questions 


- Which of these ideas is worth starting with, and how should we frame the relational memory question ?
-  GCC TCS (Gulf Coast Consortium)
- Overleaf content
- meeting ext week




## Reading 

- [Relational Memory and the Hippocampus: Representations and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC2751650/)
- [Measuring and interpreting neuronal correlations](https://www.nature.com/articles/nn.2842)
- [Information-limiting correlations](https://www.nature.com/articles/nn.3807)
- [Abstract representations emerge in human hippocampal neurons during inference](https://www.nature.com/articles/s41586-024-07799-x)
- [Distinct neuronal populations in the human brain combine content and context](https://www.nature.com/articles/s41586-025-09910-2)
- [Neuronal codes for arithmetic rule processing in the human brain — Kutter et al.](https://doi.org/10.1016/j.cub.2022.01.054)
- [Persistent activity during working memory maintenance predicts long-term memory formation in the human hippocampus](https://doi.org/10.1016/j.neuron.2024.09.013)
- [Hippocampal stimulation reveals causal role of persistent neural activity in human working memory](https://pubmed.ncbi.nlm.nih.gov/40894650/)
- [Human Hippocampal Neurons Track Moments in a Sequence of Events](https://pubmed.ncbi.nlm.nih.gov/34183446/)

