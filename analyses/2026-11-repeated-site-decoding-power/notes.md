[Baker 2021: Power Contours: Optimising Sample Size and Precision in Experimental Psychology and Human Neuroscience](https://pmc.ncbi.nlm.nih.gov/articles/PMC8329985/)
[Raudenbush, Liu 2000, Statistical power and optimal design for multisite randomized trials ](https://pubmed.ncbi.nlm.nih.gov/10937329/)

The textbook framework here is power analysis for a **two-level (multisite / clustered) design**, and your decoding grid already contains everything needed to fit its parameters. I fitted them from the grid with no new decoding.

## The framework

Treat each session as a cluster, its trials as the lower-level replicates, and neurons as features that set the effect size. The single-decode effect of session *s* (null-corrected balanced accuracy) is modelled as:

$$e_s = \delta(n) + u_s + \varepsilon_s,\qquad u_s\sim\mathcal N(0,\tau^2),\quad \varepsilon_s\sim\mathcal N\!\big(0,\ \sigma_{\text{trial}}^2(T)+\sigma_{\text{neuron}}^2(n)\big)$$

- **δ(n)**: mean effect when decoding *n* neurons per session.
- **τ**: true differences between sessions (animal, placement, lab).
- **σ_trial(T)**: decoder noise from having a finite number of trials T. The pseudo-session null SD estimates it.
- **σ_neuron(n)**: variation due to *which* n neurons were recorded.

The region-level test is a one-sided, one-sample t-test on the S session effects, which is the random-effects mean. Everything collapses into one standardized effect per session:

$$d(n,T)=\frac{\delta(n)}{\sqrt{\tau^2+\sigma_{\text{neuron}}^2+\sigma_{\text{trial}}^2}},\qquad \text{power}=1-F_{\text{nct}}\!\big(t_{1-\alpha,S-1};\,S-1,\ d\sqrt S\big),\qquad S_{80}\approx\frac{(z_{0.95}+z_{0.80})^2}{d^2}+2=\frac{6.2}{d^2}+2$$

This is the standard calculation for multisite trials (Raudenbush & Liu 2000) and for trials × participants "power contours" (Baker et al. 2021). Neurons enter only through d(n). That makes the whole design question one of how fast d grows with n.


## Variables

| Symbol       | Meaning                                                                                                                   | Unit / value            |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| **S**        | number of sessions (recordings) that sample the region                                                                    | count                   |
| **n**        | neurons decoded per session in the region                                                                                 | count                   |
| **N**        | total neurons, N = S × n                                                                                                  | count                   |
| **T**        | trials per session                                                                                                        | median 348              |
| **e_s**      | effect in one session: balanced accuracy of one decode minus the median of its pseudo-session null                        | accuracy units          |
| **δ(n)**     | mean of e_s over sessions                                                                                                 | accuracy units          |
| **σ_trial**  | noise from the finite number of trials, estimated as the pseudo-session null SD                                           | ≈ 0.59/√T ≈ 0.031       |
| **σ_neuron** | variation from *which* n neurons were recorded                                                                            | 0.03–0.04               |
| **τ**        | true differences between sessions (animal, placement)                                                                     | 0 to 0.07, grows with n |
| **d(n)**     | standardized effect per session, δ / √(τ² + σ_neuron² + σ_trial²)                                                         | dimensionless           |
| **d₁, b**    | fit d(n) = d₁·nᵇ: d₁ is d with one neuron, b is the scaling exponent (b = 0.5 if neurons carried independent information) | per region              |
| **S80**      | smallest S giving 80% power: one-sided one-sample t-test on the S session effects, α = 0.05                               | sessions                |


## Fitted parameter values

**1. Noise from trials.** σ_trial ≈ **0.59/√T**, scaling as T^−0.43 (r = −0.70). The binomial floor would be 0.5/√T; the excess is cross-validation and hyperparameter overhead. At the median T = 348 trials (10–90%: 241–535), σ_trial ≈ 0.031.

**2. Variance decomposition (coarse groups).**

|         | n   | δ     | σ_trial | σ_neuron | τ_session | total SD | **d**    | S80 (nct) |
| ------- | --- | ----- | ------- | -------- | --------- | -------- | -------- | --------- |
| CTX-VIS | 5   | 0.033 | 0.031   | 0.042    | 0.036     | 0.063    | **0.53** | 24        |
| CTX-VIS | 20  | 0.062 | 0.034   | 0.039    | 0.071     | 0.088    | **0.70** | 15        |
| TH      | 5   | 0.017 | 0.031   | 0.040    | ~0        | 0.049    | **0.36** | 50        |
| TH      | 20  | 0.035 | 0.033   | 0.042    | 0.037     | 0.066    | **0.54** | 24        |
| HPF     | 5   | 0.008 | 0.030   | 0.030    | ~0        | 0.038    | **0.20** | 151       |
| HPF     | 20  | 0.010 | 0.033   | 0.030    | ~0        | 0.042    | **0.24** | 108       |

At small n, all of the difference between sessions is explained by trial noise plus the luck of which neurons were recorded. True session heterogeneity (τ) appears only from about 10–20 neurons per session, and in cortex it grows roughly in proportion to the signal.

**3. How d grows with neurons: d(n) ≈ d₁·nᵇ**, fitted on cells with n ≤ 30 and at least 15 sessions.

| Region      | d₁   | b         | d at n=5 | S80 at n=5 | S80 at n=20    |
| ----------- | ---- | --------- | -------- | ---------- | -------------- |
| VISam       | 0.32 | 0.46      | 0.68     | 15         | 6              |
| VISp        | 0.31 | 0.30      | 0.50     | 26         | 12             |
| CTX-VIS     | 0.31 | 0.28      | 0.48     | 29         | 14             |
| LP          | 0.26 | 0.36      | 0.47     | 30         | 13             |
| LGd         | 0.20 | 0.39      | 0.38     | 46         | 17             |
| TH          | 0.23 | 0.27      | 0.36     | 49         | 24             |
| VPM         | 0.23 | 0.26      | 0.35     | 52         | 26             |
| CA1 / CA3   | 0.17 | 0.23–0.30 | 0.25     | ~95        | 42–53          |
| HPF         | 0.13 | 0.23      | 0.19     | 172        | 91             |
| PO, SUB, DG | —    | ≈0        | 0.1–0.18 | 200–700    | no gain from n |

The median exponent across well-fitted Beryl regions is **b ≈ 0.33**. Full tables: `/private/tmp/claude-501/-Users-olivier-Documents-oliche-quarto-analyses-2026-11-repeated-site-decoding-power/8ec5ed3e-5b2e-4f11-a1be-bade4afb5293/scratchpad/planning_params2.csv` and `/private/tmp/claude-501/-Users-olivier-Documents-oliche-quarto-analyses-2026-11-repeated-site-decoding-power/8ec5ed3e-5b2e-4f11-a1be-bade4afb5293/scratchpad/planning_fits.csv`.

## What the parameters mean for planning

- **The planning rule:** S80 ≈ 6.2 / (d₁² n^{2b}) + 2.
- **The exponent b is the key number.** If neurons carried independent information, b would be 0.5: S would scale as 1/n, total neurons would be constant, and sessions and neurons would be interchangeable. The measured b ≈ 0.3 means S80 ∝ n^−0.6 and total neurons ∝ n^+0.4. That explains your report's finding that spreading a fixed number of neurons over more sessions is most efficient: it follows from b < 0.5, and b itself is the quantity worth reporting.
- **Sessions, not neurons, are the cost unit.** The practical reading is that going from 5 to 20 neurons per session in a region roughly halves the sessions needed in cortex and thalamus. Regions with b ≈ 0 (PO, SUB, DG) gain nothing from more neurons; only more sessions help.
- **More trials help little.** At n = 20 in CTX-VIS, trial noise is only about 15% of the total variance, so doubling trials cuts S80 by about 7%. Most of the variance comes from which neurons you get and from differences between sessions.

## Checks and caveats

- **The formula matches the resampling.** Across 205 cells, the noncentral-t prediction agrees with resampled t-test power within 0.03 at S = 30 and 0.05 at S = 12. At S = 5 it is optimistic by about 0.06, because session effects have heavy tails. Add a few sessions when S is small.
- **The formula needs more sessions than your design map, at large n.** The design map uses Fisher combination, which reaches 80% with fewer sessions (TH n = 30: 12 vs 22; HPF n = 120: 5 vs 11). Fisher tests a different null ("at least one session decodes"). The t-test framework answers "the typical session decodes", which is the right target for planning.
- **The d values are uncertain.** With about 100 sessions, the standard error of d is about 0.1, so CTX-VIS at n = 5 (d = 0.53) means S80 somewhere in 18–35. The estimates also come from the same data that made these regions BWM-significant, so they are optimistic for marginal regions. For a conservative plan, use the lower confidence bound of d.
- **Large-n cells are a selected subset.** They use only sessions with many neurons in the region, which is why the fits are restricted to n ≤ 30.
- **Ten CV runs would reduce σ_trial by 15–25%**, which only matters at small n.

The two scripts are in the scratchpad (`planning_params.py`, `planning_params2.py`), not yet in the project. I can add them as analysis `011` with a "planning model" section in the report, replacing the "N80 in neurons" framing with S80(n, T) and the fitted (d₁, b) table.




I've made the figure: `/Users/olivier/Documents/figures/2026-11-11_s80_curves_allen.png`. The script that draws it is `/private/tmp/claude-501/-Users-olivier-Documents-oliche-quarto-analyses-2026-11-repeated-site-decoding-power/8ec5ed3e-5b2e-4f11-a1be-bade4afb5293/scratchpad/s80_curves.py`. Regions use their Allen colours from `iblatlas`, and CTX-VIS takes the colour of the Allen region VIS.

