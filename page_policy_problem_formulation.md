# Problem Formulation: Reference-Anchored Post-Training for Page Recommendation

## 1. Objective

Learn a personalized page-construction policy that improves real user engagement over a strong but messy production recommender.

The target is **safe local improvement around production behavior**, not unrestricted global optimization over all possible pages.

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| \(\mathcal I=\{1,\dots,N\}\) | movie catalog |
| \(x_i\in\mathbb R^d\) | feature vector of movie \(i\) |
| \(u\) | user |
| \(z_u\in\mathbb R^d\) | learned user embedding |
| \(h_{u,t}\) | user history before request \(t\) |
| \(c_t\) | request context: time, device, region, availability, constraints |
| \(s_t=\phi(u,z_u,h_{u,t},c_t)\) | recommender state |
| \(a_t\) | full recommendation page shown at time \(t\) |
| \(y_t\) | user response to page \(a_t\) |
| \(r_t=R(s_t,a_t,y_t)\) | engagement reward |
| \(\beta\) | historical black-box production recommender |
| \(\pi_0\) | behavior-cloned transformer/reference policy |
| \(\pi_\theta\) | learned post-trained page policy |
| \(\widehat P(y\mid s,a)\) | learned user-choice simulator |
| \(\widehat r(s,a)\) | simulator-predicted expected reward |

---

## 3. Page as a Structured Action

A page is a structured slate of lists:

\[
a=(L_1,\dots,L_M).
\]

Each list is ordered:

\[
L_m=(\ell_m,i_{m,1},\dots,i_{m,K_m}),
\]

where \(\ell_m\) is the list/row type and \(i_{m,k}\in\mathcal I\) is the movie in row \(m\), position \(k\).

The feasible action set is

\[
a\in\mathcal A(s),
\]

where \(\mathcal A(s)\) enforces catalog availability, page-template validity, no invalid duplicates, maturity rules, regional rules, and business constraints.

---

## 4. Real Environment

The true user response model is unknown:

\[
y_t\sim P^\star(\cdot\mid s_t,a_t).
\]

The expected true reward is

\[
r^\star(s,a)
=
\mathbb E_{Y\sim P^\star(\cdot\mid s,a)}[R(s,a,Y)].
\]

For one-shot page optimization, the value of a policy is

\[
V^\star(\pi)
=
\mathbb E_{s\sim d}
\mathbb E_{a\sim\pi(\cdot\mid s)}[r^\star(s,a)].
\]

For sequential engagement, the value is

\[
J^\star(\pi)
=
\mathbb E_{\tau\sim P^\star,\pi}
\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
\]

The contextual-bandit version is the clean base problem; the sequential MDP version is the extension.

---

## 5. Available Data and Models

### Logged Data

\[
\mathcal D=\{(s_i,a_i,y_i,r_i)\}_{i=1}^n,
\qquad
 a_i\sim\beta_i(\cdot\mid s_i).
\]

The logging policy \(\beta_i\) may vary over time because of A/B tests, hand-tuned rules, and production changes.

### Production Recommender

\[
\beta(a\mid s)
\]

is strong but messy, black-box-like, non-differentiable, and not suitable for direct optimization.

### Behavior-Cloned Transformer

\[
\pi_0(a\mid s)\approx\beta(a\mid s).
\]

\(\pi_0\) is the **reference policy** used for initialization, regularization, and approximate logging-propensity modeling.

### User-Choice Simulator

\[
\widehat P(y\mid s,a)
\]

induces

\[
\widehat r(s,a)
=
\mathbb E_{Y\sim\widehat P(\cdot\mid s,a)}[R(s,a,Y)].
\]

The simulator is an imperfect reward model, not the real environment.

---

## 6. Learned Policy

The post-trained policy is

\[
\pi_\theta(a\mid s).
\]

Because pages are sequences, a transformer can factorize

\[
\pi_\theta(a\mid s)
=
\prod_{j=1}^{|a|}\pi_\theta(a_j\mid s,a_{<j}),
\]

where \(a_j\) may be a row token, movie token, separator token, or page-control token.

---

## 7. Statistical Target: Safe Local Improvement

Define the trust-region policy class

\[
\Pi_\epsilon
=
\left\{
\pi:
\mathbb E_{s\sim\mathcal D}
D_{\mathrm{KL}}(\pi(\cdot\mid s)\|\pi_0(\cdot\mid s))
\le \epsilon
\right\}.
\]

Optionally require support overlap:

\[
\operatorname{supp}(\pi)
\subseteq
\operatorname{supp}(\beta).
\]

The ideal local-improvement target is

\[
\pi_\epsilon^\star
=
\arg\max_{\pi\in\Pi_\epsilon}J^\star(\pi).
\]

This is the statistically defensible estimand under offline data.

---

## 8. Post-Training Surrogate

A basic KL-regularized simulator objective is

\[
\max_\theta
\mathbb E_{s\sim\mathcal D}
\left[
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[\widehat r(s,a)]
-
\lambda_{\mathrm{KL}}
D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_0(\cdot\mid s))
\right].
\]

Because \(\widehat r\) is imperfect, use a pessimistic reward:

\[
\widetilde r(s,a)
=
\widehat r(s,a)
-
\lambda_{\mathrm{unc}}U(s,a)
-
\lambda_{\mathrm{ood}}D_{\mathrm{OOD}}(s,a)
-
\sum_j\lambda_j c_j(s,a).
\]

Terms:

| Term | Meaning |
|---|---|
| \(U(s,a)\) | simulator uncertainty |
| \(D_{\mathrm{OOD}}(s,a)\) | distance from logged-policy support |
| \(c_j(s,a)\) | guardrail or constraint cost |

Final training surrogate:

\[
\max_\theta
\mathbb E_{s\sim\mathcal D}
\left[
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[\widetilde r(s,a)]
-
\lambda_{\mathrm{KL}}
D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_0(\cdot\mid s))
\right].
\]

---

## 9. Candidate-Page Fine-Tuning

For each state \(s\), generate candidate pages

\[
\mathcal C(s)=\{a^{(1)},\dots,a^{(K)}\}
\]

from production-like regions: samples from \(\pi_0\), local edits, constrained beam search, retrieval-augmented construction, or reranking.

Score candidates by

\[
q(s,a)=\widetilde r(s,a).
\]

### Preference-Style Objective

If

\[
q(s,a^+)>q(s,a^-),
\]

create a pair \(a^+\succ_s a^-\) and minimize

\[
\mathcal L_{\mathrm{pref}}
=
-
\mathbb E
\left[
\log\sigma
\left(
\eta\left[
\log\pi_\theta(a^+\mid s)-\log\pi_\theta(a^-\mid s)
-
\log\pi_0(a^+\mid s)+\log\pi_0(a^-\mid s)
\right]
\right)
\right].
\]

### Reward-Weighted Behavior Cloning

Define

\[
p^\star(a^{(k)}\mid s)
=
\frac{\exp(q(s,a^{(k)})/\tau)}
{\sum_{\ell=1}^K\exp(q(s,a^{(\ell)})/\tau)}.
\]

Minimize

\[
\mathcal L_{\mathrm{RWBC}}
=
-
\sum_s\sum_{k=1}^Kp^\star(a^{(k)}\mid s)
\log\pi_\theta(a^{(k)}\mid s)
+
\lambda_{\mathrm{BC}}\mathcal L_{\mathrm{BC}}.
\]

---

## 10. Offline Policy Evaluation

Policy selection should use held-out logs, not simulator score alone.

Let \(\widehat\beta(a\mid s)\) be an estimated logging propensity. If true propensities are unavailable, \(\pi_0(a\mid s)\) may be used only as an approximation.

Importance ratio:

\[
\rho_i=\frac{\pi(a_i\mid s_i)}{\widehat\beta(a_i\mid s_i)}.
\]

Direct method:

\[
\widehat V_{\mathrm{DM}}(\pi)
=
\frac1n\sum_{i=1}^n
\mathbb E_{a\sim\pi(\cdot\mid s_i)}[\widehat r(s_i,a)].
\]

Inverse propensity scoring:

\[
\widehat V_{\mathrm{IPS}}(\pi)
=
\frac1n\sum_{i=1}^n\rho_i r_i.
\]

Doubly robust estimate:

\[
\widehat V_{\mathrm{DR}}(\pi)
=
\frac1n\sum_{i=1}^n
\left[
\widehat m_\pi(s_i)+\rho_i(r_i-\widehat r(s_i,a_i))
\right],
\]

where

\[
\widehat m_\pi(s_i)
=
\mathbb E_{a\sim\pi(\cdot\mid s_i)}[\widehat r(s_i,a)].
\]

For full pages, practical OPE may require row-level, slot-level, item-level, or candidate-set-level propensity approximations.

---

## 11. Safe Deployment Rule

Let \(\pi_{\mathrm{base}}\) be the current production policy or \(\pi_0\).

Deploy \(\pi_\theta\) only if

\[
\mathrm{LCB}_{\mathrm{OPE}}(\pi_\theta)
\ge
\mathrm{UCB}_{\mathrm{OPE}}(\pi_{\mathrm{base}})+\Delta.
\]

For cautious rollout, use a mixture policy:

\[
\pi_\alpha=(1-\alpha)\pi_{\mathrm{base}}+\alpha\pi_\theta.
\]

---

## 12. Main Caveat

If true logging propensities are not recorded, then offline evaluation is not fully unbiased.

\[
\widehat\beta(a\mid s)=\pi_0(a\mid s)
\]

is an approximation, not a replacement for randomized logging.

Therefore, the defensible claim is **safe local improvement under overlap**, not global optimality.

---

## 13. Final Problem Definition

Given

\[
\mathcal D=\{(s_i,a_i,y_i,r_i)\}_{i=1}^n,
\qquad
\pi_0(a\mid s)\approx\beta(a\mid s),
\qquad
\widehat P(y\mid s,a),
\]

learn

\[
\pi_\theta(a\mid s)
\]

by solving the constrained local-improvement problem

\[
\begin{aligned}
\max_{\pi_\theta}\quad
& J^\star(\pi_\theta) \\
\text{s.t.}\quad
& \mathbb E_sD_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_0(\cdot\mid s))\le\epsilon, \\
& \operatorname{supp}(\pi_\theta)\subseteq\operatorname{supp}(\beta), \\
& \mathrm{LCB}_{\mathrm{OPE}}(\pi_\theta)
\ge
\mathrm{UCB}_{\mathrm{OPE}}(\pi_{\mathrm{base}})+\Delta, \\
& \mathbb E[c_j(s,a)]\le b_j\quad\forall j.
\end{aligned}
\]

Since \(J^\star\) is unknown, train with the pessimistic simulator surrogate

\[
\max_\theta
\mathbb E_{s\sim\mathcal D}
\left[
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[\widetilde r(s,a)]
-
\lambda_{\mathrm{KL}}D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_0(\cdot\mid s))
\right],
\]

and validate with slate-aware offline evaluation plus online A/B testing.

---

## 14. Thesis

A behavior-cloned page transformer is a reference policy; the user-choice simulator is an imperfect reward model; the historical logs are off-policy statistical evidence. Safe improvement comes from pessimistic simulator-guided post-training inside a reference-policy trust region, followed by slate-aware offline evaluation and conservative deployment.
