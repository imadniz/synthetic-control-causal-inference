\# Causal Impact Estimation Using Synthetic Control Methods



\## Measuring the Effect of California's Proposition 99 on Cigarette Consumption



\### The Problem



When a policy change or intervention happens in one region and you can't run a randomized A/B test, how do you estimate the causal impact?



\### The Approach



\*\*Synthetic Control Methods\*\* — construct a weighted combination of untreated units that mirrors the treated unit's pre-intervention behavior, then measure the post-intervention divergence.



In 1988, California passed Proposition 99, imposing a 25-cent-per-pack excise tax on cigarettes. We estimate its causal effect on per-capita cigarette sales by building a "Synthetic California" from other states that didn't implement similar policies.



This is the same methodology used by \*\*Meta\*\* (GeoLift), \*\*Google\*\* (CausalImpact), \*\*Uber\*\*, and \*\*Microsoft\*\* for geo-based experiments and product launch measurement.



\### Key Results



\- Proposition 99 reduced per-capita cigarette sales by \*\*~18 packs/year\*\* on average

\- Peak reduction of \*\*27 packs/year\*\* by 2000

\- Effect \*\*compounded over time\*\* — not a one-time drop but a long-term behavioral change

\- Statistically significant based on permutation inference (p = 0.077)

\- Pre-intervention validation confirms model generalizes (MAPE = 3.5%)



\### What Makes This Analysis Rigorous



| Step | What It Does | Why It Matters |

|------|-------------|----------------|

| Pre-intervention validation | Holds out pre-treatment data to test generalization | If the model can't predict known data, don't trust its counterfactual |

| Placebo tests | Applies SCM to every state to build null distribution | Provides formal statistical inference without parametric assumptions |

| Method comparison | Compares constrained SCM vs Ridge regression | Confirms results aren't an artifact of one algorithm |

| Sparse weights | Only 5 states contribute to synthetic California | Clean interpolation, not overfitting |



\### Project Structure

```

├── notebooks/

│   ├── 01\_data\_exploration.ipynb

│   ├── 02\_synthetic\_control.ipynb

│   ├── 03\_validation\_and\_inference.ipynb

│   └── 04\_results\_and\_business\_insights.ipynb

├── src/

│   └── synthetic\_control.py

├── figures/

├── requirements.txt

└── README.md

```



\### Business Applications



The same methodology applies to:

\- \*\*Marketing geo-lift tests\*\* — Did our ad campaign in Austin actually increase conversions?

\- \*\*Pricing experiments\*\* — What was the impact of a price change in one region?

\- \*\*Feature rollouts\*\* — Did launching a feature in one market improve engagement?

\- \*\*Capacity planning\*\* — What would demand have looked like without a supply disruption?



\### Tech Stack



Python 3.9+ · pandas · NumPy · SciPy · scikit-learn · matplotlib · seaborn



\### How to Run

```bash

git clone https://github.com/yourusername/synthetic-control-causal-inference.git

cd synthetic-control-causal-inference

pip install -r requirements.txt

jupyter notebook

```



Open the notebooks in order (01 → 04).



\### References



\- Abadie, Diamond, \& Hainmueller (2010). \*Synthetic Control Methods for Comparative Case Studies\*. JASA.

\- Abadie (2021). \*Using Synthetic Controls: Feasibility, Data Requirements, and Methodological Aspects\*. JEL.

\- Facure, M. \*Causal Inference for the Brave and True\* (open-source textbook).



\### Author



\*\*Imad Nizami\*\* — Data Scientist specializing in experimentation, causal inference, and predictive modeling.

