# Results (full run, 3.2 s)

All data here is **simulated** (synthetic eval sets with known ground truth), so every claim can be checked against the truth.
Nothing in this report comes from a real product or a real customer.

## 1. Is the test calibrated? (A/A test)
4000 A/A experiments, 500 prompts per arm, no true difference: the z-test rejected in **5.7%** of them (target 5%).

## 2. How many prompts do I need?
Simulated power of the two-proportion z-test (baseline 70%) next to the analytic sample size for 80% power.

| true lift | n/arm for 80% (analytic) | n=100 | n=200 | n=400 | n=800 | n=1600 |
|---|---|---|---|---|---|---|
| +3 pp | 3554 | 7% | 10% | 16% | 27% | 44% |
| +5 pp | 1251 | 11% | 22% | 37% | 59% | 87% |
| +8 pp | 471 | 26% | 42% | 73% | 96% | 100% |

![power](figures/power_curve.png)

## 3. Peeking and many variants inflate false positives
Checking after every 100 prompts and stopping at the first p<0.05 gives **19.4%** false positives instead of 5.3%;
a Bonferroni correction over the looks brings it to 2.3%.
Comparing 8 equal variants to a control and picking any p<0.05 declares a winner in **25.5%** of experiments; Holm correction gives 4.7%.

![false positives](figures/false_positives.png)

## 4. Use the pairing when both variants answer the same prompts
n=400 shared prompts, true lift +5 pp, outcome correlation between variants 0.27:
McNemar power **41%** vs unpaired z-test **34%** on identical data.

## 5. A noisy LLM judge shrinks the effect you can measure
True lift +8 pp, n=600 prompts. The judge flips the true label with the given error rate.

| judge error | kappa vs truth | measured lift | expected lift·(1−2e) | power |
|---|---|---|---|---|
| 0% | 1.00 | 8.0 pp | 8.0 pp | 91% |
| 5% | 0.88 | 7.2 pp | 7.2 pp | 83% |
| 10% | 0.77 | 6.4 pp | 6.4 pp | 69% |
| 20% | 0.56 | 4.8 pp | 4.8 pp | 39% |

![judge noise](figures/judge_noise.png)

**Take-away:** check judge agreement with humans (kappa) *before* trusting small differences, decide n and the stopping rule up front, pair the comparison, and correct for multiple variants.
