# llm-ab-eval: statistics for comparing LLM variants

[![ci](https://github.com/sn77mrk/llm-ab-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/llm-ab-eval/actions/workflows/ci.yml)

Small, tested toolkit that answers the questions behind "is prompt/model B really better than A?":
how many eval prompts do I need, when is a difference real, and which habits create fake wins.

**All experiments use simulated eval sets with known ground truth**, so each statistical claim is checked against the truth.
No real product or customer data is involved.

![False positives from peeking and from many variants](results/figures/false_positives.png)

## What is inside
| Module | Contents |
|---|---|
| `abeval/stats.py` | Wilson CI, two-proportion z-test, exact McNemar, paired bootstrap CI, Cohen's kappa, sample-size / power, Holm correction |
| `abeval/simulate.py` | Paired eval-set simulator (prompt difficulty makes variants' outcomes correlated) and a noisy LLM-judge model |
| `abeval/experiments.py` | 6 experiments: A/A calibration, power curves, peeking, paired vs unpaired, judge noise, multiple variants |
| `tests/` | 13 pytest tests (cross-checks against scipy, textbook sample size, calibration, FWER control) |

## Run
```bash
bash run_all_mac.sh          # venv, install, tests, experiments (~1 minute) -> results/REPORT.md
```

## Findings (full run, see `results/REPORT.md`)
- A/A test with 500 prompts per arm: 5.7% false positives (target 5%).
- Peeking every 100 prompts and stopping at the first p<0.05: 19.4% false positives; Bonferroni over the looks: 2.3%.
- 8 equal variants vs a control, any p<0.05 counts as a win: 25.5% of experiments; Holm correction: 4.7%.
- Detecting +5 percentage points at 70% accuracy needs about 1,250 prompts per variant.
- Same prompts for both variants: McNemar 41% power vs 34% for the unpaired test on identical data.
- A judge that flips 20% of labels (kappa 0.56) cuts a true +8 pp lift to a measured +4.8 pp and power from 91% to 39%.

## Limits
Binary correct/incorrect outcomes only; a symmetric judge-error model; simulated difficulty distribution (normal on the logit scale).
Real eval sets have clustered prompts and non-symmetric judge errors, so use these results to choose n and procedure, not as guarantees.
