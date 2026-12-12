# Cost-Accounted Self-Refinement with Learned Stopping

A language model can revise an answer and make it worse. This project asks whether a small learned stopping rule can tell when to keep revising, using the model's internal state and uncertainty after each answer. The experiments keep [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) frozen and train a small multilayer perceptron (MLP) to make the stop-or-continue decision.

**What we found.** On 500 held-out problems, the three-class stopping policy got **two more answers right** than one pass, using **458 vs. 395 tokens per problem**. Four fixed passes averaged **2,976 tokens** and got **nine fewer answers right** than one pass.

![Accuracy versus average prompt and completion tokens for fixed-pass, entropy-based, and learned stopping policies, with separate panels for each benchmark](docs/figures/accuracy-vs-token-cost.png)

The curves show accuracy across thresholds on cached test runs. The table below reports particular operating points and includes the three-class policy.

## How it works

1. **Generate an answer.** The frozen model answers a math or science question. Each optional revision asks it to critique the previous answer and try again. The run is capped at four total passes.
2. **Record signals after each pass.** The rollout code saves the final-layer hidden state and compact statistics such as token log-probability, entropy, and the score gap between the two most likely tokens.
3. **Train the stopping head.** The binary head learns to identify wrong answers that a later step could fix. The three-class head learns whether the next step is likely to fix, preserve, or spoil the current result. At evaluation, it scores continuation using the difference between the predicted probabilities of a helpful and a harmful revision.
4. **Replay the decision.** The evaluation simulates stopping on precomputed revisions and counts all prompt and completion tokens up to the chosen answer. The reported token totals estimate inference cost under each policy. The experiment does not measure live serving latency.

## Held-out results

The test set has 250 GSM8K and 250 ARC-Challenge problems. Accuracy is the exact match rate after applying the project's answer parsers. An answer flip compares the final answer with the first-pass answer.

| Policy | Exact match | Avg. passes | Avg. tokens | Wrong → right | Right → wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single pass | 87.4% | 1.00 | **395** | 0 | 0 |
| Two fixed passes | 86.8% | 2.00 | 1,176 | 6 | 9 |
| Three fixed passes | 85.0% | 3.00 | 2,053 | 7 | 19 |
| Four fixed passes | 85.6% | 4.00 | 2,976 | 8 | 17 |
| Entropy stopping | 87.4% | 1.00 | 397 | 0 | 0 |
| Learned, hidden states | **88.0%** | 1.14 | 528 | 4 | 1 |
| Learned, log-probs and entropy | 87.8% | 1.21 | 608 | 4 | 2 |
| Learned, both feature types | **88.0%** | 1.29 | 659 | 5 | 2 |
| Learned, three-class | 87.8% | 1.07 | 458 | 2 | 0 |

The three-class policy used about **85% fewer tokens** than four fixed passes and about **16% more** than one pass. The hidden-state policy achieved the same accuracy as the combined binary policy with fewer tokens at the reported operating points. The gains over one pass are small and come from one frozen model and one split. [Saved evaluation results](results/evaluation_results.json)

![Helpful and harmful answer flips and net accuracy change relative to one pass for fixed and adaptive policies](docs/figures/answer-flips.png)

<details>
<summary>Which signals helped the stopping head?</summary>

The log-probability and entropy head scored highest in the test ROC-AUC comparison. The three-class head scored highest on the normalized accuracy-versus-token-budget area. Step-level prediction quality and final policy performance measure different parts of the experiment.

![Comparison of step-level ROC-AUC and normalized accuracy over token budgets for each stopping head](docs/figures/stopping-feature-ablation.png)

[Feature ablation table](results/ablation_table.csv)

</details>

## Evaluation design

The head uses **800 training problems** and **200 validation problems** sampled from the two datasets' training splits. The final **500 test problems** come from their published test splits. The saved runs use a greedy first pass, low-temperature sampling for revisions, and seed 42. The operating-point table uses validation to choose a threshold and looks up the closest threshold on the saved test sweep. The plots show the sweeps, and the individual thresholds and token counts are in the evaluation JSON. [GSM8K](https://github.com/openai/grade-school-math) · [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

## Reproduce the experiments

From the repository root, install the requirements and run the parser and synthetic pipeline tests. The tests run on CPU without downloading data or model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Redraw the charts from the included aggregate results:

```bash
python scripts/plot_results.py --out-dir outputs/figures
```

The full experiment needs a CUDA-capable GPU with bfloat16 support and downloads the datasets and frozen model. Start with the optional short rollout to check inference before generating all three splits.

```bash
python scripts/run_rollouts.py --splits test --dry-run 20 --no-resume
python scripts/run_rollouts.py --splits mlp_train mlp_val test
python scripts/train_stopper.py --include-3class
python scripts/plot_results.py --out-dir outputs/figures
```

The release includes code, tests, and aggregate outputs. The rollout script writes benchmark examples and feature tensors to local `cache/`. Training writes new metrics to `results/` and checkpoints to `outputs/checkpoints/`. Start with [the experiment configuration](configs/experiment.yaml), [the stopping head](src/stopping_mlp.py), or [the policy replay](src/evaluate.py).
