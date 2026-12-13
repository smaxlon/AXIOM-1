# AXIOM-1

**A small, reproducible research laboratory for arithmetic learning in causal Transformers.**

ENSAR AI LABS · Experimental research, not a general-purpose language model.

> Release in preparation: this initial overview precedes the upload of the original source code, datasets, experiment reports and checkpoints.

AXIOM-1 investigates whether a decoder trained from random initialization learns addition within the training distribution and transfers to longer operands. The project includes a compact PyTorch implementation, deterministic synthetic datasets, an independent arithmetic verifier, frozen checkpoints, controlled experiments, raw predictions and interactive HTML reports.

## Historical experimental results

Exact match requires a correct freely generated sum and an EOS token. ID denotes unseen operand pairs from the training number range (0–99); OOD denotes two three-digit operands.

| Configuration | ID (505) | OOD (505) |
| --- | ---: | ---: |
| Baseline, validation-selected epoch 17 | 423 / 505 (83.76%) | 0 / 505 |
| Absolute-position control, epoch 20 | 387 / 505 (76.63%) | 0 / 505 |
| A: rotary position embeddings, epoch 20 | 305 / 505 (60.40%) | 0 / 505 |
| B: least-significant digit first, epoch 20 | 429 / 505 (84.95%) | 0 / 505 |
| C: fixed operand place-value codes, epoch 20 | 441 / 505 (87.33%) | 0 / 505 |

The epoch-17 baseline is a historical reference, not a matched epoch-20 comparison. Each ablation uses a single paired seed (42) and 1,280 updates per arm. The baseline has 103,055 trainable parameters; RoPE has 102,031. The experiments do **not** establish length generalization, an internal arithmetic algorithm, or statistical robustness across seeds. The old diagnostic splits have been repeatedly evaluated and should not be treated as untouched final holdouts.

## Research scope

The original training data comprises 4,040 problems, with separate 505-example validation, ID and OOD splits. Commuted operand pairs cannot cross splits. The project has 38 unit tests covering data integrity, tokenization, causal masking, training and evaluation.

Future work: independent seeds, controlled tests of premature EOS, matched-budget comparisons with carry supervision, and a fresh final transfer evaluation. No adoption statistics or external validation are claimed.
