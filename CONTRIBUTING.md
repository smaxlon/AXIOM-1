# Contributing to AXIOM-1

Contributions to reproducibility, tests, documentation and well-controlled experiments are welcome.

- Open an issue describing the problem or proposed hypothesis, with a reproducible example where possible.
- Keep changes small and focused. Use a separate branch and provide a clear pull request summary.
- Run `python -B -m unittest discover -v` from the repository root.
- Never overwrite historical checkpoints, raw predictions, reports or hashes; use a new run directory.
- Report seeds, software versions, model configuration, optimizer steps, token counts, data hashes, denominators and negative results.
- Avoid tuning on final test data. Distinguish exploratory findings from preregistered comparisons; use multiple seeds for broader conclusions.
- Do not submit secrets, private data, or code or weights you lack rights to distribute.

By submitting contributions for inclusion, contributors should ensure they can license their work under the repository license.
