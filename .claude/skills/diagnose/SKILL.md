---
name: diagnose
description: Diagnose why model results are poor or unstable; audit the pipeline without changing code.
disable-model-invocation: true
allowed-tools: Read, Grep, Glob, Bash
---
Do not modify any code in this skill.
1. Run the leakage-auditor subagent.
2. Run python -m pytest -m "not slow" -q.
3. Read the latest runs/*/summary_sample.csv; compare every deep-model row with the colour-baseline row.
4. For one fold, compare train vs validation AUC per epoch to check overfitting.
5. Verify ImageNet weights load and input normalisation is applied exactly once.
6. Output a ranked list of likely causes with evidence, then the single cheapest experiment to confirm the top cause. Stop.
