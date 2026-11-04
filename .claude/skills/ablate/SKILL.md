---
name: ablate
description: Plan and run one minimal ablation experiment, changing exactly one thing.
disable-model-invocation: true
---
Experiment: $ARGUMENTS
1. State the hypothesis and the one change in two lines.
2. Commit the current state, then make only that change.
3. Use the same folds and seeds as the previous best run.
4. Hand off to the experiment-runner subagent (smoke first).
5. Summarise mean +/- std vs previous best and vs the colour baseline: helped, neutral, or hurt. Never tune on test folds.
