---
name: log-experiment
description: Append a finished run to docs/experiments.md with command, commit and verdict.
disable-model-invocation: true
---
Run directory: $ARGUMENTS
Read summary_sample.csv and summary_image.csv there. Append one entry to docs/experiments.md: date, git commit hash, exact command, hypothesis, mean +/- std (sample level), verdict vs colour baseline. Never round up or invent values.
