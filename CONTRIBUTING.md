# Contributing

Include a minimal example that fails before your fix. Keep evaluation questions independent of the retrieval vocabulary and exclude private prompts, responses and API keys.

## Before opening a pull request

Follow the setup in the [README](README.md), then run the offline checks from the repository root.

```bash
python -m unittest -v
python evaluate.py
```

Describe the behavior before and after the change, the command you ran and any remaining limitations. For benchmark changes include the input version, sample count and baseline. Explain any change in a reported metric.
