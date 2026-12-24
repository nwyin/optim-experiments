
## Hypotheses

H1: Optimizer differences diminish with scale (like speedup does)
H2: Optimizer differences amplify with scale (representations diverge more)
H3: Non-monotonic relationship (differences peak at intermediate scales)

```
$ python scripts/run_experiment.py --config config/test_config.yaml --optimizer muon
```

TODO

- refactor how we do configs; too many yaml files will make me neurotic
- throw away model_scale_sweep; we can consolidate the functions in there to somewhere else and remove the script
- clean up readmes, other scripts
- find better names for analysis scripts