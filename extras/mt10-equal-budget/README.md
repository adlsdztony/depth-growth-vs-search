# MT10 equal-step comparison

This follow-up replays a fixed-depth search on the published logs at commit
`e8c3ebd`. It uses the study's five training seeds at each width.

1. Train depths 1–4 for 0.5M steps each in the logged trajectories.
2. Select the highest validation score, breaking ties in favor of the shallower depth.
3. Allocate 1M further steps to the selected depth and read held-out success at 1.5M.
4. Compare against the 3M-step Grow 1→4 run for the same seed and width.

Both strategies spend 3M training environment steps. Assessment interactions
are tracked separately. Compute is estimated with the original learner FLOP
model, using the actor and critic parameter counts from each logged rollout.
The 95% intervals are Student t intervals on the five paired seed differences.

- [Width 400](budget-w400.json)
- [Width 128](budget-w128.json)

The result files include the selected run, the four validation scores, both
held-out scores and the estimated learner cost per seed. The replay reads the
published logs and writes JSON to standard output. Run it from the repository
root with Python 3.12 or newer.

```bash
python3.12 extras/mt10-equal-budget/budget.py --width 400
python3.12 extras/mt10-equal-budget/budget.py --width 128
```
