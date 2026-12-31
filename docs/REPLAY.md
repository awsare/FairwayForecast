# 2023 Replay

Does retraining the model as 2023 goes by make its forecasts better? **No, not measurably.**

The [walk-forward backtest](../scripts/backtest.py) asks how good the modeling approach is. The replay asks how the deployed system would have behaved over time.

```bash
uv run python scripts/replay.py
```

It needs no setup beyond `uv sync`. It does not register or promote any model.

## Method

- Each day of 2023 is forecast from what was known the evening before: past crowdedness, that day's weather forecast and the calendar. The features come from the same code the API uses.
- The **frozen** run trains once, on 2014 to 2022.
- The **monthly** run also retrains on the first of each month from February, on all data before that day.
- Both use the production model, gradient boosting with the tuned settings in [configs/best_params.json](../configs/best_params.json). The settings are not searched again.

Each prediction and its error are written to `data/processed/replay_2023.csv`, and each run is logged to the `replay` experiment in MLflow.

## Results

| 2023, 365 days | RMSE | MAE | Bias (predicted minus actual) |
| --- | --- | --- | --- |
| Frozen | 0.0983 | 0.0686 | -0.0090 |
| Monthly retraining | 0.0991 | 0.0691 | -0.0074 |

| Month | Frozen RMSE | Monthly RMSE |
| --- | --- | --- |
| Jan | 0.112 | 0.112 |
| Feb | 0.123 | 0.124 |
| Mar | 0.073 | 0.075 |
| Apr | 0.086 | 0.085 |
| May | 0.063 | 0.061 |
| Jun | 0.069 | 0.074 |
| Jul | 0.090 | 0.092 |
| Aug | 0.099 | 0.102 |
| Sep | 0.184 | 0.185 |
| Oct | 0.071 | 0.073 |
| Nov | 0.077 | 0.074 |
| Dec | 0.072 | 0.072 |

January is the same model in both runs. Over February to December, retraining had the higher error in 8 months and the lower error in 3. The 95% interval for the difference in mean squared error (monthly minus frozen) is -0.00014 to +0.00049, which includes zero. It comes from resampling whole weeks.

## Reading the result

- **Why retraining may add little:** the model starts with nine years of history, so a few more months are a small share of it. It also gets recent crowdedness through its lag and rolling features, without being retrained.
- **September** is the worst month in both runs, mostly because of 1 and 19 September. The course was far emptier than forecast (0.21 both days), and the [truth file](../data/eval/golf_demand_expanded_truth.csv) marks both as private events. No input tells the model about those, so retraining cannot help.
- **What this does not show:** it covers one year of one dataset. Retraining could still matter if demand shifted. Comparing the two runs again on later data would show that.
