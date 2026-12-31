"""Replay 2023 day by day, once retraining monthly and once frozen at the end of 2022.

The backtest asks how good the modeling approach is; this asks how the deployed
system would have behaved. Every day of 2023 is forecast from what was known the
evening before, with the same feature code the API uses. Both runs log each
prediction and error to data/processed/replay_2023.csv and to MLflow. Nothing is
registered or promoted.

Usage: python scripts/replay.py
"""
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from fairwayforecast.api.forecast import get_history
from fairwayforecast.models import load_params
from fairwayforecast.paths import PROCESSED, ROOT
from fairwayforecast.replay import MODEL, replay

LOG = PROCESSED / 'replay_2023.csv'
RUNS = {'frozen': False, 'monthly': True}  # name -> retrain?
NEW_YEAR_2024 = {pd.Timestamp('2024-01-01'): 1}  # known in advance, needed to forecast Dec 30 and 31


def difference_interval(diff, block=7, n=10_000):
    """95% interval for the mean of diff, resampling whole weeks because nearby days are related."""
    blocks = [diff[i:i + block] for i in range(0, len(diff), block)]
    sums, sizes = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
    picks = np.random.default_rng(42).integers(len(blocks), size=(n, len(blocks)))
    return np.percentile(sums[picks].sum(axis=1) / sizes[picks].sum(axis=1), [2.5, 97.5])


mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment('replay')

history = get_history()
dates = history.loc[history['Date'].dt.year == 2023, 'Date']
params = load_params('best')[MODEL]

logs = {}
for name, retrain in RUNS.items():
    r = replay(history, dates, retrain=retrain, holidays_after=NEW_YEAR_2024, params=params)
    logs[name] = r
    with mlflow.start_run(run_name=name):
        mlflow.log_params({'model': MODEL, 'retrain': name, 'year': 2023,
                           **{f'hp_{k}': v for k, v in params.items()}})
        for month, m in r.groupby(r['Date'].dt.month):
            mlflow.log_metric('month_rmse', root_mean_squared_error(m.actual, m.pred), step=month)
        mlflow.log_metrics({'rmse': root_mean_squared_error(r.actual, r.pred),
                            'mae': mean_absolute_error(r.actual, r.pred),
                            'r2': r2_score(r.actual, r.pred),
                            'days': len(r)})
        mlflow.log_text(r.to_csv(index=False), 'daily.csv')

log = pd.concat([r.assign(run=name) for name, r in logs.items()], ignore_index=True)
log.to_csv(LOG, index=False)


def summary(r):
    return pd.Series({'RMSE': root_mean_squared_error(r.actual, r.pred),
                      'MAE': mean_absolute_error(r.actual, r.pred),
                      'bias': r.error.mean()})


monthly = pd.DataFrame({name: r.groupby(r['Date'].dt.month).error.apply(lambda e: np.sqrt((e ** 2).mean()))
                        for name, r in logs.items()}).rename_axis('month')
monthly['difference'] = monthly['monthly'] - monthly['frozen']
print('RMSE by month (negative difference: retraining helped)')
print(monthly.round(4).to_string())

print('\nWhole year')
print(pd.DataFrame({name: summary(r) for name, r in logs.items()}).T.round(4).to_string())

# January is the same model in both runs, so it says nothing about retraining
after = {name: r[r['Date'].dt.month > 1] for name, r in logs.items()}
for label, loss in {'squared error': np.square, 'absolute error': np.abs}.items():
    diff = loss(after['monthly'].error.to_numpy()) - loss(after['frozen'].error.to_numpy())
    low, high = difference_interval(diff)
    print(f'\nFeb-Dec mean {label}, monthly minus frozen: {diff.mean():+.5f} (95% interval {low:+.5f} to {high:+.5f})')
print('\nlog:', LOG.relative_to(ROOT))
