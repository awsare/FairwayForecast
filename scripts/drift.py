"""Compare 2023 with the years before it, and save an Evidently drift report.

Writes reports/drift_2023.html: every model feature, Crowdedness and the model's
prediction, all of 2023 against all earlier days. Also prints two checks: the same
comparison for 2022, to show how much an ordinary year differs, and each month of
2023 against the same month of earlier years.

Evidently needs pandas 2 and this project uses pandas 3, so this script prepares the
data and drift_report.py runs Evidently in its own environment.

Usage: python scripts/drift.py
"""
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from fairwayforecast.api.forecast import get_history
from fairwayforecast.features import OUTLOOKS, build_features
from fairwayforecast.models import TARGET, fit_and_predict
from fairwayforecast.paths import ROOT

df = build_features(get_history())

# Predictions that never saw their own month: retrain monthly from 2019, as backtest.py does
preds = []
for month in pd.period_range('2019-01', '2023-12', freq='M'):
    test = df[df['Date'].dt.to_period('M') == month]
    if test[TARGET].notna().any():  # not the covid closure
        preds.append(fit_and_predict('Gradient boosting', df[df['Date'] < month.start_time], test))
df['prediction'] = pd.concat(preds)  # blank before 2019

# one outlook column reads better in the report than four 0/1 columns
onehot = [f'Fcst_Outlook_{o}' for o in OUTLOOKS]
df['Fcst_Outlook'] = df[onehot].dropna().idxmax(axis=1).str.removeprefix('Fcst_Outlook_')
df = df.drop(columns=onehot).dropna(subset=[TARGET])  # closed and missing days say nothing about demand

out = ROOT / 'reports'
out.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    data = Path(tmp) / 'data.csv'
    df.to_csv(data, index=False)
    subprocess.run(['uv', 'run', str(ROOT / 'scripts' / 'drift_report.py'), str(data),
                    str(out / 'drift_2023.html')], check=True)
