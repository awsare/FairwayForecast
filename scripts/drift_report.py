# /// script
# requires-python = "==3.13.*"
# dependencies = ["evidently==0.7.23", "pandas<3"]
# ///
"""The Evidently half of drift.py, which runs it. Takes the data csv and the html path to write."""
import sys

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

CATEGORICAL = ['Weekday', 'Month', 'Holiday', 'Event', 'Fcst_Windy', 'Fcst_Outlook', 'is_weekend',
               'is_day_off', 'holiday_eve', 'long_weekend', 'bridge_day', 'golden_week']


def compare(reference, current):
    """Evidently's drift preset with its default tests. Returns the snapshot and the drifted column names."""
    # a column with one value in both (Month within a month) has nothing to compare
    columns = [c for c in current.columns
               if c != 'Date' and pd.concat([reference[c], current[c]]).nunique() > 1]
    definition = DataDefinition(categorical_columns=[c for c in columns if c in CATEGORICAL],
                                numerical_columns=[c for c in columns if c not in CATEGORICAL])
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current[columns], data_definition=definition),
        Dataset.from_pandas(reference[columns], data_definition=definition))

    drifted = []
    for metric in snapshot.dict()['metrics']:
        config = metric['config']
        if 'column' in config:
            # p-values flag when small, distances when large
            low = 'p_value' in config['method']
            if (metric['value'] < config['threshold']) if low else (metric['value'] >= config['threshold']):
                drifted.append(config['column'])
    return snapshot, drifted, len(columns)


data_path, html_path = sys.argv[1:]
df = pd.read_csv(data_path, parse_dates=['Date'])
year, month = df['Date'].dt.year, df['Date'].dt.month

for y in (2023, 2022):
    snapshot, drifted, n = compare(df[year < y], df[year == y])
    print(f'\n{y} vs all earlier years: {len(drifted)} of {n} columns drifted: {drifted}')
    if y == 2023:
        snapshot.save_html(html_path)

for y in (2023, 2022):
    print(f'\nEach month of {y} vs the same month of earlier years')
    for m in range(1, 13):
        _, drifted, n = compare(df[(year < y) & (month == m)], df[(year == y) & (month == m)])
        print(f'{m:2d}: {len(drifted):2d} of {n}: {drifted}')
