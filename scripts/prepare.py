"""Clean the raw training data and build its features.

The same steps as notebooks 01_clean and 03_features, for builds that run without
notebooks. Run before backtest.py and register.py.

Usage: python scripts/prepare.py
"""
import pandas as pd

from fairwayforecast.clean import AFTER_TRAINING_HOLIDAY, clean
from fairwayforecast.features import build_features
from fairwayforecast.paths import PROCESSED, RAW
from fairwayforecast.schema import validate_clean

df = validate_clean(clean(pd.read_csv(RAW / 'golf_demand_expanded_train.csv')))
df.to_csv(PROCESSED / 'train_cleaned.csv', index=False)
build_features(df, AFTER_TRAINING_HOLIDAY).to_csv(PROCESSED / 'train_cleaned_features.csv', index=False)
print('prepared', len(df), 'days')
