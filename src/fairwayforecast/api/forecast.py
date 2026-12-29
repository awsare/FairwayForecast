"""Turn a forecast request into one row of model features."""
from functools import lru_cache

import mlflow
import pandas as pd

from fairwayforecast.clean import clean, encode_raw, fix_units
from fairwayforecast.features import build_features
from fairwayforecast.paths import RAW, ROOT

MODEL_NAME = 'course-demand'
MODEL_ALIAS = 'production'
MODEL_URI = f'models:/{MODEL_NAME}@{MODEL_ALIAS}'
REGISTRY = ROOT / 'mlflow.db'
MIN_HISTORY = 28  # days, the longest rolling window


@lru_cache
def get_history():
    """Cleaned daily history, 2014 to 2023, built from the raw files so no notebook has to run first."""
    train = clean(pd.read_csv(RAW / 'golf_demand_expanded_train.csv'))
    test = fix_units(encode_raw(pd.read_csv(RAW / 'golf_demand_expanded_test.csv')))
    return pd.concat([train, test], ignore_index=True)


@lru_cache
def get_model():
    """The production model, loaded once. Restart the server after a promotion."""
    mlflow.set_tracking_uri(f'sqlite:///{REGISTRY}')
    return mlflow.sklearn.load_model(MODEL_URI)


@lru_cache
def get_model_version():
    """Registry version behind the production alias, or None if nothing has been registered."""
    if not REGISTRY.exists():
        return None
    client = mlflow.MlflowClient(tracking_uri=f'sqlite:///{REGISTRY}')
    return str(client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version)


def request_features(request, history):
    """Features for request.date, using history before that day and the calendar after it."""
    date = pd.Timestamp(request.date)
    first = history['Date'].min() + pd.Timedelta(days=MIN_HISTORY)
    last = history['Date'].max() + pd.Timedelta(days=1)
    if not first <= date <= last:
        raise ValueError(f'date must be from {first.date()} to {last.date()}')

    target = {'Date': date, 'Holiday': int(request.holiday), 'Event': int(request.event),
              'Fcst_Temperature': request.fcst_temperature, 'Fcst_Humidity': request.fcst_humidity,
              'Fcst_Windy': float(request.fcst_windy), 'Fcst_Outlook': request.fcst_outlook}
    upcoming = [{'Date': date + pd.Timedelta(days=i), 'Holiday': int(holiday), 'Event': 0}
                for i, holiday in enumerate(request.next_days_holiday, start=1)]

    new = pd.DataFrame([target, *upcoming])
    new['Weekday'] = new['Date'].dt.day_of_week
    new['Month'] = new['Date'].dt.month

    features = build_features(pd.concat([history[history['Date'] < date], new], ignore_index=True))
    return features[features['Date'] == date]
