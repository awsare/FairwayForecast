"""Replay a year day by day, as the deployed forecast would have lived through it."""
from types import SimpleNamespace

import pandas as pd

from fairwayforecast.api.forecast import request_features
from fairwayforecast.features import build_features
from fairwayforecast.models import TARGET, fit_and_predict

MODEL = 'Gradient boosting'  # what register.py puts in production
NEW_YEAR_2024 = {pd.Timestamp('2024-01-01'): 1}  # known in advance, needed to forecast Dec 30 and 31


def daily_request(history, date, holidays_after):
    """The API request for one day: its day-ahead forecast and the calendar, never its actuals.

    holidays_after gives the holiday flag of days past the end of history."""
    day = history.loc[history['Date'] == date].iloc[0]
    upcoming = [date + pd.Timedelta(days=i) for i in (1, 2)]
    holiday = history.set_index('Date')['Holiday']
    return SimpleNamespace(
        date=date, holiday=day['Holiday'], event=day['Event'],
        fcst_temperature=day['Fcst_Temperature'], fcst_humidity=day['Fcst_Humidity'],
        fcst_windy=day['Fcst_Windy'], fcst_outlook=day['Fcst_Outlook'],
        next_days_holiday=[holiday.get(d, holidays_after.get(d, 0)) for d in upcoming])


def replay(history, dates, retrain=True, holidays_after=None, params=None):
    """Forecast each of dates from the evening before, in order.

    history is the cleaned daily frame, covering both the training years and dates.
    The first model is trained on everything before dates[0]. With retrain=True it is
    replaced on the first of each later month by one trained on everything before
    that day; otherwise it stays frozen. params are passed to fit_and_predict.

    Returns one row per date: Date, pred, actual, error (pred - actual) and
    trained_through, the last day the model that made the forecast had seen."""
    features = build_features(history)  # only the training rows are taken from this
    log, trained_on, month = [], None, None
    for date in dates:
        if trained_on is None or (retrain and date.month != month):
            trained_on = features[features['Date'] < date]
        month = date.month

        # tomorrow: features from the past only, the same code the API runs
        row = request_features(daily_request(history, date, holidays_after or {}), history)
        # fit_and_predict refits on every call, so it is given the whole run of days a model serves
        log.append((date, trained_on, row))

    return _score(log, history, params)


def _score(log, history, params):
    """Predict each model's days in one fit, then attach the actuals."""
    actual = history.set_index('Date')[TARGET]
    served = {}
    for date, trained_on, row in log:
        served.setdefault(trained_on['Date'].max(), (trained_on, []))[1].append(row)

    results = []
    for trained_through, (trained_on, rows) in served.items():
        rows = pd.concat(rows, ignore_index=True)
        rows[TARGET] = rows['Date'].map(actual)  # for scoring; never a model input
        pred = fit_and_predict(MODEL, trained_on, rows, params)
        results.append(pd.DataFrame({'Date': rows.loc[pred.index, 'Date'], 'pred': pred,
                                     'actual': rows.loc[pred.index, TARGET],
                                     'trained_through': trained_through}))

    r = pd.concat(results, ignore_index=True)
    r.insert(3, 'error', r['pred'] - r['actual'])
    return r
