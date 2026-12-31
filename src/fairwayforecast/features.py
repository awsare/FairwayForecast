"""Feature building shared by the train and test pipelines."""

import pandas as pd

TO_DROP = ['Temperature', 'Humidity', 'Windy', 'Outlook']
OUTLOOKS = ['sunny', 'overcast', 'rainy', 'snow']  # fixed so train and test get identical columns


def one_hot_outlook(s):
    """One-hot encode an outlook column; missing values stay NaN instead of becoming all zeros."""
    dummies = pd.get_dummies(pd.Categorical(s, categories=OUTLOOKS), prefix=s.name, dtype=float)
    dummies.index = s.index
    return dummies.where(s.notna())


def build_features(df, next_days_holiday=()):
    """Model features for each day of df, one row per day.

    next_days_holiday says whether each day right after df is a holiday. Those are known in advance, and
    without the next two, the last days of df can miss that they are a holiday eve, long weekend or bridge day."""
    n = len(df)
    if len(next_days_holiday):
        after = pd.DataFrame({'Date': pd.date_range(df['Date'].max(), periods=len(next_days_holiday) + 1)[1:],
                              'Holiday': [int(h) for h in next_days_holiday], 'Event': 0})
        after['Weekday'] = after['Date'].dt.day_of_week
        after['Month'] = after['Date'].dt.month
        df = pd.concat([df, after], ignore_index=True)

    df = df.drop(columns=TO_DROP)
    df = pd.concat([df.drop(columns='Fcst_Outlook'), one_hot_outlook(df['Fcst_Outlook'])], axis=1)

    df['lag_1'] = df['Crowdedness'].shift(1)
    df['lag_2'] = df['Crowdedness'].shift(2)
    df['lag_7'] = df['Crowdedness'].shift(7)
    df['lag_14'] = df['Crowdedness'].shift(14)

    df['rolling_7'] = df['Crowdedness'].shift(1).rolling(window=7, min_periods=4).mean()
    df['rolling_28'] = df['Crowdedness'].shift(1).rolling(window=28, min_periods=14).mean()

    df['Fcst_Temperature_3'] = df['Fcst_Temperature'].shift(1).rolling(window=3, min_periods=1).mean()
    df['Fcst_Humidity_3'] = df['Fcst_Humidity'].shift(1).rolling(window=3, min_periods=1).mean()

    df['is_weekend'] = (df['Weekday'] == 5) | (df['Weekday'] == 6)
    df['is_day_off'] = (df['Weekday'] == 5) | (df['Weekday'] == 6) | (df['Holiday'] == 1)
    df['holiday_eve'] = df['Holiday'].shift(-1) == 1

    run = df['is_day_off'].groupby((df['is_day_off'] != df['is_day_off'].shift(1)).cumsum()).transform('size')
    df['long_weekend'] = df['is_day_off'] & (run >= 3)
    df['bridge_day'] = ~df['is_day_off'] & df['is_day_off'].shift(1) & df['is_day_off'].shift(-1)

    md = df['Date'].dt.month * 100 + df['Date'].dt.day
    df['golden_week'] = md.between(429, 505)

    return df.iloc[:n]
