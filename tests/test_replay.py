"""Tests for the replay: each forecast uses only the past, and models are replaced when they should be."""
import pandas as pd
import pytest

from fairwayforecast.api.forecast import get_history
from fairwayforecast.replay import replay

DATES = pd.date_range('2023-01-25', '2023-03-05')  # crosses two retraining days
CHANGED_FROM = pd.Timestamp('2023-02-15')


@pytest.fixture(scope='module')
def history():
    return get_history()


@pytest.fixture(scope='module')
def runs(history):
    return {retrain: replay(history, DATES, retrain=retrain) for retrain in (False, True)}


@pytest.mark.parametrize('retrain', [False, True])
def test_later_actuals_do_not_change_forecasts(history, runs, retrain):
    """Rewrite what happened from one day on; forecasts up to and including that day must not move."""
    altered = history.copy()
    later = altered['Date'] >= CHANGED_FROM
    altered.loc[later, 'Crowdedness'] = 0.0
    altered.loc[later, 'Temperature'] = -10.0

    before, after = runs[retrain], replay(altered, DATES, retrain=retrain)

    seen = before['Date'] <= CHANGED_FROM
    pd.testing.assert_series_equal(after.loc[seen, 'pred'], before.loc[seen, 'pred'])
    assert not after.loc[~seen, 'pred'].equals(before.loc[~seen, 'pred'])  # the change does reach later days


def test_monthly_retrains_on_the_first_of_each_month(runs):
    r = runs[True]
    expected = r['Date'].dt.to_period('M').dt.start_time - pd.Timedelta(days=1)
    expected[r['Date'].dt.month == 1] = DATES[0] - pd.Timedelta(days=1)  # the first model
    assert (r['trained_through'] == expected).all()


def test_frozen_keeps_its_first_model(runs):
    assert (runs[False]['trained_through'] == DATES[0] - pd.Timedelta(days=1)).all()
    assert list(runs[False]['Date']) == list(DATES)
