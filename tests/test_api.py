import numpy as np
import pytest
from fastapi.testclient import TestClient

from fairwayforecast.api.forecast import get_history, get_model, get_model_version, request_features
from fairwayforecast.api.main import app
from fairwayforecast.api.schemas import EXAMPLE_REQUEST, ForecastRequest
from fairwayforecast.features import build_features


class FakeModel:
    """Stands in for the registry model, which CI doesn't have."""
    feature_names_in_ = np.array(['lag_1', 'holiday_eve', 'long_weekend', 'bridge_day'])

    def predict(self, X):
        return np.array([1.4])  # out of range, to check clipping


@pytest.fixture
def client():
    app.dependency_overrides[get_model] = FakeModel
    yield TestClient(app)
    app.dependency_overrides.clear()


def body(date, holidays=()):
    """A request for date; holidays are offsets from it (0 = the day itself)."""
    return {'date': date, 'holiday': 0 in holidays, 'event': False,
            'fcst_temperature': 5.0, 'fcst_humidity': 50.0, 'fcst_windy': False, 'fcst_outlook': 'sunny',
            'next_days_holiday': [1 in holidays, 2 in holidays]}


def test_health(client):
    app.dependency_overrides[get_model_version] = lambda: '3'
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok', 'model_version': '3'}


def test_root_redirects_to_docs(client):
    response = client.get('/', follow_redirects=False)
    assert response.status_code == 307
    assert response.headers['location'] == '/docs'


def test_example_request_works(client):
    assert client.post('/forecast', json=EXAMPLE_REQUEST).status_code == 200


# 2024-01-01 is a Monday, the day after the history ends
@pytest.mark.parametrize('holidays, flag', [((1,), 'holiday_eve'), ((0,), 'long_weekend')])
def test_forecast_calendar_flags(client, holidays, flag):
    response = client.post('/forecast', json=body('2024-01-01', holidays))
    assert response.status_code == 200
    assert response.json()['predicted_crowdedness'] == 1.0
    assert response.json()[flag]


def test_forecast_bridge_day(client):
    # Friday between a Thursday holiday and Saturday
    request = body('2023-03-10')
    history = get_history().copy()
    history.loc[history['Date'] == '2023-03-09', 'Holiday'] = 1
    app.dependency_overrides[get_history] = lambda: history
    assert client.post('/forecast', json=request).json()['bridge_day']


def test_features_match_training_pipeline():
    """A request built from a real day gives the same features as building them over the whole history."""
    history = get_history()
    expected = build_features(history).set_index('Date')
    i = history.index[history['Date'] == '2023-05-03'][0]
    day, after = history.loc[i], history.loc[i + 1:i + 2]
    request = ForecastRequest(
        date=day['Date'].date(), holiday=day['Holiday'], event=day['Event'],
        fcst_temperature=day['Fcst_Temperature'], fcst_humidity=day['Fcst_Humidity'],
        fcst_windy=day['Fcst_Windy'], fcst_outlook=day['Fcst_Outlook'],
        next_days_holiday=after['Holiday'].tolist())

    row = request_features(request, history).set_index('Date').drop(columns='Crowdedness')
    want = expected.loc[[day['Date']], row.columns]
    np.testing.assert_allclose(row.astype(float).to_numpy(), want.astype(float).to_numpy())


@pytest.mark.parametrize('change', [
    {'next_days_holiday': [False]},
    {'next_days_holiday': [False, False, False]},
    {'fcst_outlook': 'foggy'},
])
def test_forecast_rejects_bad_requests(client, change):
    assert client.post('/forecast', json={**body('2024-01-01'), **change}).status_code == 422


def test_forecast_rejects_date_past_history(client):
    assert client.post('/forecast', json=body('2024-06-01')).status_code == 422
