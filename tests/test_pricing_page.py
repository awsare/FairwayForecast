"""Tests for the pricing endpoints and the page that uses them."""
import pytest
from fastapi.testclient import TestClient

from fairwayforecast.api.forecast import get_model
from fairwayforecast.api.main import app
from fairwayforecast.api.pricing import get_average_demand
from fairwayforecast.api.schemas import EXAMPLE_REQUEST
from test_api import FakeModel


@pytest.fixture
def client():
    app.dependency_overrides[get_model] = FakeModel
    yield TestClient(app)
    app.dependency_overrides.clear()


def compare(client, **assumptions):
    response = client.get('/pricing/compare', params=assumptions)
    assert response.status_code == 200
    return {s['name']: s for s in response.json()}


def test_page_is_served(client):
    response = client.get('/pricing')
    assert response.status_code == 200
    assert response.headers['content-type'].startswith('text/html')


def test_days_cover_2023(client):
    days = client.get('/pricing/days').json()
    dates = [d['request']['date'] for d in days]
    assert len(dates) == 365 and dates[0] == '2023-01-01' and dates[-1] == '2023-12-31'
    assert days[-1]['request']['next_days_holiday'] == [True, False]  # New Year's Day 2024


def test_defaults_match_the_published_results(client):
    """docs/PRICING.md quotes these."""
    s = compare(client)
    assert {name: round(100 * v['gain_over_fixed'], 1) for name, v in s.items()} == {
        'fixed': 0.0, 'best_single': 0.6, 'forecast': 2.0, 'perfect': 2.8}
    assert s['best_single']['price'][0] == 54
    assert (min(s['forecast']['price']), max(s['forecast']['price'])) == (35, 61)
    assert get_average_demand() == pytest.approx(0.703, abs=0.0005)


@pytest.mark.parametrize('same_every_day, expected', [(False, 1.4), (True, -0.3)])
def test_gain_over_the_best_single_price_matches_the_readme(client, same_every_day, expected):
    """README.md leads with the first, and shows the second as what happens if the assumption is wrong."""
    s = compare(client, same_every_day=same_every_day)
    gain = (1 + s['forecast']['gain_over_fixed']) / (1 + s['best_single']['gain_over_fixed']) - 1
    assert round(100 * gain, 1) == expected


def test_prices_stay_within_the_chosen_limits(client):
    s = compare(client, base_price=80, spread=0.1, elasticity=-2)
    assert set(s['fixed']['price']) == {80}
    assert all(72 <= p <= 88 for p in s['forecast']['price'])


@pytest.mark.parametrize('bad', [{'elasticity': 1}, {'spread': 2}, {'base_price': 0}])
def test_rejects_impossible_assumptions(client, bad):
    assert client.get('/pricing/compare', params=bad).status_code == 422


def test_suggested_price_is_the_best_option(client):
    answer = client.post('/price', json=EXAMPLE_REQUEST).json()
    best = max(answer['options'], key=lambda o: o['expected_revenue'])
    assert answer['predicted_crowdedness'] == 1.0  # FakeModel's 1.4, clipped
    assert answer['price'] == best['price'] > 50


def test_price_rejects_date_past_history(client):
    assert client.post('/price', json={**EXAMPLE_REQUEST, 'date': '2024-06-01'}).status_code == 422
