"""Tests for the pricing layer: the demand assumption behaves as described, and prices follow from it."""
import numpy as np
import pytest

from fairwayforecast.pricing import BASE_PRICE, PRICES, SimulatedDemand, best_price, best_single_price, revenue

DAYS = np.array([0.2, 0.5, 0.75, 0.9, 1.0, 1.2])


@pytest.fixture(params=[False, True], ids=['same golfers lost', 'same share lost'])
def response(request):
    return SimulatedDemand(average_demand=0.75, same_every_day=request.param)


def test_base_price_leaves_demand_unchanged(response):
    assert response.at(BASE_PRICE, DAYS) == pytest.approx(DAYS)


@pytest.mark.parametrize('elasticity', [-0.5, -1.0, -2.0])
def test_elasticity_holds_on_an_average_day(response, elasticity):
    response = SimulatedDemand(0.75, elasticity, response.same_every_day)
    change = response.at(BASE_PRICE * 1.1, 0.75) / 0.75 - 1
    assert change == pytest.approx(0.1 * elasticity)


def test_busy_days_lose_a_smaller_share_unless_told_otherwise():
    def share_kept(same_every_day):
        return SimulatedDemand(0.75, same_every_day=same_every_day).at(60, DAYS) / DAYS
    assert (np.diff(share_kept(False)) > 0).all()
    assert share_kept(True) == pytest.approx(0.8)


def test_demand_is_never_negative():
    assert SimulatedDemand(0.75, -2.0).at(65, 0.1) == 0


def test_revenue_stops_at_a_full_course(response):
    assert revenue(BASE_PRICE, 1.2, response) == BASE_PRICE


def test_busier_forecasts_get_higher_prices():
    prices = best_price(DAYS, SimulatedDemand(0.75))
    assert (np.diff(prices) >= 0).all()
    assert prices[0] < BASE_PRICE < prices[-1]
    assert np.isin(prices, PRICES).all()


def test_average_day_keeps_the_base_price_at_elasticity_minus_one(response):
    assert best_price(0.75, response) == BASE_PRICE


def test_pricing_each_day_with_known_demand_beats_any_single_price(response):
    single = best_single_price(DAYS, response)
    assert revenue(best_price(DAYS, response), DAYS, response).sum() >= revenue(single, DAYS, response).sum()
    assert all(revenue(single, DAYS, response).sum() >= revenue(p, DAYS, response).sum() for p in PRICES)
