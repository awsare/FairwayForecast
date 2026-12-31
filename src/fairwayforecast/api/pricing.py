"""Pricing endpoints: the page at /pricing, and the numbers it shows. The price response is simulated."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fairwayforecast.api.forecast import get_history
from fairwayforecast.api.schemas import ForecastRequest, PastDay, PricedOption, PriceResponse, Strategy
from fairwayforecast.models import TARGET
from fairwayforecast.pricing import (CAPACITY, SimulatedDemand, best_price, compare_strategies, price_options,
                                     revenue)
from fairwayforecast.replay import NEW_YEAR_2024, daily_request

HERE = Path(__file__).parent
PAGE = HERE / 'static' / 'pricing.html'
DAYS = HERE / 'data' / 'days_2023.csv'  # written by scripts/pricing.py; the image has no truth file


@lru_cache
def get_days():
    """Forecast and demand for each day of 2023."""
    return pd.read_csv(DAYS, parse_dates=['Date'])


@lru_cache
def get_average_demand():
    """Mean crowdedness before 2023: the average day the elasticity refers to."""
    history = get_history()
    return float(history.loc[history['Date'] < get_days()['Date'].min(), TARGET].mean())


@lru_cache
def past_days():
    """Each day of 2023, with the request that asks the API for its forecast."""
    history = get_history()
    return [PastDay(forecast=day.pred, demand=day.demand, private_event=day.private_event,
                    request=ForecastRequest(**vars(daily_request(history, day.Date, NEW_YEAR_2024))))
            for day in get_days().itertuples()]


def _setup(assumptions):
    response = SimulatedDemand(get_average_demand(), assumptions.elasticity, assumptions.same_every_day,
                               assumptions.base_price)
    return response, price_options(assumptions.base_price, assumptions.spread)


def compare(assumptions):
    """Every strategy over 2023."""
    response, options = _setup(assumptions)
    days = get_days()
    prices, earned = compare_strategies(days, response, options)
    filled = {name: np.minimum(response.at(p, days['demand']), CAPACITY) for name, p in prices.items()}
    return [Strategy(name=name, gain_over_fixed=earned[name].sum() / earned['fixed'].sum() - 1,
                     price=prices[name].tolist(), revenue=earned[name].round(4).tolist(),
                     crowdedness=filled[name].round(4).tolist())
            for name in prices]


def suggest_price(date, predicted, assumptions):
    """The price for one forecast day."""
    response, options = _setup(assumptions)
    price = int(best_price(predicted, response, options)[0])
    return PriceResponse(date=date, predicted_crowdedness=predicted, price=price,
                         expected_crowdedness=min(float(response.at(price, predicted)), CAPACITY),
                         options=[PricedOption(price=p, expected_revenue=r)
                                  for p, r in zip(options, revenue(options, predicted, response))])
