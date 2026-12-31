"""Set a daily price from the demand forecast.

SIMULATED: the data has no prices, so how golfers react to price cannot be learned
from it. Every number in this file is an assumption, and so is any revenue computed
with it. Demand is in the same units as Crowdedness, where 1 is a full course.
"""
from dataclasses import dataclass

import numpy as np

BASE_PRICE = 50  # dollars; the price at which the course saw the demand in the data
PRICES = np.arange(35, 66)  # whole dollars, 30% either side of the base price
CAPACITY = 1.0


@dataclass(frozen=True)
class SimulatedDemand:
    """An assumed straight-line response to price.

    elasticity: percent change in demand per percent change in price, at the base price on an average day.
    average_demand: demand on that average day.
    same_every_day: False means a dollar more loses the same number of golfers every day, so busy
    days lose a smaller share. True means it loses the same share of golfers every day.
    """
    average_demand: float
    elasticity: float = -1.0
    same_every_day: bool = False

    def at(self, price, base_demand):
        """Demand at price, on a day that would see base_demand at the base price. Can exceed capacity."""
        base_demand = np.asarray(base_demand, dtype=float)
        scale = base_demand if self.same_every_day else self.average_demand
        change = np.asarray(price) / BASE_PRICE - 1
        return np.maximum(base_demand + self.elasticity * scale * change, 0)


def revenue(price, base_demand, response):
    """Dollars per place on the course for the day: a full course at $50 earns 50."""
    return price * np.minimum(response.at(price, base_demand), CAPACITY)


def best_price(base_demand, response, prices=PRICES):
    """The price in prices that earns the most on each day. Pass forecasts to price days ahead."""
    base_demand = np.atleast_1d(np.asarray(base_demand, dtype=float))
    return prices[revenue(prices[:, None], base_demand, response).argmax(axis=0)]


def best_single_price(base_demand, response, prices=PRICES):
    """The one price that earns the most over all the days together."""
    return prices[revenue(prices[:, None], np.asarray(base_demand), response).sum(axis=1).argmax()]
