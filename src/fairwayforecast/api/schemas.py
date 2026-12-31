"""Request and response bodies for the API."""
import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field

from fairwayforecast.features import OUTLOOKS
from fairwayforecast.pricing import BASE_PRICE, SPREAD
from fairwayforecast.schema import CLEAN_RANGES


EXAMPLE_REQUEST = {
    'date': '2024-01-01', 'holiday': True, 'event': False,
    'fcst_temperature': 8, 'fcst_humidity': 60, 'fcst_windy': False, 'fcst_outlook': 'sunny',
    'next_days_holiday': [False, False],
}


def _bounded(column, description):
    low, high = CLEAN_RANGES[column]
    return Field(ge=low, le=high, description=description)


class ForecastRequest(BaseModel):
    """The day to forecast, its weather forecast, and the calendar right after it."""
    model_config = {'json_schema_extra': {'examples': [EXAMPLE_REQUEST]}}

    date: dt.date = Field(description='Day to forecast, up to the day after the history ends')
    holiday: bool = Field(description='Is date a holiday?')
    event: bool = Field(description='Is there an event on date?')
    fcst_temperature: float = _bounded('Fcst_Temperature', 'Forecast temperature in Celsius')
    fcst_humidity: float = _bounded('Fcst_Humidity', 'Forecast relative humidity in percent')
    fcst_windy: bool = Field(description='Is wind forecast?')
    fcst_outlook: Literal[tuple(OUTLOOKS)] = Field(description='Forecast sky condition')
    # two days settle every calendar flag
    next_days_holiday: list[bool] = Field(
        min_length=2, max_length=2,
        description='Are the day after date, and the one after that, holidays?')


class ForecastResponse(BaseModel):
    date: dt.date
    predicted_crowdedness: float = Field(ge=0, le=1)
    holiday_eve: bool
    long_weekend: bool
    bridge_day: bool


class PriceAssumptions(BaseModel):
    """The simulated price response and the prices allowed. None of it is learned from data."""
    elasticity: float = Field(-1.0, ge=-3, le=-0.1, description='Percent change in demand per percent change in '
                              'price, at the base price on an average day')
    same_every_day: bool = Field(False, description='False: a dollar more loses the same number of golfers every '
                                 'day. True: the same share of golfers every day')
    base_price: int = Field(BASE_PRICE, ge=20, le=200, description='Price at which the course saw the demand in the data')
    spread: float = Field(SPREAD, ge=0.05, le=0.5, description='How far prices may move from base_price, as a share of it')


class PricedOption(BaseModel):
    price: int
    expected_revenue: float = Field(description='Dollars per place on the course')


class PriceResponse(BaseModel):
    date: dt.date
    predicted_crowdedness: float = Field(ge=0, le=1, description='At the base price')
    price: int = Field(description='The allowed price expected to earn the most, if golfers respond as assumed')
    expected_crowdedness: float = Field(ge=0, le=1, description='At the suggested price')
    options: list[PricedOption] = Field(description='Every allowed price')


class PastDay(BaseModel):
    """A day of 2023: what was forecast the evening before, and the demand that turned up."""
    forecast: float
    demand: float = Field(description='At the base price. Above 1 when the course was full and turned golfers away')
    private_event: bool = Field(description='Closed to most golfers, which the forecast could not know')
    request: ForecastRequest


class Strategy(BaseModel):
    """A way of setting prices over 2023. Lists have one value per day; revenue is per place on the course."""
    name: Literal['fixed', 'best_single', 'forecast', 'perfect']
    gain_over_fixed: float = Field(description='Share of extra revenue compared with the fixed price')
    price: list[int]
    revenue: list[float]
    crowdedness: list[float]
