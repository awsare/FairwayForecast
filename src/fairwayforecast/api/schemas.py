"""Request and response bodies for the API."""
import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field

from fairwayforecast.features import OUTLOOKS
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
