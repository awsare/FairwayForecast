"""Request and response bodies for the API."""
import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field

from fairwayforecast.features import OUTLOOKS
from fairwayforecast.schema import CLEAN_RANGES


def _bounded(column):
    low, high = CLEAN_RANGES[column]
    return Field(ge=low, le=high)


class ForecastRequest(BaseModel):
    """The day to forecast, its weather forecast, and the calendar right after it."""
    date: dt.date
    holiday: bool
    event: bool
    fcst_temperature: float = _bounded('Fcst_Temperature')  # Celsius
    fcst_humidity: float = _bounded('Fcst_Humidity')
    fcst_windy: bool
    fcst_outlook: Literal[tuple(OUTLOOKS)]
    # is the day after date, and the one after that, a holiday? two days settle every calendar flag
    next_days_holiday: list[bool] = Field(min_length=2, max_length=2)


class ForecastResponse(BaseModel):
    date: dt.date
    predicted_crowdedness: float = Field(ge=0, le=1)
    holiday_eve: bool
    long_weekend: bool
    bridge_day: bool
