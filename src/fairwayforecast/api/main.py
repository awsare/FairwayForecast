from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse

from fairwayforecast.api import pricing
from fairwayforecast.api.forecast import get_history, get_model, get_model_version, request_features
from fairwayforecast.api.schemas import (ForecastRequest, ForecastResponse, PastDay, PriceAssumptions, PriceResponse,
                                         Strategy)

app = FastAPI(
    title="FairwayForecast",
    description="Forecasts how crowded a golf course will be on a given day, "
                "as a share of capacity from 0 to 1.",
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health(model_version: Annotated[str | None, Depends(get_model_version)]):
    """Whether the service is up, and which model version it serves."""
    return {"status": "ok", "model_version": model_version}


@app.post("/forecast")
def forecast(request: ForecastRequest,
             history: Annotated[object, Depends(get_history)],
             model: Annotated[object, Depends(get_model)]) -> ForecastResponse:
    try:
        row = request_features(request, history)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    prediction = model.predict(row[model.feature_names_in_].astype(float))[0]
    flags = row.iloc[0]
    return ForecastResponse(date=request.date,
                            predicted_crowdedness=min(max(float(prediction), 0.0), 1.0),
                            holiday_eve=bool(flags['holiday_eve']),
                            long_weekend=bool(flags['long_weekend']),
                            bridge_day=bool(flags['bridge_day']))


@app.get("/pricing", include_in_schema=False)
def pricing_page():
    return FileResponse(pricing.PAGE)


@app.get("/pricing/days")
def pricing_days() -> list[PastDay]:
    """The days of 2023: the forecast, the demand that turned up, and the request behind the forecast."""
    return pricing.past_days()


@app.get("/pricing/compare")
def pricing_compare(assumptions: Annotated[PriceAssumptions, Query()]) -> list[Strategy]:
    """What each pricing strategy would have earned over 2023, under a simulated price response."""
    return pricing.compare(assumptions)


@app.post("/price")
def price(request: ForecastRequest,
          assumptions: Annotated[PriceAssumptions, Query()],
          history: Annotated[object, Depends(get_history)],
          model: Annotated[object, Depends(get_model)]) -> PriceResponse:
    """Forecast a day and suggest its price, under a simulated price response."""
    predicted = forecast(request, history, model).predicted_crowdedness
    return pricing.suggest_price(request.date, predicted, assumptions)
