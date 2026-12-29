from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from fairwayforecast.api.forecast import get_history, get_model, get_model_version, request_features
from fairwayforecast.api.schemas import ForecastRequest, ForecastResponse

app = FastAPI(
    title="FairwayForecast",
    description="Forecasts how crowded a golf course will be on a given day, "
                "as a share of capacity from 0 to 1.",
    version="0.1.0",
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
