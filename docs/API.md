# Forecast API

Predicts how crowded the course will be on one day, from 0 (empty) to 1 (full).

The code is in [src/fairwayforecast/api/](../src/fairwayforecast/api/).

## Run with Docker

The image trains and promotes its own model while it builds, so it needs none of the setup below.

```bash
docker build -t fairwayforecast .
docker run --rm -p 8000:8000 fairwayforecast
```

## Start the server

Run everything from the project root.

```bash
uv sync
uv run fastapi dev src/fairwayforecast/api/main.py
```

The server runs at `http://127.0.0.1:8000`. Interactive docs, where you can send requests from the browser, are at `http://127.0.0.1:8000/docs`.

`/forecast` needs a model in the MLflow registry with the `production` alias. If you don't have one yet:

1. Run notebooks `01_clean.ipynb` and `03_features.ipynb` to build the training features.
2. Run these scripts:

```bash
uv run python scripts/backtest.py
uv run python scripts/register.py
uv run python scripts/promote.py
```

The server loads the model on the first forecast request. Restart it after promoting a new version.

## GET /

Redirects to the interactive docs at `/docs`.

## GET /health

Checks that the server is up and reports the production model's registry version (`null` if none is registered). It does not check that the model loads.

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok", "model_version": "1"}
```

## POST /forecast

### Request fields

| Field | Type | Meaning |
| --- | --- | --- |
| `date` | `YYYY-MM-DD` | The day to forecast, from 2014-01-29 to 2024-01-01. |
| `holiday` | true/false | Is that day a holiday? |
| `event` | true/false | Is there an event at the course that day? |
| `fcst_temperature` | number, -40 to 50 | Forecast temperature in °C. |
| `fcst_humidity` | number, 0 to 100 | Forecast humidity in percent. |
| `fcst_windy` | true/false | Is it forecast to be windy? |
| `fcst_outlook` | `sunny`, `overcast`, `rainy` or `snow` | Forecast weather. |
| `next_days_holiday` | list of exactly 2 true/false | Is the day after `date` a holiday? And the day after that? |

`next_days_holiday` is required even for past dates. It decides whether `date` is a holiday eve, part of a long weekend or a bridge day. Weekends are worked out from the dates, so `holiday` only needs to be true for holidays.

The server takes past crowdedness from the data in `data/raw/`, using only days before `date`.

### Response fields

| Field | Meaning |
| --- | --- |
| `date` | The day that was forecast. |
| `predicted_crowdedness` | The forecast, from 0 to 1. |
| `holiday_eve` | The next day is a holiday. |
| `long_weekend` | `date` is part of 3 or more days off in a row. |
| `bridge_day` | `date` is a single workday between two days off. |

## Examples

### A holiday at the start of a long weekend

New Year's Day 2024 is a Monday, and here January 2 is also a holiday.

```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H 'Content-Type: application/json' \
  -d '{
    "date": "2024-01-01",
    "holiday": true,
    "event": false,
    "fcst_temperature": 3,
    "fcst_humidity": 55,
    "fcst_windy": false,
    "fcst_outlook": "sunny",
    "next_days_holiday": [true, false]
  }'
```

```json
{"date": "2024-01-01", "predicted_crowdedness": 0.807, "holiday_eve": true, "long_weekend": true, "bridge_day": false}
```

### A rainy weekday, from Python

```python
import httpx

request = {
    'date': '2023-06-14',
    'holiday': False,
    'event': False,
    'fcst_temperature': 22,
    'fcst_humidity': 80,
    'fcst_windy': True,
    'fcst_outlook': 'rainy',
    'next_days_holiday': [False, False],
}

response = httpx.post('http://127.0.0.1:8000/forecast', json=request)
response.raise_for_status()
print(response.json())
```

```text
{'date': '2023-06-14', 'predicted_crowdedness': 0.654, 'holiday_eve': False, 'long_weekend': False, 'bridge_day': False}
```

The `predicted_crowdedness` values in these examples are rounded, and will change when a new model is promoted.

## Pricing

How golfers react to price is **simulated**, because the data has no prices. See [PRICING.md](PRICING.md) for what is assumed.

| Endpoint | What it does |
| --- | --- |
| `GET /pricing` | An interactive page: a calendar of 2023, coloured by revenue gained or lost against a fixed price. Pick a day to see what set its price, or change the assumptions. |
| `GET /pricing/compare` | What each pricing strategy would have earned over 2023. |
| `GET /pricing/days` | Each day of 2023: its forecast, the demand that turned up, and the request behind the forecast. |
| `POST /price` | Forecasts a day and suggests its price. Takes the same body as `/forecast`, and needs a production model too. |

`/pricing/compare` and `/price` take these optional query parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `elasticity`, -3 to -0.1 | -1 | Percent change in demand per percent change in price, at the base price on an average day. |
| `same_every_day` | false | Does a dollar more lose the same share of golfers every day (true), or the same number (false)? |
| `base_price`, 20 to 200 | 50 | The price at which the course saw the demand in the data. |
| `spread`, 0.05 to 0.5 | 0.3 | How far prices may move from `base_price`, as a share of it. |

```bash
curl 'http://127.0.0.1:8000/pricing/compare?elasticity=-1.5&base_price=60'
```

The page's 2023 forecasts and demand are in [days_2023.csv](../src/fairwayforecast/api/data/days_2023.csv). `scripts/pricing.py` writes that file, so rerun it if the forecasts change.

## Errors

A bad request returns status 422, with the reason in `detail`.

A date outside the history:

```json
{"detail": "date must be from 2014-01-29 to 2024-01-01"}
```

A field that fails validation, here `"fcst_outlook": "foggy"` (shortened):

```json
{"detail": [{"loc": ["body", "fcst_outlook"], "msg": "Input should be 'sunny', 'overcast', 'rainy' or 'snow'"}]}
```
