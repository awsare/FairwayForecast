# Fairway Forecast

Fairway Forecast predicts how crowded a golf course will be tomorrow, then sets the day's price from that prediction.

**[Open the live app](https://fairwayforecast-4qex.onrender.com/pricing)** (it may take a minute to wake up)

<a href="https://fairwayforecast-4qex.onrender.com/pricing">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/pricing-dark.png">
    <img src="docs/images/pricing-light.png" alt="The pricing page on Thursday 4 May 2023: a suggested price of $60, above a calendar of the year where green days earned more than a fixed $50 and red days earned less.">
  </picture>
</a>

In simulation, pricing from the forecast earned **1.4% more than the best single price** over 2023, and 2.0% more than charging $50 every day.

The data is synthetic and has no prices, so how golfers react to price is assumed. The revenue figures show how the system behaves, not what a real course would earn.

## Results

### Forecasting

Gradient boosting had 45% less error than assuming each day will be like the same day last week.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/model-error-dark.svg">
  <img src="docs/images/model-error-light.svg" alt="Bar chart of forecast error, lower is better. Same day last week 0.195, ridge regression 0.121, gradient boosting 0.107.">
</picture>

Crowdedness runs from 0 (empty) to 1 (full). The models were retrained every month and scored on the same 1,344 days.

The final model was then tested on 2023, a year kept out of training and tuning. Its forecasts were within 10 percentage points on 79% of days. The biggest misses were private events, which the model isn't told about.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/forecast-2023-dark.svg">
  <img src="docs/images/forecast-2023-light.svg" alt="Scatter plot of forecast against actual crowdedness, one dot for each day of 2023. Most dots sit close to the perfect forecast line. Four private events sit far below it.">
</picture>

Retraining every month during 2023 [did not measurably help](docs/REPLAY.md).

### Pricing

The gain depends on busy days being less sensitive to price than quiet ones. If a price rise loses the same *share* of golfers every day, the gain disappears.

The app shows this as a grey calendar. The best price comes out at $50 on every day, so no day earns more or less than the usual $50. That is 0.3% worse than the best single price, $52.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/assumptions-dark.png">
  <img src="docs/images/assumptions-light.png" alt="The pricing page with the assumptions panel open and set to Share. Every day in the calendar is grey, meaning no gain or loss against $50.">
</picture>

You can change these assumptions in the app. [PRICING.md](docs/PRICING.md) has the full method and results.

## How it works

```mermaid
flowchart LR
    data[Daily data<br>2014 to 2022] --> features[Clean and<br>build features]
    features --> backtest[Backtest month<br>by month]
    backtest --> registry[Model registry<br>MLflow]
    registry -->|if no worse| api[Forecast API<br>FastAPI]
    features --> replay[Forecast each<br>day of 2023]
    replay --> page[Pricing page]
```

- **Only what is known the evening before.** The model sees past crowdedness, the calendar and the weather forecast. It never sees the day's actual weather, and tests check that later data can't leak in.
- **A new model has to earn its place.** It replaces the one in production only if its backtest error is at least as low.
- **Every push to main is tested.** GitHub Actions runs the tests, builds the Docker image and requests a forecast from it.

Built with Python, scikit-learn, pandas, MLflow, FastAPI, Docker and uv.

## What it can't do

- **It misses what nobody tells it.** On 1 September a private event left the course 21% full, against a forecast of 81%. The day was priced at $54 and its simulated revenue fell 20.9% below the $50 price.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/private-event-dark.png">
    <img src="docs/images/private-event-light.png" alt="The pricing page on Friday 1 September 2023: price $54, forecast demand 81%, actual demand 21% because of a private event, simulated revenue 20.9% below $50.">
  </picture>

- **It can't say what golfers would really pay.** That needs a trial at a real course, such as changing the price on randomly chosen days.
- **It has only seen one synthetic course.** The data starts from the [Golf Play Dataset Extended](https://www.kaggle.com/datasets/samybaladram/golf-play-extended) on Kaggle, expanded to ten years by a script that Claude wrote.

## How it started

This is a rebuild of a 2026 course project I did at Worcester Polytechnic Institute. I started again to make the test closer to how a real course would use it.

| | Course project | Now |
| --- | --- | --- |
| **Data** | 3 clean years | 10 years, with gaps, unit errors and a closure to handle |
| **Weather** | The day's actual weather | The forecast from the day before |
| **Testing** | One 80/20 split | Four years of monthly retraining, then a separate test year |
| **Pricing compared with** | A fixed price | A fixed price and the best single price |
| **Result** | A written report | A live app and API, with automated tests |

The headline numbers are lower now, because the simulation is more realistic. The course project reported an R² of 0.90 and a 6.7% simulated revenue gain, against 0.66 and 2.0% over a fixed price here. The data and price assumptions are different, so the two can't be compared directly, but the new test is harder.

## Run it

With Docker, which trains the model as it builds:

```bash
docker build -t fairwayforecast .
docker run --rm -p 8000:8000 fairwayforecast
```

Then open <http://localhost:8000/pricing>, or ask for a forecast:

```bash
curl -X POST http://localhost:8000/forecast \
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
{"date": "2024-01-01", "predicted_crowdedness": 0.818, "holiday_eve": true, "long_weekend": true, "bridge_day": false}
```

To work on the code, use [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
uv run fastapi dev src/fairwayforecast/api/main.py
```

The pricing page works straight away. Forecasts need a trained model first, and [API.md](docs/API.md) has the steps.
