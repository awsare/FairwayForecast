# Drift: 2023 against 2014 to 2022

Full report: [drift_2023.html](drift_2023.html) (download it and open it in a browser).

```bash
uv run python scripts/drift.py
```

## What it shows

- **Demand is higher than the long-run level.** 10 of 24 columns drifted: `Crowdedness`, the six lag and rolling columns built from it, the model's prediction, and the two forecast temperature columns. Mean crowdedness was 0.76 in 2023, and the course was full on 10% of days.
- **It is not new in 2023.** Yearly means were 0.61 to 0.73 up to 2019, then 0.78 (2020), 0.81 (2021) and 0.71 (2022). The reference pools all of these.
- **The calendar and the other weather inputs did not drift.**
- **Forecast temperature barely counts.** It scores 0.104 against a threshold of 0.1, and it was also flagged when 2022 was compared with the years before it.

## Month by month

Each month of 2023 against the same month of earlier years, so the season cannot cause drift. The same was done for 2022 to show what an ordinary year looks like.

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Columns drifted, 2023 | 3 | 4 | 9 | 8 | 9 | 9 | 6 | 4 | 3 | 8 | 4 | 4 |
| Columns drifted, 2022 | 9 | 2 | 3 | 4 | 5 | 3 | 1 | 3 | 2 | 8 | 5 | 3 |

`Crowdedness` itself drifted in March to June and October 2023, against January and October in 2022. Treat single months with caution: each has only about 30 days, and neighbouring days are alike, so the tests flag differences too readily.

## Reading it

Drift means a distribution changed, not that the forecasts got worse. This report does not measure forecast error.

## Method

- Columns are the model's features (the four outlook columns shown as one), `Crowdedness` and `prediction`. Closed and missing days are left out.
- Predictions come from gradient boosting retrained monthly, so each is for days the model had not seen. They start in 2019, so `prediction` is compared with 2019 to 2022 only.
- Tests and thresholds are Evidently's defaults, which differ between the yearly and monthly comparisons because of their sizes.
- Only the yearly report is saved as HTML. `drift.py` prints the monthly and 2022 results.
