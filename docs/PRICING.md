# Pricing Layer

Would setting each day's price from the forecast earn more than one fixed price? **In simulation, about 1.4% more than the best single price, but only if busy days are less price-sensitive than quiet ones.**

> **Simulated.** The data has no prices, so how golfers react to price is assumed, not learned. The $50 base price is also made up. These results show how the pricing rule behaves under those assumptions. They are not evidence of what a real course would earn.

```bash
uv run python scripts/pricing.py
```

To explore the results in a browser, start the [API](API.md) and open `/pricing`.

The script needs no setup beyond `uv sync`. The rule is in [src/fairwayforecast/pricing.py](../src/fairwayforecast/pricing.py).

## Assumptions

| Assumption | Value |
| --- | --- |
| Base price, at which the course saw the demand in the data | $50 |
| Allowed prices | $35 to $65, whole dollars |
| Elasticity at the base price on an average day | -1.0: a 10% higher price loses 10% of golfers |
| Shape of the response | Each extra dollar loses the same **number** of golfers every day, so a busy day loses a smaller share |
| Average day | Crowdedness 0.703, the 2014 to 2022 mean |

An elasticity of -1 makes $50 the best price for an average day. A gain therefore can't come just from $50 being a poor price to start with.

## Method

- Each day's price is the one that would earn the most if the forecast were exactly right: price times golfers, up to a full course.
- Forecasts are the frozen run of the [2023 replay](REPLAY.md): trained on 2014 to 2022, each made the evening before.
- Revenue is scored on the demand that turned up, which the pricing rule never sees. Crowdedness stops at 1, so demand comes from the [truth file](../data/eval/golf_demand_expanded_truth.csv), which also counts golfers a full course turned away. On the 4 private event days, observed crowdedness is used instead.

## Results

| 2023, 365 days | Mean price | Price range | Revenue per place per day | vs fixed $50 |
| --- | --- | --- | --- | --- |
| Fixed $50 | $50.00 | $50 | $38.13 | |
| Best single price | $54.00 | $54 | $38.37 | +0.6% |
| **Forecast pricing** | $51.85 | $35 to $61 | $38.90 | **+2.0%** |
| Perfect forecast | $52.41 | $35 to $65 | $39.19 | +2.8% |

- "Revenue per place" is the day's revenue divided by a full course's number of golfers. A full course at $50 earns $50.
- The best single price is picked with 2023 already known, which makes it a harder baseline than a real course could set.
- Forecast pricing beats fixed $50 by 2.0% (95% interval 1.4% to 2.7%) and the best single price by 1.4% (1.0% to 1.8%). The intervals resample whole weeks. They do not cover the assumptions being wrong, which is the larger uncertainty.
- It earned less than fixed $50 on 85 of the 365 days.

## If the assumptions are wrong

Gain from forecast pricing over the **best single price**:

| Elasticity | Same number of golfers lost (main) | Same share of golfers lost |
| --- | --- | --- |
| -0.5 | +0.1% | 0.0% |
| -0.8 | +1.3% | 0.0% |
| **-1.0** | **+1.4%** | -0.3% |
| -1.2 | +1.5% | -0.1% |
| -1.5 | +1.3% | +0.2% |
| -2.0 | +1.6% | +0.7% |

- **The shape matters more than the elasticity.** If a price rise loses the same share of golfers every day, quiet and busy days have the same best price until the course fills up. The forecast then has little to add, and pricing from it can do slightly worse than one good price.
- **Gains over fixed $50 can mislead.** At an elasticity of -0.5, forecast pricing earns 13% more than $50, but simply charging $65 every day earns nearly all of that.

## Next step for a real course

Ordinary price history would not settle this. Weekends cost more and are busier, and discounts tend to run on slow days, so price moves together with things that change demand anyway.

A small trial would do better. For example, change the price on some randomly chosen Tuesdays and compare bookings with the other Tuesdays. Repeating it on Saturdays would show whether busy days really are less price-sensitive.
