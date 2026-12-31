"""Compare forecast-based pricing with fixed pricing on 2023, under a simulated price response.

The data has no prices, so the revenue here is a simulation, not evidence of what
golfers would pay. Each day's price is set from the forecast made the evening
before, by the model trained on 2014 to 2022. Revenue is then scored on the demand
that turned up, which the pricing rule never sees. Daily prices go to
data/processed/pricing_2023.csv.

Usage: python scripts/pricing.py
"""
import numpy as np
import pandas as pd

from fairwayforecast.api.forecast import get_history
from fairwayforecast.evaluate import difference_interval
from fairwayforecast.models import TARGET, load_params
from fairwayforecast.paths import EVAL, PROCESSED, ROOT
from fairwayforecast.pricing import BASE_PRICE, SimulatedDemand, best_price, best_single_price, revenue
from fairwayforecast.replay import MODEL, replay

LOG = PROCESSED / 'pricing_2023.csv'
NEW_YEAR_2024 = {pd.Timestamp('2024-01-01'): 1}  # known in advance, needed to forecast Dec 30 and 31
ELASTICITIES = [-0.5, -0.8, -1.0, -1.2, -1.5, -2.0]

history = get_history()
dates = history.loc[history['Date'].dt.year == 2023, 'Date']
days = replay(history, dates, retrain=False, holidays_after=NEW_YEAR_2024, params=load_params('best')[MODEL])

# Crowdedness stops at 1, so on full days the truth file says how many more wanted to play.
# On private event days the public could not have filled the course, so what was observed stands.
truth = pd.read_csv(EVAL / 'golf_demand_expanded_truth.csv', parse_dates=['Date'])
days = days.merge(truth[['Date', 'latent_demand', 'private_event']], on='Date', validate='one_to_one')
days['demand'] = days['latent_demand'].where(~days['private_event'], days['actual'])

average_demand = history.loc[history['Date'] < dates.iloc[0], TARGET].mean()


def compare(response):
    """Daily price and revenue for each strategy."""
    demand = days['demand'].to_numpy()
    prices = {'fixed': np.full(len(days), BASE_PRICE),
              'best_single': np.full(len(days), best_single_price(demand, response)),  # chosen in hindsight
              'forecast': best_price(days['pred'], response),
              'perfect': best_price(demand, response)}  # the ceiling: demand known in advance
    return (pd.DataFrame(prices, index=days.index),
            pd.DataFrame({name: revenue(p, demand, response) for name, p in prices.items()}, index=days.index))


def gain(earned, over):
    """Percent more revenue from forecast pricing than from another strategy, with a 95% interval."""
    diff = (earned['forecast'] - earned[over]).to_numpy()
    low, high = difference_interval(diff)
    return 100 * np.array([diff.mean(), low, high]) / earned[over].mean()


response = SimulatedDemand(average_demand)
prices, earned = compare(response)
print(f'SIMULATED price response: elasticity {response.elasticity} at ${BASE_PRICE} on an average day '
      f'(demand {average_demand:.3f})\n')
print(pd.DataFrame({'mean price': prices.mean(), 'lowest': prices.min(), 'highest': prices.max(),
                    'revenue per place per day': earned.mean(),
                    'vs fixed %': 100 * (earned.mean() / earned['fixed'].mean() - 1)}).round(2).to_string())
for over in ('fixed', 'best_single'):
    print('forecast vs {}: {:+.2f}% (95% interval {:+.2f}% to {:+.2f}%)'.format(over, *gain(earned, over)))
print('days the forecast price earned less than fixed:', int((earned['forecast'] < earned['fixed']).sum()))
print('days at $%d either way: %d' % (BASE_PRICE, (prices['forecast'] == BASE_PRICE).sum()))

rows = []
for same_every_day in (False, True):
    for elasticity in ELASTICITIES:
        p, e = compare(SimulatedDemand(average_demand, elasticity, same_every_day))
        rows.append({'loses the same': 'share' if same_every_day else 'golfers', 'elasticity': elasticity,
                     'best single price': p['best_single'].iloc[0], 'mean forecast price': p['forecast'].mean(),
                     'vs fixed %': gain(e, 'fixed')[0], 'vs best single %': gain(e, 'best_single')[0],
                     'low': gain(e, 'best_single')[1], 'high': gain(e, 'best_single')[2],
                     'perfect vs best single %': 100 * (e['perfect'].mean() / e['best_single'].mean() - 1)})
print('\nOther assumptions (interval is for vs best single)')
print(pd.DataFrame(rows).round(2).to_string(index=False))

log = days[['Date', 'pred', 'demand']].join(prices.add_prefix('price_')).join(earned.add_prefix('revenue_'))
log.to_csv(LOG, index=False)
print('\nlog:', LOG.relative_to(ROOT))
