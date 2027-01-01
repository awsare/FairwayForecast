"""Draw the README's charts, in a light and a dark version each.

Model scores come from a walk-forward run like scripts/backtest.py, but only on days
every model can forecast, so the comparison is fair. The 2023 chart uses the replay's
frozen run. Run prepare.py and replay.py first. Nothing is logged or registered.

Usage: python scripts/readme_charts.py
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from fairwayforecast.api.pricing import DAYS
from fairwayforecast.models import MODELS, TARGET, drop_na_rows_for, fit_and_predict
from fairwayforecast.paths import PROCESSED, ROOT

IMAGES = ROOT / 'docs' / 'images'
# The app's colours. Red and green mean revenue there, so these charts only use ink and grey.
THEMES = {'light': {'ground': '#ffffff', 'ink': '#111111', 'soft': '#666666', 'mark': '#8f8f8f', 'line': '#dddddd'},
          'dark': {'ground': '#141414', 'ink': '#f2f2f2', 'soft': '#a3a3a3', 'mark': '#777777', 'line': '#333333'}}
LABELS = {'Naive weekly': 'Same day last week', 'Ridge': 'Ridge regression', 'Gradient boosting': 'Gradient boosting'}
plt.rcParams.update({'font.family': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 14,
                     'svg.hashsalt': 'readme'})  # a fixed salt, so an unchanged chart is an unchanged file


def model_scores():
    """Walk-forward RMSE over 2019 to 2022 for each model, on the days they can all forecast."""
    df = pd.read_csv(PROCESSED / 'train_cleaned_features.csv', parse_dates=['Date'])
    month_of = df['Date'].dt.to_period('M')
    preds = []
    for month in pd.period_range('2019-01', '2022-12', freq='M'):
        train, test = df[df['Date'] < month.start_time], df[month_of == month]
        if all(len(drop_na_rows_for(name, test)) for name in MODELS):
            preds.append(pd.DataFrame({name: fit_and_predict(name, train, test) for name in MODELS}))
    shared = pd.concat(preds).join(df[TARGET]).dropna()
    print('days scored:', len(shared))
    return {name: root_mean_squared_error(shared[TARGET], shared[name]) for name in MODELS}


def start(theme, height):
    fig, ax = plt.subplots(figsize=(12, height), facecolor=theme['ground'], layout='constrained')
    fig.get_layout_engine().set(w_pad=.25, h_pad=.25)
    ax.set_facecolor(theme['ground'])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=theme['soft'])
    return fig, ax


def save(fig, name):
    fig.savefig(IMAGES / f'{name}.svg', metadata={'Date': None})
    plt.close(fig)


def draw_scores(scores, mode, theme):
    fig, ax = start(theme, 2.6)
    best = min(scores, key=scores.get)
    for y, (name, rmse) in enumerate(scores.items()):
        ax.barh(y, rmse, height=.55, color=theme['ink' if name == best else 'mark'])
        ax.text(rmse + .002, y, f'{rmse:.3f}', va='center', color=theme['ink'], weight='bold')
    ax.set_yticks(range(len(scores)), [LABELS[name] for name in scores], color=theme['ink'])
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title('Typical forecast error (RMSE), 2019 to 2022', loc='left', color=theme['ink'], weight='bold', pad=14)
    save(fig, f'model-error-{mode}')


def draw_2023(days, mode, theme):
    """One dot a day: on the line the forecast was right, above it the course was busier than forecast."""
    fig, ax = start(theme, 7.5)
    private = days['private_event']
    ax.plot([0, 1], [0, 1], color=theme['mark'], lw=1.5, zorder=1)
    ax.scatter(days['pred'][~private], days['actual'][~private], s=70, color=theme['ink'], alpha=.45, lw=0, clip_on=False)
    ax.scatter(days['pred'][private], days['actual'][private], s=110, facecolor='none', edgecolor=theme['ink'], lw=2)
    ax.text(days['pred'][private].max() + .025, days['actual'][private].max(), 'Private events', va='center',
            color=theme['ink'], size=17, weight='bold')
    ax.text(.15, .1, 'Perfect forecast', color=theme['soft'], size=17)
    ticks = [0, .25, .5, .75, 1]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(ticks, [f'{t:.0%}' for t in ticks], size=16)
    ax.tick_params(pad=10)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.grid(color=theme['line'], lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel('Forecast crowdedness', color=theme['ink'], size=17, labelpad=10)
    ax.set_ylabel('Actual crowdedness', color=theme['ink'], size=17, labelpad=10)
    ax.set_title('Each dot is a day in 2023', loc='left', color=theme['ink'], size=18, weight='bold', pad=18)
    save(fig, f'forecast-2023-{mode}')


IMAGES.mkdir(parents=True, exist_ok=True)
scores = model_scores()
print({name: round(rmse, 4) for name, rmse in scores.items()})
days = pd.read_csv(PROCESSED / 'replay_2023.csv', parse_dates=['Date']).query("run == 'frozen'")
days = days.merge(pd.read_csv(DAYS, parse_dates=['Date'])[['Date', 'private_event']], on='Date', validate='one_to_one')
print(f"2023 forecasts within 10 points: {(days['error'].abs() <= .1).mean():.0%}")
for mode, theme in THEMES.items():
    draw_scores(scores, mode, theme)
    draw_2023(days, mode, theme)
