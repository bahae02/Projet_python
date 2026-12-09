"""Graphiques Matplotlib pour les trois questions Airbnb.

Les fonctions retournent une Figure ; le notebook décide de l'affichage.
Les effectifs utilisent tous les logements, les prix seulement les prix valides.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

ROOM_ORDER = ['Entire home/apt', 'Private room', 'Shared room', 'Hotel room']
HOST_ORDER = ['Single-listing host', 'Multi-listing host']


def plot_district_distribution(summary):
    """Q1 : effectifs par district et type, barres groupées."""
    table = summary.pivot(index='neighbourhood_group', columns='room_type', values='listing_count').reindex(columns=ROOM_ORDER).fillna(0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
        table.plot.bar(ax=ax, width=.8)
        ax.set(title='Listings by district and room type', xlabel='District', ylabel='Number of listings')
        ax.tick_params(axis='x', labelrotation=45)
        ax.legend(title='Room type')
    return fig


def plot_district_prices(summary, min_priced=10):
    """Q1 : prix médians par district et type, barres groupées."""
    df = summary.loc[summary['priced_count'].ge(min_priced)].copy()
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
        sns.barplot(data=df, x='neighbourhood_group', y='median_price', hue='room_type', hue_order=ROOM_ORDER, errorbar=None, ax=ax)
        ax.set(title=f'Median price by district and room type (n ≥ {min_priced})', xlabel='District', ylabel='Median price (dataset currency)')
        ax.tick_params(axis='x', labelrotation=45)
        ax.legend(title='Room type')
    return fig


def plot_all(listings, results, exclude_outliers=False, *, reviews=None, start_date='2025-09-01', end_date='2026-09-01'):
    """Construit uniquement les nouveaux graphiques."""
    figures = {
        'q1_district_grouped_counts': plot_district_distribution(results['district_room']),
        'q1_district_grouped_prices': plot_district_prices(results['district_room']),
        'q1_price_histogram': plot_price_histogram(listings, exclude_outliers),
        'q1_room_prices': plot_room_prices(listings, exclude_outliers),
        'q2_host_medians': plot_host_medians(listings, exclude_outliers),
        'q3_scatter': plot_review_scatter(listings, exclude_outliers),
    }
    if reviews is not None:
        figures['q3_monthly_reviews'] = plot_monthly_reviews(reviews, start_date, end_date)
    return figures


def _priced(listings, exclude_outliers=False):
    """Sélectionne les prix observés, positifs et finis."""
    df = listings.loc[listings['price'].gt(0) & np.isfinite(listings['price'])]
    if exclude_outliers:
        df = df.loc[~df['is_price_outlier']]
    return df


def plot_price_histogram(listings, exclude_outliers=False):
    """Q1 : distribution des prix ; axe logarithmique pour les extrêmes."""
    df = _priced(listings, exclude_outliers)
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
        sns.histplot(data=df, x='price', bins=30, log_scale=True, color='#4c72b0', ax=ax)
        ax.set(title=f'Listing price distribution (n={len(df):,})',
               xlabel='Price (dataset currency, log scale)', ylabel='Number of listings')
    return fig


def plot_room_prices(listings, exclude_outliers=False):
    """Q1 : prix médians par type de logement."""
    df = _priced(listings, exclude_outliers)
    summary = df.groupby('room_type', observed=True)['price'].median().reset_index()
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
        sns.barplot(data=summary, x='room_type', y='price', order=ROOM_ORDER,
                    errorbar=None, color='#4c72b0', ax=ax)
        ax.set(title='Median price by accommodation type', xlabel='', ylabel='Median price (dataset currency)')
        ax.tick_params(axis='x', labelrotation=15)
    return fig


def plot_host_medians(listings, exclude_outliers=False):
    """Q2 : comparaison directe des prix médians par type d’hôte."""
    df = _priced(listings, exclude_outliers)
    summary = df.groupby('host_type', observed=True)['price'].median().reset_index()
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
        sns.barplot(data=summary, x='host_type', y='price', order=HOST_ORDER,
                    errorbar=None, color='#4c72b0', ax=ax)
        ax.set(title='Median listing price by host type', xlabel='', ylabel='Median price (dataset currency)')
    return fig


def plot_review_scatter(listings, exclude_outliers=False):
    """Q3 : nuage de points prix/avis, ventilé par type d’hôte."""
    df = _priced(listings, exclude_outliers)
    df = df.loc[df['number_of_reviews_ltm'].ge(0) & np.isfinite(df['number_of_reviews_ltm']) & df['host_type'].notna()]
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        sns.scatterplot(data=df, x='number_of_reviews_ltm', y='price', hue='host_type',
                        hue_order=HOST_ORDER, alpha=.25, s=18, linewidth=0, ax=ax)
        ax.set_yscale('log')
        ax.set(title=f'Price and recent review activity (n={len(df):,})',
               xlabel='Reviews in last 12 months', ylabel='Price (dataset currency, log scale)')
        ax.legend(title='Host type')
    return fig


def plot_monthly_reviews(reviews, start_date='2025-09-01', end_date='2026-09-01'):
    """Contexte Q3 : nombre d’avis par mois, sur une période de mois complets.

    La borne de fin est exclue. Les mois sans avis sont conservés à zéro.
    Un avis ne représente ni une réservation ni un revenu.
    """
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start >= end or start != start.to_period('M').start_time or end != end.to_period('M').start_time:
        raise ValueError('Use ordered first-of-month boundaries')
    dates = pd.to_datetime(reviews['date'], errors='raise')
    if dates.isna().any():
        raise ValueError('Missing review dates')
    selected = dates.loc[dates.ge(start) & dates.lt(end)]
    months = pd.period_range(start, end - pd.Timedelta(days=1), freq='M')
    counts = selected.dt.to_period('M').value_counts().reindex(months, fill_value=0)
    assert counts.sum() == len(selected)
    with sns.axes_style('whitegrid'):
        fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
        ax.plot(months.astype(str), counts.to_numpy(), marker='o', color='#4c72b0')
        ax.set(title='Monthly review activity', xlabel='Month', ylabel='Number of reviews')
        ax.tick_params(axis='x', labelrotation=90)
    return fig


def save_figures(figures, output_dir='figures'):
    """Exporte les figures en PNG haute résolution."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(folder / f'{name}.png', dpi=180, bbox_inches='tight')


