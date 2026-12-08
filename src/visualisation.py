"""Graphiques Matplotlib pour les trois questions Airbnb.

Les fonctions retournent une Figure ; le notebook décide de l'affichage.
Les effectifs utilisent tous les logements, les prix seulement les prix valides.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOM_ORDER = ['Entire home/apt', 'Private room', 'Shared room', 'Hotel room']
HOST_ORDER = ['Single-listing host', 'Multi-listing host']


def plot_district_distribution(summary):
    """Q1 : effectifs par district, ventilés par type de logement."""
    table = summary.pivot(index='neighbourhood_group', columns='room_type', values='listing_count').fillna(0)
    table = table.reindex(columns=ROOM_ORDER, fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    table.plot.barh(stacked=True, ax=ax)
    ax.set(title='Airbnb supply by district and accommodation type', xlabel='Number of listings', ylabel='District')
    ax.legend(title='Room type', loc='lower right')
    return fig


def plot_district_prices(summary, min_priced=10):
    """Q1 : médianes par district/type ; groupes trop petits masqués."""
    table = summary.pivot(index='neighbourhood_group', columns='room_type', values='median_price').reindex(columns=ROOM_ORDER)
    counts = summary.pivot(index='neighbourhood_group', columns='room_type', values='priced_count').reindex_like(table)
    table = table.where(counts.ge(min_priced))
    fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')
    im = ax.imshow(np.ma.masked_invalid(table.to_numpy(dtype=float)), aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=20, ha='right')
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set(title=f'Median listing price by district and room type (n ≥ {min_priced})', xlabel='Room type', ylabel='District')
    for i in range(len(table.index)):
        for j in range(len(table.columns)):
            value = table.iloc[i, j]
            if np.isfinite(value):
                color = 'white' if im.norm(value) < .55 else 'black'
                ax.text(j, i, f'{value:.0f}', ha='center', va='center', color=color)
            else:
                ax.text(j, i, '—', ha='center', va='center')
    fig.colorbar(im, ax=ax, label='Median price (dataset currency)')
    return fig


def plot_host_prices(listings, exclude_outliers=False):
    """Q2 : distributions de prix selon le type d'hôte, échelle logarithmique."""
    df = listings.loc[listings['price'].gt(0) & np.isfinite(listings['price'])]
    if exclude_outliers:
        df = df.loc[~df['is_price_outlier']]
    groups = [df.loc[df['host_type'].eq(h), 'price'].dropna() for h in HOST_ORDER]
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.boxplot(groups, showfliers=True)
    ax.set_xticks([1, 2], [f'{h}\n(n={len(g):,})' for h, g in zip(HOST_ORDER, groups)])
    ax.set_yscale('log')
    ax.set(title='Listing prices by host type', ylabel='Price (dataset currency, log scale)')
    return fig


def plot_comparable_host_gaps(summary):
    """Q2 : écart relatif des prix médians dans les groupes comparables."""
    df = summary.sort_values('median_gap_pct')
    fig, ax = plt.subplots(figsize=(10, max(4, .35 * len(df))), layout='constrained')
    labels = df['neighbourhood_group'].astype(str) + ' / ' + df['room_type'].astype(str)
    ax.barh(labels, df['median_gap_pct'])
    ax.axvline(0, color='black', linewidth=1)
    ax.set(title='Multi-listing versus single-listing host median prices', xlabel='Median price gap (%) — positive = multi-listing higher', ylabel='District / room type')
    return fig


def plot_review_relationship(listings, exclude_outliers=False):
    """Q3 : densité des paires prix/avis, zéros conservés via log1p."""
    df = listings.loc[listings['price'].gt(0) & np.isfinite(listings['price']) & listings['number_of_reviews_ltm'].ge(0) & np.isfinite(listings['number_of_reviews_ltm'])]
    if exclude_outliers:
        df = df.loc[~df['is_price_outlier']]
    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    im = ax.hexbin(np.log1p(df['number_of_reviews_ltm']), np.log10(df['price']), gridsize=35, mincnt=1, bins='log')
    ax.set(title=f'Listing price and recent review count (n={len(df):,})', xlabel='log(1 + reviews in last 12 months)', ylabel='log10(price in dataset currency)')
    fig.colorbar(im, ax=ax, label='Listings per hexagon (log colour scale)')
    return fig


def plot_review_bands(summary):
    """Q3 : prix médian et intervalle interquartile par classe d'avis."""
    df = summary.loc[summary['review_band'].notna() & summary['median_price'].notna()]
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    x = np.arange(len(df))
    ax.errorbar(x, df['median_price'], yerr=[df['median_price']-df['q1_price'], df['q3_price']-df['median_price']], fmt='o', capsize=5)
    ax.set_xticks(x, [f'{b}\n(n={n:,})' for b, n in zip(df['review_band'], df['priced_count'])])
    ax.set(title='Median price by recent review count (interquartile range)', xlabel='Reviews in last 12 months', ylabel='Price (dataset currency)')
    return fig


def plot_all(listings, results, exclude_outliers=False):
    """Construit les six figures ; results provient de analyse_all()."""
    return {
        'q1_distribution': plot_district_distribution(results['district_room']),
        'q1_prices': plot_district_prices(results['district_room']),
        'q2_host_prices': plot_host_prices(listings, exclude_outliers),
        'q2_comparable_gaps': plot_comparable_host_gaps(results['host_comparable']),
        'q3_relationship': plot_review_relationship(listings, exclude_outliers),
        'q3_review_bands': plot_review_bands(results['review_bands']),
    }


def save_figures(figures, output_dir='figures'):
    """Exporte les figures en PNG haute résolution."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(folder / f'{name}.png', dpi=180, bbox_inches='tight')
