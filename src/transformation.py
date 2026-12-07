    """Transformations réutilisables pour le projet Inside Airbnb (Barcelone).

Les fonctions travaillent sur des copies et conservent les prix manquants.
Une ligne de listings représente toujours un logement, pas un hôte.
"""

import pandas as pd


# ---------------------------------------------------------------------------
# 1. Variables dérivées au niveau du logement
# ---------------------------------------------------------------------------

def add_host_type(listings):
    """Distingue les hôtes selon leur nombre de logements dans la ville."""
    df = listings.copy()
    count = df['calculated_host_listings_count']
    host_type = pd.Series(pd.NA, index=df.index, dtype='string')
    host_type.loc[count.eq(1)] = 'Single-listing host'
    host_type.loc[count.gt(1)] = 'Multi-listing host'
    df['host_type'] = host_type.astype('category')
    return df


def add_review_activity(listings):
    """Indique si un logement a reçu au moins un avis dans les 12 derniers mois.

    Utilise le compteur fourni par Inside Airbnb, sans inventer de date de collecte.
    Un avis ne représente pas nécessairement une réservation.
    """
    df = listings.copy()
    count = df['number_of_reviews_ltm']
    activity = pd.Series(pd.NA, index=df.index, dtype='string')
    activity.loc[count.eq(0)] = 'No recent reviews'
    activity.loc[count.gt(0)] = 'Recent reviews'
    df['review_activity'] = activity.astype('category')
    return df


def prepare_listing_variables(listings):
    """Prépare les catégories et les indicateurs numériques utiles à l'analyse."""
    df = listings.copy()
    for col in ['room_type', 'neighbourhood_group', 'neighbourhood']:
        df[col] = df[col].astype('category')

    # Le taux de disponibilité n'est pas un taux d'occupation.
    df['availability_pct'] = (df['availability_365'] / 365 * 100).round(2)
    df['has_valid_price'] = df['price'].notna() & df['price'].gt(0)

    # Classes de séjour : conserver les valeurs manquantes.
    df['minimum_stay_type'] = pd.cut(
        df['minimum_nights'], bins=[0, 6, 29, float('inf')],
        labels=['1-6 nights', '7-29 nights', '30+ nights']
    )
    return df


# ---------------------------------------------------------------------------
# 2. Agrégation et intégration des avis
# ---------------------------------------------------------------------------

def aggregate_reviews(reviews, start_date, end_date):
    """Compte les avis par logement sur [start_date, end_date[.Les bornes sont explicites et les lignes identiques sont conservées.
    """
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start >= end:
        raise ValueError('start_date must be before end_date')
    dates = pd.to_datetime(reviews['date'], errors='raise')
    selected = reviews.loc[dates.ge(start) & dates.lt(end)]
    summary = selected.groupby('listing_id').size().rename('reviews_in_period').reset_index()
    assert summary['reviews_in_period'].sum() == len(selected)
    assert summary['listing_id'].is_unique
    return summary


def merge_review_activity(listings, reviews, start_date, end_date):
    """Ajoute les comptes d'avis agrégés sans multiplier les lignes de listings."""
    if listings['id'].isna().any() or not listings['id'].is_unique:
        raise ValueError('Listing IDs must be unique and nonmissing')
    if not reviews['listing_id'].isin(listings['id']).all():
        raise ValueError('Reviews contain unknown listing IDs')
    summary = aggregate_reviews(reviews, start_date, end_date)
    df = listings.merge(summary, left_on='id', right_on='listing_id',
                        how='left', validate='one_to_one').drop(columns='listing_id')
    # Aucun avis observé pendant la période signifie un compte de zéro.
    df['reviews_in_period'] = df['reviews_in_period'].fillna(0).astype('int64')
    assert len(df) == len(listings)
    assert df['reviews_in_period'].sum() == summary['reviews_in_period'].sum()
    return df


def monthly_review_activity(reviews, start_date, end_date):
    """Compte les avis par mois ; choisir des mois complets pour comparer."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start >= end or start.day != 1 or end.day != 1:
        raise ValueError('Use ordered first-of-month boundaries')
    dates = pd.to_datetime(reviews['date'], errors='raise')
    selected = dates.loc[dates.ge(start) & dates.lt(end)]
    months = pd.period_range(start, end - pd.Timedelta(days=1), freq='M')
    counts = selected.dt.to_period('M').value_counts().reindex(months, fill_value=0)
    result = counts.rename_axis('month').rename('review_count').reset_index()
    result['month'] = result['month'].dt.to_timestamp()
    assert result['review_count'].sum() == len(selected)
    return result


# ---------------------------------------------------------------------------
# 3. Validation géographique et vue au niveau de l'hôte
# ---------------------------------------------------------------------------

def neighbourhood_coverage(listings, neighbourhoods):
    """Compte les logements dans chaque quartier, y compris les quartiers vides."""
    keys = ['neighbourhood_group', 'neighbourhood']
    reference = neighbourhoods[keys].copy()
    listing_keys = pd.MultiIndex.from_frame(listings[keys])
    reference_keys = pd.MultiIndex.from_frame(reference)
    if not reference_keys.is_unique or not listing_keys.isin(reference_keys).all():
        raise ValueError('Invalid or unmatched neighbourhood keys')
    counts = listings.groupby(keys, observed=True).size().rename('listing_count').reset_index()
    result = reference.merge(counts, on=keys, how='left', validate='one_to_one')
    result['listing_count'] = result['listing_count'].fillna(0).astype('int64')
    assert result['listing_count'].sum() == len(listings)
    return result


def host_summary(listings):
    """Une ligne par hôte ; permet de distinguer hôtes et logements."""
    if listings['host_id'].isna().any():
        raise ValueError('Missing host IDs')
    result = listings.groupby('host_id').agg(
        listing_count=('id', 'size'),
        median_price=('price', 'median'),
        priced_listing_count=('price', 'count')
    ).reset_index()
    result['host_type'] = result['listing_count'].gt(1).map({
        True: 'Multi-listing host', False: 'Single-listing host'
    }).astype('category')
    assert result['listing_count'].sum() == len(listings)
    return result


# ---------------------------------------------------------------------------
# 4. Pipeline et validation
# ---------------------------------------------------------------------------

def validate_transformation(before, after):
    """Vérifie que les transformations préservent les logements et les prix."""
    assert len(before) == len(after), 'Listing row count changed'
    assert after['id'].is_unique and after['id'].notna().all()
    pd.testing.assert_series_equal(before.set_index('id')['price'].sort_index(),
                                   after.set_index('id')['price'].sort_index())
    assert after['availability_pct'].dropna().between(0, 100).all()
    assert after['host_type'].notna().all(), 'Unknown host category'
    assert after['review_activity'].notna().all(), 'Unknown review activity'
    if 'reviews_in_period' in after:
        assert after['reviews_in_period'].ge(0).all()
    return True


def transform_all(listings, reviews=None, start_date=None, end_date=None):
    """Prépare les logements nettoyés ; la fusion des avis est facultative."""
    df = prepare_listing_variables(add_review_activity(add_host_type(listings)))
    if reviews is not None:
        if start_date is None or end_date is None:
            raise ValueError('Specify both dates for the review merge')
        df = merge_review_activity(df, reviews, start_date, end_date)
    elif start_date is not None or end_date is not None:
        raise ValueError('Supply reviews to use a review period')
    validate_transformation(listings, df)
    return df

