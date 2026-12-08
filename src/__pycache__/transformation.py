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
    """Compte les avis par logement sur [start_date, end_date[.

    Les bornes sont explicites et les lignes identiques sont conservées.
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
# 4. Indicateurs complémentaires pour les questions de recherche
# ---------------------------------------------------------------------------

def add_price_indicators(listings, min_group_size=20):
    """Compare les prix au sein du même district et du même type de logement.

    Le seuil porte sur les prix observés. Un indice de 120 signifie un prix
    supérieur de 20 % à la médiane du groupe, sans interprétation causale.
    Les groupes trop petits et les prix manquants gardent un indice manquant.
    """
    if min_group_size < 1:
        raise ValueError('min_group_size must be positive')
    df = listings.copy()
    valid = df['price'].where(df['price'].gt(0))
    groups = valid.groupby([df['neighbourhood_group'], df['room_type']], observed=True)
    count = groups.transform('count')
    median = groups.transform('median').where(count.ge(min_group_size))
    df['peer_price_count'] = count.astype('Int64')
    df['peer_median_price'] = median
    df['relative_price_index'] = (100 * valid / median).round(2)
    return df


def add_host_indicators(listings):
    """Mesure la taille du portefeuille observé et la cohérence du compteur source."""
    df = listings.copy()
    if df['host_id'].isna().any() or not df['id'].is_unique:
        raise ValueError('Host IDs must be present and listing IDs unique')
    df['observed_host_listings'] = df.groupby('host_id')['id'].transform('size')
    df['host_count_matches_source'] = df['observed_host_listings'].eq(
        df['calculated_host_listings_count'])
    df['host_portfolio_size'] = pd.cut(
        df['observed_host_listings'], bins=[0, 1, 5, 20, float('inf')],
        labels=['1 listing', '2-5 listings', '6-20 listings', '21+ listings'])
    return df


def host_concentration(listings):
    """Mesure la concentration des logements par district (parts et indice HHI).

    HHI entre 0 et 1 : somme des carrés des parts de logements par hôte.
    Il décrit les logements observés, pas les parts de revenus.
    """
    keys = ['neighbourhood_group', 'host_id']
    counts = listings.groupby(keys, observed=True).size().rename('listing_count').reset_index()
    totals = counts.groupby('neighbourhood_group', observed=True)['listing_count'].transform('sum')
    counts['share'] = counts['listing_count'] / totals
    counts['share_squared'] = counts['share'] ** 2
    result = counts.groupby('neighbourhood_group', observed=True).agg(
        listing_count=('listing_count', 'sum'), host_count=('host_id', 'size'),
        largest_host_share=('share', 'max'), hhi=('share_squared', 'sum')).reset_index()
    result['largest_host_share_pct'] = (100 * result.pop('largest_host_share')).round(2)
    assert result['listing_count'].sum() == len(listings)
    assert result['hhi'].between(0, 1).all()
    return result


def district_room_summary(listings):
    """Prépare une table district/type : offre, prix et couverture des prix."""
    df = listings.copy()
    df['price'] = df['price'].where(df['price'].gt(0))
    result = df.groupby(['neighbourhood_group', 'room_type'], observed=True).agg(
        listing_count=('id', 'size'), priced_listing_count=('price', 'count'),
        median_price=('price', 'median'), mean_price=('price', 'mean')).reset_index()
    district_total = result.groupby('neighbourhood_group', observed=True)['listing_count'].transform('sum')
    result['district_share_pct'] = (100 * result['listing_count'] / district_total).round(2)
    result['price_coverage_pct'] = (100 * result['priced_listing_count'] / result['listing_count']).round(2)
    assert result['listing_count'].sum() == len(listings)
    return result


def add_review_indicators(listings):
    """Distingue absence historique d'avis et absence d'avis récents."""
    df = listings.copy()
    total, recent = df['number_of_reviews'], df['number_of_reviews_ltm']
    if (recent.gt(total) | recent.lt(0) | total.lt(0)).any():
        raise ValueError('Inconsistent review counts')
    status = pd.Series(pd.NA, index=df.index, dtype='string')
    known = total.notna() & recent.notna()
    status.loc[known & total.eq(0)] = 'Never reviewed'
    status.loc[known & total.gt(0) & recent.eq(0)] = 'Past reviews only'
    status.loc[known & recent.gt(0)] = 'Recent reviews'
    df['review_status'] = status.astype('category')
    df['recent_review_share_pct'] = (100 * recent / total.where(total.gt(0))).round(2)
    return df


def monthly_review_trends(reviews, start_date, end_date):
    """Ajoute le nombre de logements ayant reçu un avis et la variation mensuelle."""
    result = monthly_review_activity(reviews, start_date, end_date)
    dates = pd.to_datetime(reviews['date'], errors='raise')
    mask = dates.ge(pd.Timestamp(start_date)) & dates.lt(pd.Timestamp(end_date))
    active = reviews.loc[mask, ['listing_id']].assign(month=dates.loc[mask].dt.to_period('M').dt.to_timestamp())
    counts = active.groupby('month')['listing_id'].nunique()
    result['reviewed_listings'] = result['month'].map(counts).fillna(0).astype('int64')
    previous = result['review_count'].shift()
    result['monthly_change_pct'] = (100 * (result['review_count'] - previous) / previous.where(previous.gt(0))).round(2)
    assert result['reviewed_listings'].le(result['review_count']).all()
    return result


# ---------------------------------------------------------------------------
# 5. Pipeline et validation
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
    assert set(before['id']) == set(after['id'])
    if 'recent_review_share_pct' in after:
        assert after['recent_review_share_pct'].dropna().between(0, 100).all()
    if 'relative_price_index' in after:
        assert after.loc[after['price'].isna(), 'relative_price_index'].isna().all()
        assert after['relative_price_index'].dropna().gt(0).all()
    if 'observed_host_listings' in after:
        assert after['observed_host_listings'].ge(1).all()
    if 'reviews_in_period' in after:
        assert after['reviews_in_period'].ge(0).all()
    return True


def transform_all(listings, reviews=None, start_date=None, end_date=None, min_group_size=20):
    """Prépare les logements nettoyés ; la fusion des avis est facultative."""
    df = prepare_listing_variables(add_review_activity(add_host_type(listings)))
    df = add_host_indicators(df)
    df = add_review_indicators(df)
    df = add_price_indicators(df, min_group_size=min_group_size)
    if reviews is not None:
        if start_date is None or end_date is None:
            raise ValueError('Specify both dates for the review merge')
        df = merge_review_activity(df, reviews, start_date, end_date)
    elif start_date is not None or end_date is not None:
        raise ValueError('Supply reviews to use a review period')
    validate_transformation(listings, df)
    return df


