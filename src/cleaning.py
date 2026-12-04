"""Nettoyage des données Inside Airbnb (Barcelone).

Règles du module :
- aucune fonction ne modifie le DataFrame reçu (on travaille sur une copie) ;
- aucun chemin écrit en dur : le notebook donne le dossier ;
- chaque décision de nettoyage est écrite dans la docstring de la fonction.
"""

from pathlib import Path

import numpy as np
import pandas as pd

TEXT_COLUMNS_LISTINGS = ["name", "host_name", "neighbourhood_group", "neighbourhood", "room_type"]


def load_raw_data(data_dir):
    """Lit les trois fichiers bruts et renvoie (listings, reviews, neighbourhoods)."""
    raw = Path(data_dir) / "raw"
    listings = pd.read_csv(raw / "listings.csv")
    reviews = pd.read_csv(raw / "reviews.csv")
    neighbourhoods = pd.read_csv(raw / "neighbourhoods.csv")
    return listings, reviews, neighbourhoods

# 1. Listings

def clean_listings(listings):
    """Clean listing records while preserving unknown prices and licences."""
    df = listings.copy().drop_duplicates()

    # A conflicting listing ID must be investigated, not silently discarded.
    if df['id'].isna().any() or df['id'].duplicated().any():
        raise ValueError('Missing or conflicting listing IDs require investigation.')

    df['last_review'] = pd.to_datetime(df['last_review'], errors='coerce')

    # Invalid numerical values become missing, not invented replacements.
    for column in ['price', 'minimum_nights']:
        df[column] = pd.to_numeric(df[column], errors='coerce')
        df[column] = df[column].where(df[column] > 0)

    df['availability_365'] = df['availability_365'].where(
        df['availability_365'].between(0, 365)
    )

    # Zero reviews imply zero observed review activity.
    no_reviews = df['number_of_reviews'].eq(0)
    df.loc[no_reviews & df['reviews_per_month'].isna(), 'reviews_per_month'] = 0.0

    # Keep unknown prices, minimum nights, licences and last-review dates.
    # Keep extreme positive prices: an outlier is not necessarily an error.
    return df.reset_index(drop=True)


# 2. Reviews

def clean_reviews(reviews):
    """Convert review dates and exclude records with unusable keys or dates."""
    df = reviews.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Identical listing/date pairs may represent different guests.
    # Never deduplicate the summary reviews table on these two fields.
    return df.dropna(subset=['listing_id', 'date']).reset_index(drop=True)


# 3. Neighbourhood reference table

def clean_neighbourhoods(neighbourhoods):
    """Remove redundant reference rows and verify geographical keys."""
    keys = ['neighbourhood_group', 'neighbourhood']
    df = neighbourhoods.copy()
    for column in keys:
        df[column] = df[column].astype('string').str.strip().replace('', pd.NA)
    df = df.dropna(subset=keys).drop_duplicates(subset=keys)
    return df.reset_index(drop=True)


# 4. Analysis-specific selection

def select_priced_listings(listings):
    """Return positive, observed prices for price-based analyses only."""
    return listings.loc[listings['price'].notna() & listings['price'].gt(0)].copy()


# 5. Cleaning audit

def cleaning_report(before, after):
    """Compare dataset quality before and after cleaning."""
    def metrics(df):
        return pd.Series({
            'rows': len(df),
            'columns': df.shape[1],
            'duplicate_rows': df.duplicated().sum(),
            'missing_cells': df.isna().sum().sum(),
            'rows_with_missing_values': df.isna().any(axis=1).sum(),
        })

    report = pd.DataFrame({'before': metrics(before), 'after': metrics(after)})
    report['change'] = report['after'] - report['before']
    return report


def missing_values_report(before, after):
    """Show the change in missing values for each column."""
    report = pd.DataFrame({
        'before': before.isna().sum(),
        'after': after.isna().sum(),
    })
    report['change'] = report['after'] - report['before']
    return report


# 6. Validation

def validate_cleaning(listings, reviews, neighbourhoods):
    """Verify important invariants for the supplied Airbnb datasets."""
    keys = ['neighbourhood_group', 'neighbourhood']
    assert listings['id'].notna().all() and listings['id'].is_unique
    assert listings['price'].dropna().gt(0).all()
    assert listings['minimum_nights'].dropna().gt(0).all()
    assert listings['availability_365'].dropna().between(0, 365).all()
    assert reviews[['listing_id', 'date']].notna().all().all()
    assert pd.api.types.is_datetime64_any_dtype(reviews['date'])
    assert pd.api.types.is_datetime64_any_dtype(listings['last_review'])
    assert not neighbourhoods.duplicated(keys).any()
    assert neighbourhoods[keys].notna().all().all()
    assert reviews['listing_id'].isin(listings['id']).all()
    assert pd.MultiIndex.from_frame(listings[keys]).isin(
        pd.MultiIndex.from_frame(neighbourhoods[keys])
    ).all()
    return True




