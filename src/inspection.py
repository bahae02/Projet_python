from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Chargement et vue d'ensemble
# ---------------------------------------------------------------------------

def load_raw_data(data_dir):
    raw = Path(data_dir) / "raw"
    listings = pd.read_csv(raw / "listings.csv")
    reviews = pd.read_csv(raw / "reviews.csv")
    neighbourhoods = pd.read_csv(raw / "neighbourhoods.csv")
    return listings, reviews, neighbourhoods
    


def get_shape_summary(tables):
    """Résume les dimensions de plusieurs tables.

    Parameters
    ----------
    tables : dict[str, DataFrame]  ex. {"listings": listings, "reviews": reviews}

    Returns
    -------
    DataFrame : une ligne par table, colonnes `rows` et `columns`.
    """
    summary = pd.DataFrame(
        {name: {"rows": df.shape[0], "columns": df.shape[1]} for name, df in tables.items()}
    ).T
    return summary


def get_dtypes_summary(df):
    """Décrit chaque colonne : type, nombre de valeurs distinctes, un exemple.

    Sert à repérer les colonnes au mauvais type (dates lues comme du texte).

    Returns
    -------
    DataFrame : une ligne par colonne.
    """
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_unique": df.nunique(),
        "example": df.head(1).iloc[0],
    })
    return summary


def get_numeric_summary(df, columns=None, quantiles=(0.01, 0.5, 0.99)):
    """`describe()` des colonnes numériques avec des quantiles supplémentaires.

    Les quantiles extrêmes (1 %, 99 %) montrent tôt les valeurs aberrantes.

    """
    numeric = df.select_dtypes(include="number") if columns is None else df[columns]
    summary = numeric.describe(percentiles=list(quantiles)).T.round(2)
    return summary.round(2)


# ---------------------------------------------------------------------------
# 2. Valeurs manquantes et doublons
# ---------------------------------------------------------------------------

def get_missing_summary(df):
    """Nombre et pourcentage de valeurs manquantes par colonne.

    Returns
    -------
    DataFrame : colonnes `n_missing` et `pct_missing`, triée du plus au moins manquant.
    """
    raise NotImplementedError


def get_duplicate_summary(df, subset=None):
    """Compte les lignes identiques à une ligne précédente.

    Parameters
    ----------
    subset : list[str] ou None. Si donné, compte les doublons sur ces colonnes seulement.

    Returns
    -------
    int
    """
    raise NotImplementedError


def check_key_uniqueness(df, key):
    """Dit si la colonne `key` (ex. "id") est unique.

    Returns
    -------
    dict : {"is_unique": bool, "n_repeated": int}
    """
    raise NotImplementedError


def list_duplicate_rows(df, subset=None, n=20):
    """Renvoie les lignes dupliquées elles-mêmes, pour les regarder avant de décider.

    Important pour `reviews` : deux avis le même jour sur le même logement
    peuvent être légitimes (le fichier n'a que listing_id et date).

    Returns
    -------
    DataFrame : au plus `n` lignes.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Valeurs impossibles et aberrantes
# ---------------------------------------------------------------------------

def find_impossible_values(df, rules):
    """Compte, par colonne, les valeurs qui violent une règle.

    Parameters
    ----------
    rules : dict[str, tuple]  ex. {"price": (0, None), "availability_365": (0, 365)}
            Chaque tuple est (minimum autorisé, maximum autorisé), None = pas de borne.

    Returns
    -------
    dict[str, int] : nombre de violations par colonne.
    """
    raise NotImplementedError


def find_outliers(df, column, quantile=0.99, n=20):
    """Liste les lignes dont `column` dépasse le quantile donné.

    Returns
    -------
    DataFrame : au plus `n` lignes, triées de la plus extrême à la moins extrême.
    """
    raise NotImplementedError


def check_placeholder_values(df, columns, placeholders=(0, 999, -1)):
    """Détecte les valeurs « bouche-trou » (0, 999...) dans les colonnes données.

    Returns
    -------
    DataFrame : colonne, valeur suspecte, nombre de lignes.
    """
    raise NotImplementedError
def get_categorical_summary(df, column):
    """Nombre de lignes par valeur d'une colonne catégorielle.

    Returns
    -------
    Series : `value_counts()` incluant les NaN ; sa longueur donne le nombre d'orthographes.
    """
    raise NotImplementedError


def check_text_issues(df, columns):
    """Compte, par colonne texte, les valeurs avec espaces autour ou casse mélangée.

    Returns
    -------
    DataFrame : une ligne par colonne, colonnes `with_spaces` et `mixed_case`.
    """
    raise NotImplementedError
# ---------------------------------------------------------------------------
# 5. Dates
# ---------------------------------------------------------------------------

def check_date_columns(df, columns, date_format="%Y-%m-%d"):
    """Pour chaque colonne date : nombre de valeurs illisibles, date min, date max.

    Returns
    -------
    DataFrame : une ligne par colonne.
    """
    raise NotImplementedError


def check_date_logic(reviews, listings=None, reference_date=None):
    """Vérifie que les dates d'avis ne sont pas dans le futur.

    Parameters
    ----------
    reference_date : date de collecte des données (ex. la dernière date d'avis).

    Returns
    -------
    dict : nombre d'avis après `reference_date`, date min, date max.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
8//


# ============================================================
# 1. GENERAL DATASET INSPECTION
# ============================================================

def dataset_overview(df):
    """Return dataset dimensions and overall data quality counts."""

    return pd.Series({
        'rows': df.shape[0],
        'columns': df.shape[1],
        'duplicate_rows': df.duplicated().sum(),
        'missing_cells': df.isna().sum().sum(),
        'rows_with_missing_values': df.isna().any(axis=1).sum(),
    })


def inspect_dataset(df):
    """Return column types, missing counts and distinct counts."""

    return pd.DataFrame({
        'data_type': df.dtypes.astype(str),
        'missing_count': df.isna().sum(),
        'missing_pct': (df.isna().mean() * 100).round(2),
        'unique_values': df.nunique(),
    })


# ============================================================
# 2. DUPLICATES AND MISSING VALUES
# ============================================================

def show_duplicates(df, subset=None):
    """Return all rows involved in duplication."""

    return df.loc[df.duplicated(subset=subset, keep=False)]


def show_missing_values(df):
    """Return columns with missing values, ranked by count."""

    report = inspect_dataset(df)[
        ['missing_count', 'missing_pct']
    ]

    return report.loc[
        report['missing_count'] > 0
    ].sort_values('missing_count', ascending=False)


def show_missing_rows(df):
    """Return rows containing at least one missing value."""

    return df.loc[df.isna().any(axis=1)]


# ============================================================
# 3. DESCRIPTIVE AND TEMPORAL STATISTICS
# ============================================================

def numeric_summary(df):
    """Summarize numeric variables, excluding identifiers."""

    numeric = df.select_dtypes(include='number')

    identifiers = [
        c for c in numeric
        if c == 'id' or c.endswith('_id')
    ]

    numeric = numeric.drop(columns=identifiers)

    return numeric.describe().T if not numeric.empty else pd.DataFrame()


def category_distribution(df, column):
    """Return category counts and percentages."""

    counts = df[column].value_counts(dropna=False)

    return pd.DataFrame({
        'count': counts,
        'percentage': (counts / len(df) * 100).round(2),
    })


def date_summary(df, column):
    """Inspect date ranges, missing dates and invalid dates."""

    dates = pd.to_datetime(df[column], errors='coerce')

    return pd.Series({
        'first_date': dates.min(),
        'last_date': dates.max(),
        'missing_dates': df[column].isna().sum(),
        'invalid_dates': (
            df[column].notna() & dates.isna()
        ).sum(),
    })


# ============================================================
# 4. AIRBNB-SPECIFIC QUALITY CHECKS
# ============================================================

def check_listings(listings):
    """Count suspicious listing values without correcting them."""

    return pd.Series({
        'missing_listing_ids':
            listings['id'].isna().sum(),

        'duplicate_listing_ids':
            listings['id'].duplicated().sum(),

        'nonpositive_prices':
            listings['price'].le(0).sum(),

        'nonpositive_minimum_nights':
            listings['minimum_nights'].le(0).sum(),

        'invalid_availability': (
            ~listings['availability_365'].between(0, 365)
            & listings['availability_365'].notna()
        ).sum(),

        'negative_review_counts':
            listings['number_of_reviews'].lt(0).sum(),

        'recent_reviews_exceed_total':
            listings['number_of_reviews_ltm'].gt(
                listings['number_of_reviews']
            ).sum(),
    })


def check_relationships(listings, reviews, neighbourhoods):
    """Check key uniqueness and matching before merging datasets."""

    keys = ['neighbourhood_group', 'neighbourhood']

    listing_keys = pd.MultiIndex.from_frame(listings[keys])
    reference_keys = pd.MultiIndex.from_frame(neighbourhoods[keys])

    return pd.Series({
        'duplicate_listing_ids':
            listings['id'].duplicated().sum(),

        'duplicate_neighbourhood_keys':
            neighbourhoods.duplicated(keys).sum(),

        'review_rows_without_listing': (
            ~reviews['listing_id'].isin(listings['id'])
        ).sum(),

        'listings_without_review_rows': (
            ~listings['id'].isin(reviews['listing_id'])
        ).sum(),

        'listings_without_neighbourhood_match': (
            ~listing_keys.isin(reference_keys)
        ).sum(),

        'neighbourhoods_without_listings': (
            ~reference_keys.isin(listing_keys)
        ).sum(),
    })

///
