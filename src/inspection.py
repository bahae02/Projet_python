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
    n_missing = df.isna().sum()

    summary = pd.DataFrame({
        "n_missing": n_missing,
    })
    return summary.sort_values("n_missing", ascending=False)


def get_duplicate_summary(df, subset=None):
    n_duplicates = df.duplicated(subset=subset).sum()
    summary = pd.DataFrame({
        "n_duplicates": [n_duplicates],
    })
    return summary


def check_key_uniqueness(df, key):
    """Vérifie que la clé est unique et non manquante.

    Returns
    -------
    dict : nombre de valeurs manquantes, nombre de doublons.
    """
    n_missing = df[key].isna().sum()
    n_duplicates = df.duplicated(subset=[key]).sum()
    return {"n_missing": n_missing, "n_duplicates": n_duplicates}


def list_duplicate_rows(df, subset=None):
    duplicates = df[df.duplicated(subset=subset, keep=False)]
    return duplicates.sort_values(by=subset).head(20)


# ---------------------------------------------------------------------------
# 3. Valeurs impossibles et aberrantes
# ---------------------------------------------------------------------------

def find_impossible_values(df, rules):
    violations = {}
    for column, (minimum, maximum) in rules.items():
        too_low = pd.Series(False, index=df.index)
        too_high = pd.Series(False, index=df.index)

        if minimum is not None:
            too_low = df[column] < minimum
        if maximum is not None:
            too_high = df[column] > maximum

        violations[column] = int((too_low | too_high).sum())
    return violations



def check_placeholder_values(df, columns, placeholders=(0, 999, -1)):
    rows = []
    for col in columns:
        for value in placeholders:
            count = int((df[col] == value).sum())
            if count > 0:
                rows.append({"column": col, "suspect_value": value, "n_rows": count})
    return pd.DataFrame(rows, columns=["column", "suspect_value", "n_rows"])

def get_categorical_summary(df, column):
    return df[column].value_counts(dropna=False)


def check_text_issues(df, columns):
    rows = {}
    for col in columns:
        s = df[col].dropna().astype(str)
        stripped = s.str.strip()
        with_spaces = int((s != stripped).sum())
        n_spellings = stripped.groupby(stripped.str.lower()).transform("nunique")
        mixed_case = int((n_spellings > 1).sum())
        rows[col] = {"with_spaces": with_spaces, "mixed_case": mixed_case}
    return pd.DataFrame(rows).T
# ---------------------------------------------------------------------------
# 5. Dates
# ---------------------------------------------------------------------------

def check_date_columns(df, columns):
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
               "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y"]

    results = {}

    for col in columns:
        counts = {}
        for fmt in formats:
            parsed = pd.to_datetime(df[col], format=fmt, errors="coerce")
            count = parsed.notna().sum()
            if count:
                counts[fmt] = int(count)

        results[col] = counts

    return pd.DataFrame(results).fillna(0).astype(int).T