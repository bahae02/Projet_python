"""Nettoyage des données Inside Airbnb (Barcelone).

Chaque décision ci-dessous vient d'une inspection faite dans project.ipynb.

Règles du module :
- aucune fonction ne modifie le DataFrame reçu (on travaille sur une copie) ;
- aucun chemin écrit en dur : le notebook donne les tables ;
- chaque décision est écrite dans la docstring de la fonction.
"""

import pandas as pd
from pathlib import Path

TEXT_COLUMNS_LISTINGS = ["name", "host_name", "neighbourhood_group", "neighbourhood", "room_type"]


def clean_listings(listings):
    """Nettoie `listings` et renvoie une copie.

    Décisions (et l'inspection qui les justifie) :
    - Textes : espaces autour supprimés (check_text_issues : 6 `name` avec espaces).
      On NE change PAS la casse : `name` et `host_name` sont du texte libre,
      les 359 et 36 « casses mélangées » viennent de noms différents, pas d'erreurs.
    - `last_review` devient une vraie date, avec un format imposé (type `str` au départ).
    - `reviews_per_month` : les 3 301 manquants sont exactement les logements avec
      0 avis (vérifié). Un logement sans avis a un taux de 0 par mois : on met 0.
    - `last_review` : les 3 301 manquants sont les mêmes logements. On GARDE NaN,
      car une date de « dernier avis » n'existe pas quand il n'y a aucun avis.
    - `price` (2 626 manquants) et `minimum_nights` (2 045 manquants) : on GARDE NaN.
      Remplir par la médiane inventerait des prix et fausserait les comparaisons.
    - Valeurs impossibles : aucune trouvée (find_impossible_values : 0 partout),
      donc aucune correction. Le prix 999 (3 lignes) est gardé : c'est un prix possible.
    - Aucune ligne supprimée : `id` est unique (check_key_uniqueness).
    """
    df = listings.copy()

    for col in TEXT_COLUMNS_LISTINGS:
        df[col] = df[col].astype("string").str.strip()

    df["last_review"] = pd.to_datetime(df["last_review"], format="%Y-%m-%d", errors="coerce")

    no_reviews = df["number_of_reviews"] == 0
    df.loc[no_reviews, "reviews_per_month"] = df.loc[no_reviews, "reviews_per_month"].fillna(0)

    return df


def clean_reviews(reviews):
    """Nettoie `reviews` et renvoie une copie.

    Décisions :
    - `date` devient une vraie date (format imposé ; check_date_columns : 0 illisible).
    - On GARDE les lignes identiques : le fichier n'a que (listing_id, date),
      donc deux avis le même jour sur le même logement sont légitimes.
    """
    df = reviews.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    return df


def clean_neighbourhoods(neighbourhoods):
    """Nettoie `neighbourhoods` : espaces autour des textes, lignes identiques retirées."""
    df = neighbourhoods.copy()
    for col in df.columns:
        df[col] = df[col].astype("string").str.strip()
    return df.drop_duplicates().reset_index(drop=True)


def flag_price_outliers(listings, quantile=0.99):
    """Ajoute `is_price_outlier` : True si le prix dépasse le quantile donné.

    On MARQUE au lieu de supprimer : un prix de 11 245 est improbable mais pas
    impossible. L'analyse choisira ensuite de garder ou d'exclure ces lignes.
    Les prix manquants ne sont pas des outliers (False).
    """
    df = listings.copy()
    threshold = df["price"].quantile(quantile)
    df["is_price_outlier"] = df["price"] > threshold
    return df


def clean_all(listings, reviews, neighbourhoods):
    """Applique tout le nettoyage et vérifie le résultat.

    Returns
    -------
    tuple of DataFrame : (listings_clean, reviews_clean, neighbourhoods_clean)
    """
    listings_clean = flag_price_outliers(clean_listings(listings))
    reviews_clean = clean_reviews(reviews)
    neighbourhoods_clean = clean_neighbourhoods(neighbourhoods)
    validate_cleaning(listings_clean, reviews_clean, neighbourhoods_clean)
    return listings_clean, reviews_clean, neighbourhoods_clean

def fill_missing_with_median(df, columns):
    """
    Replace missing values in selected numerical columns
    with the median of each column.

    The original DataFrame is not modified.
    """
    result = df.copy()

    for col in columns:
        if col not in result.columns:
            raise KeyError(f"Column not found: {col}")

        if not pd.api.types.is_numeric_dtype(result[col]):
            raise TypeError(f"{col} must be numeric")

        median = result[col].median()
        if pd.notna(median):
            result[col] = result[col].fillna(median)

    return result


def validate_cleaning(listings, reviews, neighbourhoods):
    """Vérifie les promesses du nettoyage. Lève une AssertionError claire sinon."""
    assert listings["id"].is_unique, "listings : id dupliqués"
    assert listings["last_review"].dtype.kind == "M", "last_review n'est pas une date"
    assert reviews["date"].dtype.kind == "M", "reviews.date n'est pas une date"
    assert reviews["date"].notna().all(), "reviews : dates illisibles"
    assert listings.loc[listings["number_of_reviews"] == 0, "reviews_per_month"].eq(0).all(), \
        "reviews_per_month doit valoir 0 quand il n'y a aucun avis"
    assert not (listings["price"] <= 0).any(), "il reste des prix <= 0"
    assert not (listings["minimum_nights"] < 1).any(), "il reste des minimum_nights < 1"
    unknown = set(listings["neighbourhood"].dropna()) - set(neighbourhoods["neighbourhood"])
    assert not unknown, f"quartiers absents de neighbourhoods : {unknown}"
    orphans = set(reviews["listing_id"]) - set(listings["id"])
    assert not orphans, f"{len(orphans)} listing_id de reviews absents de listings"
    return True



def save_processed_data(listings, reviews, neighbourhoods, output_dir="processed"):
    """
    Save cleaned datasets into a processed folder.
    Creates the folder if it does not exist.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    listings.to_csv(output_path / "listings_clean.csv", index=False)
    reviews.to_csv(output_path / "reviews_clean.csv", index=False)
    neighbourhoods.to_csv(output_path / "neighbourhoods_clean.csv", index=False)

    print(f"Cleaned datasets saved successfully in '{output_dir}'")
