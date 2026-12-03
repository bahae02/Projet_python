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


def quality_report(listings, reviews):
    """Compte les défauts d'un coup d'oeil (le « rapport de défauts » de la session 3)."""
    return {
        "listings : lignes": len(listings),
        "listings : id dupliqués": int(listings["id"].duplicated().sum()),
        "listings : lignes identiques": int(listings.duplicated().sum()),
        "price manquants": int(listings["price"].isna().sum()),
        "price <= 0": int((listings["price"] <= 0).sum()),
        "minimum_nights manquants": int(listings["minimum_nights"].isna().sum()),
        "last_review manquants": int(listings["last_review"].isna().sum()),
        "license manquants": int(listings["license"].isna().sum()),
        "reviews : lignes": len(reviews),
        "reviews : lignes identiques": int(reviews.duplicated().sum()),
    }


def clean_listings(listings):
    """Nettoie `listings` et renvoie une copie.

    Décisions :
    - les textes sont débarrassés des espaces autour ;
    - `last_review` devient une vraie date (format imposé, pas de format="mixed") ;
    - un prix <= 0 ou un minimum_nights < 1 est impossible : il devient NaN ;
    - les prix manquants restent NaN (pas de remplissage : une médiane inventée
      fausserait les comparaisons entre districts) ;
    - on ne supprime aucune ligne : `id` est déjà unique.
    """
    df = listings.copy()

    for col in TEXT_COLUMNS_LISTINGS:
        df[col] = df[col].astype("string").str.strip()

    df["last_review"] = pd.to_datetime(df["last_review"], format="%Y-%m-%d", errors="coerce")

    df["price"] = df["price"].where(df["price"] > 0)
    df["minimum_nights"] = df["minimum_nights"].where(df["minimum_nights"] >= 1)

    return df


def clean_reviews(reviews):
    """Nettoie `reviews` et renvoie une copie.

    Décisions :
    - `date` devient une vraie date ;
    - on GARDE les lignes identiques : le fichier n'a que (listing_id, date),
      donc deux avis le même jour sur le même logement sont légitimes.
    """
    df = reviews.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    return df


def clean_neighbourhoods(neighbourhoods):
    """Nettoie `neighbourhoods` (espaces autour des textes) et renvoie une copie."""
    df = neighbourhoods.copy()
    for col in df.columns:
        df[col] = df[col].astype("string").str.strip()
    return df.drop_duplicates().reset_index(drop=True)


def flag_price_outliers(listings, quantile=0.99):
    """Ajoute `is_price_outlier` : True si le prix dépasse le quantile donné.

    On marque au lieu de supprimer : on regarde d'abord les lignes (look before
    you remove), et l'analyse choisit ensuite de les garder ou non.
    """
    df = listings.copy()
    threshold = df["price"].quantile(quantile)
    df["is_price_outlier"] = df["price"] > threshold
    return df


def validate_cleaning(listings, reviews, neighbourhoods):
    """Vérifie les promesses du nettoyage. Lève une AssertionError claire sinon."""
    assert listings["id"].is_unique, "listings : id dupliqués"
    assert listings["last_review"].dtype.kind == "M", "last_review n'est pas une date"
    assert reviews["date"].dtype.kind == "M", "reviews.date n'est pas une date"
    assert reviews["date"].notna().all(), "reviews : dates illisibles"
    assert not (listings["price"] <= 0).any(), "il reste des prix <= 0"
    assert not (listings["minimum_nights"] < 1).any(), "il reste des minimum_nights < 1"
    unknown = set(listings["neighbourhood"].dropna()) - set(neighbourhoods["neighbourhood"])
    assert not unknown, f"quartiers absents de neighbourhoods : {unknown}"
    orphans = set(reviews["listing_id"]) - set(listings["id"])
    assert not orphans, f"{len(orphans)} listing_id de reviews absents de listings"
    return True
