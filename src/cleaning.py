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


