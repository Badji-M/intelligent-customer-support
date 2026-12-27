"""Nettoyage du texte et filtrage des tickets, avant tout split."""

import re

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from icsupport.config import LANGUAGE, SIMILARITY_THRESHOLD, TEXT_COLUMNS

# Dans le fichier brut, les retours à la ligne sont écrits en toutes lettres :
# `\n` (deux caractères) ou `<br>`. Les autres chevrons (`<name>`, `<tel_num>`…)
# sont des marqueurs d'anonymisation, pas du HTML : ils sont conservés.
_BREAKS_AND_SPACES = re.compile(r"(?:\\n|</?br\s*/?>|\s)+", flags=re.IGNORECASE)

_BLOCK_SIZE = 1000


def clean_text(text: object) -> str:
    """Nettoie un texte : minuscules, sans retours à la ligne ni espaces multiples.

    Une valeur manquante (None, NaN) devient une chaîne vide.
    """
    if pd.isna(text):
        return ""
    return _BREAKS_AND_SPACES.sub(" ", str(text)).strip().lower()


def near_duplicate_groups(
    texts: pd.Series, threshold: float = SIMILARITY_THRESHOLD
) -> np.ndarray:
    """Attribue à chaque texte le numéro de son groupe de quasi-doublons.

    Deux textes sont liés si leur similarité cosinus TF-IDF atteint `threshold`.
    Si A est lié à B et B à C, les trois forment un seul groupe.

    Ce TF-IDF sert uniquement au dédoublonnage : celui du modèle est appris
    sur le train, dans le `Pipeline`.
    """
    tfidf = TfidfVectorizer().fit_transform(texts)

    # Calcul par blocs, pour ne pas garder toutes les similarités en mémoire.
    rows, cols = [], []
    for start in range(0, tfidf.shape[0], _BLOCK_SIZE):
        scores = (tfidf[start : start + _BLOCK_SIZE] @ tfidf.T).tocoo()
        keep = scores.data >= threshold
        rows.append(scores.row[keep] + start)
        cols.append(scores.col[keep])

    row, col = np.concatenate(rows), np.concatenate(cols)
    links = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(texts), len(texts)))
    return connected_components(links, directed=False)[1]


def drop_near_duplicates(
    df: pd.DataFrame, threshold: float = SIMILARITY_THRESHOLD
) -> pd.DataFrame:
    """Garde un seul ticket (le premier) par groupe de quasi-doublons."""
    text = df[list(TEXT_COLUMNS)].agg(" ".join, axis=1)
    groups = pd.Series(near_duplicate_groups(text, threshold), index=df.index)
    return df[~groups.duplicated()]


def filter_tickets(
    df: pd.DataFrame,
    language: str = LANGUAGE,
    threshold: float = SIMILARITY_THRESHOLD,
) -> pd.DataFrame:
    """Prépare les tickets bruts : langue retenue, texte nettoyé, sans quasi-doublons.

    À appeler AVANT le split : deux tickets presque identiques répartis entre
    train et test seraient une fuite de données (cf. docs/methodology.md §1.8).
    Seules les colonnes `TEXT_COLUMNS` sont nettoyées ; `df` n'est pas modifié.
    """
    tickets = df[df["language"] == language].copy()
    for column in TEXT_COLUMNS:
        tickets[column] = tickets[column].map(clean_text)
    return drop_near_duplicates(tickets, threshold).reset_index(drop=True)
