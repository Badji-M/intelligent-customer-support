"""Configuration centrale : chemins, graine aléatoire, rôles des colonnes.

Toute constante partagée entre notebooks, scripts, tests et API vit ici,
pour qu'une décision d'équipe (ex. le fichier CSV retenu) ne soit écrite qu'une fois.
"""

from pathlib import Path

# --- Chemins -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# --- Reproductibilité ----------------------------------------------------
RANDOM_STATE = 42

# --- Dataset -------------------------------------------------------------
KAGGLE_DATASET = "tobiasbueck/multilingual-customer-support-tickets"

# Le dépôt Kaggle contient PLUSIEURS fichiers CSV (versions successives).
# Choix fait après l'exploration (notebook 02), à ne plus changer :
# toutes les expériences doivent porter sur le même fichier.
RAW_FILENAME: str | None = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"

# --- Preprocessing et split ----------------------------------------------
# Seuls les tickets déclarés dans cette langue (colonne `language`) sont gardés.
LANGUAGE = "en"

# Similarité cosinus TF-IDF à partir de laquelle deux tickets sont des
# quasi-doublons (seuils comparés dans le notebook 02, §1.11).
SIMILARITY_THRESHOLD = 0.80

# Part des tickets réservée au jeu de test.
TEST_SIZE = 0.2

# --- Rôles des colonnes --------------------------------------------------
TARGET = "queue"
TEXT_COLUMNS = ("subject", "body")

# Colonnes interdites en entrée du classificateur (connues seulement
# APRÈS le traitement du ticket). Liste à compléter après l'analyse
# des fuites (tags, priority, type…) lors de l'exploration.
FORBIDDEN_FEATURES = ("answer", TARGET)
