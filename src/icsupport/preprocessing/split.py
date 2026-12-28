"""Split train / test figé, sauvegardé dans data/processed/.

Usage :
    python -m icsupport.preprocessing.split    # crée train.csv et test.csv

Le split est réalisé une seule fois et réutilisé par toutes les expériences,
via `load_split()`. Les fichiers ne sont jamais commités (cf. .gitignore).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from icsupport.config import (
    PROCESSED_DIR,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    TEXT_COLUMNS,
)
from icsupport.data.load import load_raw
from icsupport.preprocessing.clean import filter_tickets

TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"


def split_and_save(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare `df` en train / test, stratifié sur `queue`, et sauvegarde les deux CSV.

    `df` doit déjà être filtré et dédoublonné (cf. `filter_tickets`).
    Toutes les colonnes sont conservées : `answer` sert au RAG, mais reste
    interdite en entrée du classificateur (cf. `config.FORBIDDEN_FEATURES`).
    """
    train, test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=random_state
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(processed_dir / TRAIN_FILENAME, index=False, encoding="utf-8")
    test.to_csv(processed_dir / TEST_FILENAME, index=False, encoding="utf-8")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_split(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge le split figé et retourne `(train, test)`.

    Un `subject` vide est relu comme NaN par pandas : il redevient une chaîne vide.
    """
    parts = []
    for name in (TRAIN_FILENAME, TEST_FILENAME):
        path = processed_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} introuvable. Lancer : python -m icsupport.preprocessing.split"
            )
        part = pd.read_csv(path, encoding="utf-8")
        part[list(TEXT_COLUMNS)] = part[list(TEXT_COLUMNS)].fillna("")
        parts.append(part)
    return parts[0], parts[1]


def main() -> None:
    raw = load_raw()
    tickets = filter_tickets(raw)
    train, test = split_and_save(tickets)
    print(f"Tickets bruts            : {len(raw)}")
    print(f"Après filtrage           : {len(tickets)}")
    print(f"Train / test             : {len(train)} / {len(test)}")
    print(f"Fichiers sauvegardés dans {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
