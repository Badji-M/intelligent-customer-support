"""Chargement du fichier brut retenu."""

from pathlib import Path

import pandas as pd

from icsupport.config import RAW_DIR, RAW_FILENAME


def list_raw_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Liste les CSV disponibles dans data/raw/."""
    return sorted(raw_dir.glob("*.csv"))


def load_raw(filename: str | None = None, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge un CSV brut, sans aucune transformation.

    Ordre de résolution du fichier :
    1. `filename` passé en argument ;
    2. `config.RAW_FILENAME` (choix d'équipe) ;
    3. l'unique CSV de `raw_dir` s'il n'y en a qu'un.
    Sinon, une erreur explicite demande de choisir.
    """
    name = filename or RAW_FILENAME
    if name is None:
        files = list_raw_files(raw_dir)
        if not files:
            raise FileNotFoundError(
                f"Aucun CSV dans {raw_dir}. Lancer : python -m icsupport.data.download"
            )
        if len(files) > 1:
            names = "\n  - ".join(f.name for f in files)
            raise ValueError(
                "Plusieurs CSV disponibles ; préciser `filename` ou fixer "
                f"config.RAW_FILENAME :\n  - {names}"
            )
        path = files[0]
    else:
        path = raw_dir / name

    return pd.read_csv(path, encoding="utf-8")
