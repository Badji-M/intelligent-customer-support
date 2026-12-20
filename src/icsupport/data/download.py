"""Téléchargement du dataset Kaggle dans data/raw/.

Usage :
    python -m icsupport.data.download          # télécharge et copie les CSV
    python -m icsupport.data.download --force  # re-télécharge même si présent

Le dataset est public : kagglehub le récupère sans identifiants.
Les fichiers ne sont jamais commités (cf. .gitignore).
"""

import argparse
import shutil
from pathlib import Path

from icsupport.config import KAGGLE_DATASET, RAW_DIR


def download(dest: Path = RAW_DIR, force: bool = False) -> list[Path]:
    """Télécharge le dataset et copie ses fichiers CSV dans `dest`.

    Retourne la liste des fichiers CSV présents dans `dest` après l'opération.
    """
    import kagglehub  # import local : dépendance utile uniquement ici

    cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET, force_download=force))
    dest.mkdir(parents=True, exist_ok=True)

    copied = []
    for src in sorted(cache_dir.rglob("*.csv")):
        target = dest / src.name
        if force or not target.exists():
            shutil.copy2(src, target)
        copied.append(target)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-télécharger")
    args = parser.parse_args()

    files = download(force=args.force)
    if not files:
        raise SystemExit("Aucun fichier CSV trouvé dans le dataset téléchargé.")
    print(f"{len(files)} fichier(s) CSV dans {RAW_DIR}:")
    for f in files:
        print(f"  - {f.name}  ({f.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
