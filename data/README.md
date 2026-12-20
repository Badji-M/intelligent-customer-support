# Données

Les données ne sont **pas versionnées** dans Git (taille et conditions de redistribution) :
chaque membre les télécharge localement.

## Source

- Kaggle : [Multilingual Customer Support Tickets — Tobias Bueck](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets)
- Consulter la licence sur la page Kaggle avant toute redistribution ou publication de données.

## Téléchargement

```bash
python -m icsupport.data.download
```

Le script utilise `kagglehub` (le dataset est public, aucun identifiant n'est requis) et copie
tous les fichiers CSV du dépôt Kaggle dans `data/raw/`.

> Le dépôt Kaggle contient **plusieurs fichiers** (versions successives du dataset).
> Le fichier de référence est choisi lors de l'exploration, puis fixé dans
> `src/icsupport/config.py` (`RAW_FILENAME`). Tout le monde travaille ensuite sur ce fichier.

## Organisation

| Dossier | Contenu | Règle |
|---|---|---|
| `raw/` | CSV tels que téléchargés | Jamais modifiés à la main |
| `processed/` | Données nettoyées / splits train-test | Toujours régénérables par du code de `src/` |
