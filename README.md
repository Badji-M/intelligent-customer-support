# Intelligent Customer Support Classification — Machine Learning & API

Projet de Master 1 Data Science & Machine Learning — Université Paris-Saclay.

Système de gestion de tickets de support client qui :

1. **prédit le service destinataire** (`queue`) d'un ticket à partir de son objet et de sa description
   (classification supervisée multiclasse) — *cœur du projet* ;
2. **retrouve des tickets historiques similaires** et leurs réponses (module RAG) — *extension* ;
3. expose ces fonctionnalités via une **API FastAPI** et une **interface Next.js**.

> **État d'avancement :** mise en place du dépôt et de l'environnement. Aucun modèle,
> ni API, ni interface n'est encore implémenté.

---

## Équipe

| Membre | Rôle | Responsabilités |
|---|---|---|
| **Sami** (membre 1) | Data & ML Foundation | EDA détaillée, qualité des données, nettoyage, preprocessing, split train/test, baseline `DummyClassifier`, documentation des choix de données |
| **Matteo** (membre 2) | Machine Learning & FastAPI Core | TF-IDF, Logistic Regression, Linear SVM, GridSearchCV, validation croisée, comparaison et sélection, sauvegarde du pipeline, `POST /predict` |
| **Badji** (membre 3) | ML Deepening, RAG & Frontend | Expérience *Subject / Body / Subject + Body* (même protocole, Macro F1, analyse d'erreurs), RAG (embeddings, recherche vectorielle, tickets similaires), interface Next.js connectée à l'API |

**Travail commun :** exploration initiale, compréhension de la cible `queue`, décisions de
nettoyage et de preprocessing ; puis intégration, tests de bout en bout, déploiement éventuel
et présentation.

Organisation détaillée, branches et contrats entre membres : **[CONTRIBUTING.md](CONTRIBUTING.md)**.

---

## Problématique

On cherche à apprendre `queue = f(subject, body)`.

- `answer` est **exclue** des variables explicatives : elle est produite après le traitement du ticket.
- Les autres colonnes (`tag_*`, `priority`, `type`…) sont exclues par défaut tant que leur
  disponibilité à la réception du ticket n'est pas établie.
- **Métrique principale :** F1-score macro.

Choix méthodologiques et points d'attention : [docs/methodology.md](docs/methodology.md).

## Données

[Multilingual Customer Support Tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets)
(Tobias Bueck, Kaggle). Non versionné dans ce dépôt : voir [data/README.md](data/README.md).

---

## Installation

Prérequis : Python 3.12 (≥ 3.10 accepté), Git ; Node.js ≥ 18 pour le frontend.

```bash
git clone <url-du-depot>
cd intelligent-customer-support

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt   # commun (tout le monde)
```

Dépendances supplémentaires selon le rôle :

| Fichier | Pour | Contenu |
|---|---|---|
| `requirements.txt` | Tous | pandas, scikit-learn, jupyter, pytest… |
| `requirements-api.txt` | Backend (Matteo) | FastAPI, Uvicorn |
| `requirements-rag.txt` | RAG (Badji) | Sentence Transformers, ChromaDB (installe PyTorch, ~2 Go) |

## Utilisation

```bash
python -m icsupport.data.download                 # 1. dataset → data/raw/
pytest                                            # 2. tests
```

---

## Structure du dépôt

```text
intelligent-customer-support/
├── .github/              # template de PR, tests automatiques (GitHub Actions)
├── data/                 # non versionné (sauf README) — raw/ et processed/
├── docs/
│   └── methodology.md    # choix méthodologiques, journal des décisions
├── notebooks/
│                         # 01_* commun, 02_* Sami, 03_* Matteo, 04_*/05_* Badji
├── src/icsupport/        # code Python réutilisable
│   ├── config.py         # chemins, graine, rôles des colonnes
│   └── data/             # téléchargement et chargement du dataset
├── tests/
├── requirements*.txt
├── pyproject.toml
└── CONTRIBUTING.md
```

Dossiers prévus, créés **par leur responsable** au démarrage de la tâche :

| Dossier | Responsable |
|---|---|
| `src/icsupport/preprocessing/` | Sami |
| `src/icsupport/classification/`, `src/icsupport/evaluation/`, `api/` | Matteo |
| `src/icsupport/rag/`, `frontend/` (Next.js) | Badji |
| `models/` (pipelines sauvegardés, non versionnés) | Matteo |

## Feuille de route

- [x] Dépôt, environnement, téléchargement des données
- [ ] **Commun** — exploration initiale et décisions de données
- [ ] **Sami** — preprocessing, split figé, baseline Dummy
- [ ] **Matteo** — LogReg, Linear SVM, GridSearchCV, comparaison, pipeline sauvegardé
- [ ] **Badji** — expérience Subject / Body / Subject + Body
- [ ] **Matteo** — `POST /predict`
- [ ] **Badji** — RAG (recherche de tickets similaires)
- [ ] **Badji** — interface Next.js connectée à l'API
- [ ] **Commun** — intégration, tests de bout en bout, présentation
