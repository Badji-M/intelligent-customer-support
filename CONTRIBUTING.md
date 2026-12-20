# Guide de collaboration

Règles communes pour Sami, Matteo et Badji. Objectif : travailler en parallèle sans se gêner,
et que chacun puisse reproduire le travail des autres.

---

## 1. Mise en place (une fois par membre)

```bash
git clone <url-du-depot>
cd intelligent-customer-support

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt   # commun à tous
# puis, selon votre rôle :
pip install -r requirements-api.txt   # backend FastAPI
pip install -r requirements-rag.txt   # RAG (lourd : PyTorch)

python -m icsupport.data.download     # dataset → data/raw/
pytest                                # vérifier que tout fonctionne
```

Version de Python de référence : **3.12** (cf. `.python-version`).

> **Dossier synchronisé (OneDrive, Google Drive…)** : déconseillé pour `.venv/`, `data/` et
> `node_modules/` (des milliers de fichiers à synchroniser). Si votre dépôt est dans un tel
> dossier, mettez la synchronisation en pause pendant les installations, ou exclure ces dossiers.

---

## 2. Branches et pull requests

- `main` est **protégée** : on n'y pousse jamais directement.
- Une branche par tâche, préfixée par le type :

  | Préfixe | Usage | Exemple |
  |---|---|---|
  | `data/` | exploration, nettoyage, split | `data/eda-quality` |
  | `ml/` | modèles, expériences | `ml/logreg-svm-gridsearch` |
  | `api/` | backend FastAPI | `api/predict-endpoint` |
  | `rag/` | embeddings, recherche | `rag/chroma-index` |
  | `front/` | interface Next.js | `front/ticket-form` |
  | `docs/`, `fix/` | documentation, corrections | `fix/load-encoding` |

- Toute fusion passe par une **pull request relue par au moins un autre membre**.
- Avant d'ouvrir une PR : `git pull origin main`, `pytest` passe, notebooks exécutables de bout en bout.
- Petites PR fréquentes plutôt qu'une énorme PR en fin de projet.

### Messages de commit

Courts, au présent, préfixés par la zone : `data: ajoute le rapport de doublons`,
`api: crée POST /predict`, `front: formulaire de saisie de ticket`.

---

## 3. Qui travaille où

Chacun est responsable de ses dossiers ; modifier le dossier d'un autre se fait via une PR
qu'il relit. Les dossiers sont créés **par leur responsable quand le travail commence**.

| Dossier | Responsable | Contenu |
|---|---|---|
| `notebooks/01_*` | **Commun** | Exploration initiale, décisions de données |
| `src/icsupport/data/`, `src/icsupport/preprocessing/` | Sami | Qualité, nettoyage, split |
| `notebooks/02_*` | Sami | EDA détaillée, preprocessing, baseline Dummy |
| `src/icsupport/classification/`, `src/icsupport/evaluation/` | Matteo | Pipelines TF-IDF + modèles, métriques |
| `notebooks/03_*` | Matteo | LogReg, Linear SVM, GridSearchCV, comparaison |
| `api/` | Matteo | FastAPI (`POST /predict`) |
| `notebooks/04_*` | Badji | Subject / Body / Subject + Body |
| `src/icsupport/rag/`, `notebooks/05_*` | Badji | Embeddings, ChromaDB, recherche |
| `frontend/` | Badji | Interface Next.js |
| `src/icsupport/config.py`, `docs/methodology.md` | **Commun** | Toute modification se discute |

---

## 4. Contrats entre les membres

Ce sont les points où le travail de l'un devient l'entrée de l'autre. Ils doivent être
**fixés tôt** pour que chacun puisse avancer en parallèle (avec des données factices en attendant).
Les formats ci-dessous sont des propositions à valider ensemble.

| # | Produit par | Utilisé par | Contrat proposé |
|---|---|---|---|
| 1 | Sami | Matteo, Badji | Split figé : `data/processed/train.csv`, `test.csv` (mêmes colonnes, `random_state=42`) + une fonction `load_split()` dans `src/` |
| 2 | Matteo | Badji (expérience 04) | Protocole d'évaluation partagé : mêmes plis `StratifiedKFold`, même scoring `f1_macro`, fonctions dans `src/icsupport/evaluation/` |
| 3 | Matteo | API | Pipeline complet sauvegardé : `models/classifier.joblib` (TF-IDF + modèle dans un seul `Pipeline`) |
| 4 | Matteo | Badji (frontend) | `POST /predict` — entrée `{subject, body}` → sortie `{queue, scores}` |
| 5 | Badji | API / frontend | Recherche RAG — entrée `{subject, body, k}` → liste `{subject, body, answer, queue, score}` |

Les données (`data/`) et les modèles (`models/`) ne sont **pas** dans Git : chacun les
régénère avec le code du dépôt. C'est ce qui garantit la reproductibilité.

---

## 5. Notebooks

- Numérotés dans l'ordre logique du projet (`01_`, `02_`…), un responsable par notebook.
- Les fonctions réutilisées vont dans `src/icsupport/`, pas dans les notebooks.
- Évitez de modifier à deux le même notebook en même temps : les conflits Git sur un `.ipynb`
  sont pénibles à résoudre.
- Effacez les sorties volumineuses avant de commiter (*Kernel → Restart & Clear Output*), sauf
  pour les notebooks de résultats finaux.
