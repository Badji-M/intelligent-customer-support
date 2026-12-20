# Méthodologie et décisions

Ce document consigne les choix méthodologiques **et leur justification**. Chaque décision
prise en équipe y est datée. Les points marqués *À trancher* dépendent de l'exploration des données.

---

## 1. Points d'attention identifiés dans le cahier des charges

### 1.1 Plusieurs versions du dataset
Le dépôt Kaggle contient plusieurs CSV (nombre de lignes, colonnes et langues différents).
Les chiffres « ~28 587 tickets, 16 variables » ne valent que pour l'un d'eux.
→ **Fixer un seul fichier de référence** (`config.RAW_FILENAME`) avant toute expérience.

### 1.2 Dataset multilingue et TF-IDF
Un TF-IDF entraîné sur plusieurs langues produit un vocabulaire mélangé : un même concept
a plusieurs mots selon la langue. Ce n'est pas bloquant, mais cela doit être un choix explicite :
- garder toutes les langues (et rapporter aussi les scores **par langue**), ou
- restreindre l'étude à une langue (protocole plus simple, moins de données).

Les stopwords NLTK/spaCy sont propres à une langue : à manier avec prudence dans ce contexte.

### 1.3 Caractère vraisemblablement synthétique des données
La documentation Kaggle indique que les tickets sont générés artificiellement (à vérifier
sur la page du dataset). Conséquences : les performances obtenues ne se transposent pas
directement à de vrais tickets, et la qualité de `answer` doit être vérifiée avant le RAG.
À mentionner dans les limites du rapport.

### 1.4 Random Forest sur TF-IDF
Le TF-IDF produit des matrices creuses de très grande dimension (dizaines de milliers de
colonnes). Les forêts aléatoires y sont lentes et souvent moins performantes que les modèles
linéaires. Ce n'est pas une raison pour l'exclure, mais il faut :
- limiter `max_features` du TF-IDF dans la grille de la RF (et le documenter), ou
- envisager une réduction de dimension (`TruncatedSVD`) dans un second protocole.
Le résultat attendu (RF < modèles linéaires) doit être **constaté**, pas présumé.

### 1.5 Coût du plan d'expérience
3 modèles × 3 représentations textuelles × GridSearchCV × K plis = beaucoup d'entraînements
(surtout pour la RF). Proposition : grilles de taille raisonnable, mêmes plis pour tous,
et budget de temps estimé sur un premier modèle avant de lancer l'ensemble.

### 1.6 `subject` potentiellement manquant
Si une partie des tickets n'a pas de `subject`, la configuration *Subject Only* est évaluée
sur des entrées vides pour ces tickets. *À trancher* après mesure du taux de manquants
(remplacer par chaîne vide et le signaler, ou évaluer sur le sous-ensemble disponible).

### 1.7 Fuites de données au-delà de `answer`
`tag_*`, `priority`, `type` sont probablement attribués par un agent **pendant ou après** le
traitement. Par défaut, ils sont **exclus**. Un éventuel usage doit être justifié par leur
disponibilité à la réception du ticket.

### 1.8 Doublons entre train et test
Des tickets identiques ou quasi identiques répartis entre train et test surestiment les scores
(et faussent l'évaluation du RAG : le « ticket le plus similaire » serait le ticket lui-même).
→ Dédoublonnage **avant** le split (*À trancher* : exact seulement, ou aussi quasi-doublons).

### 1.9 Évaluation du RAG
« Évaluer la qualité des réponses générées » nécessite un protocole défini à l'avance, car
il n'existe pas de vérité terrain parfaite. Pistes :
- **recherche** : un ticket récupéré est jugé pertinent s'il partage la même `queue`
  (proxy) → Precision@k, MRR ; complété par un jugement manuel sur un petit échantillon ;
- **génération** : similarité sémantique avec la réponse de référence du ticket de test,
  plus une grille d'évaluation manuelle.
Il faut aussi distinguer **deux index** : l'index d'évaluation (train uniquement) et l'index
de l'application (tous les tickets historiques autorisés).

### 1.10 Choix du LLM
Le cahier des charges ne précise pas le LLM (API payante ou modèle local), ce qui a un
impact sur le coût, la confidentialité et la reproductibilité. *À trancher* plus tard ;
le module RAG doit pouvoir fonctionner en mode « recherche seule » sans LLM.

### 1.11 Écarts entre le cahier des charges et la répartition des tâches
La répartition par membre diffère du cahier des charges initial sur trois points, à acter
explicitement :
- **Random Forest** : prévue au cahier des charges (modèle 3), absente de la répartition
  (Matteo : LogReg + Linear SVM). Garder, réattribuer ou retirer avec justification ?
- **Génération par LLM** : le cahier des charges prévoit une réponse générée ; la répartition
  s'arrête à la récupération de tickets similaires. Génération incluse ou non ?
- **Interface** : Streamlit remplacé par Next.js (plus de travail, mais séparation
  frontend / backend plus nette). Conséquence : l'API doit gérer CORS.

### 1.12 Dépendance de l'expérience 04 au protocole de Matteo
L'expérience *Subject / Body / Subject + Body* doit utiliser **le même protocole** que la
comparaison de modèles (même split, mêmes plis, même scoring, mêmes grilles). Ce protocole
doit donc être codé une seule fois dans `src/icsupport/evaluation/` et partagé, pas recopié.

---

## 2. Protocole d'évaluation (proposé)

1. Chargement du fichier de référence ; dédoublonnage selon la politique retenue.
2. **Split train / test stratifié sur `queue`** (ex. 80/20, `random_state=42`), réalisé **une
   seule fois**, sauvegardé dans `data/processed/` et réutilisé par tous.
3. Sur le train uniquement : `GridSearchCV` avec `StratifiedKFold` (mêmes plis pour tous les
   modèles), `scoring="f1_macro"`.
4. Le TF-IDF est **dans le `Pipeline`** : il est réajusté sur chaque pli, ce qui évite qu'il
   « voie » les données de validation.
5. Le jeu de test n'est utilisé qu'**une fois**, à la fin, pour les modèles retenus.
6. Métriques : accuracy, precision / recall / F1 macro (et pondérés pour information),
   rapport par classe, matrice de confusion, analyse d'erreurs.
7. Une référence triviale (`DummyClassifier`, classe majoritaire) est rapportée pour situer
   les scores.

---

## 3. Journal des décisions

| Date | Décision | Justification |
|---|---|---|
| | Fichier de référence : *À trancher* | |
| | Langues conservées : *À trancher* | |
| | Politique de dédoublonnage : *À trancher* | |
| | Colonnes autorisées en entrée : `subject`, `body` | Seules informations disponibles à la réception (cahier des charges §3) |
