"""Baseline triviale : scores à dépasser par tout modèle qui lit le texte.

Usage :
    python -m icsupport.baseline    # évalue les baselines sur le jeu de test

Un `DummyClassifier` ignore le contenu des tickets et ne connaît que la
répartition de `queue` dans le train. Il n'a aucun réglage : l'évaluer sur le
jeu de test n'influence donc aucun choix (cf. docs/methodology.md §2).
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

from icsupport.config import RANDOM_STATE, TARGET, TEXT_COLUMNS
from icsupport.preprocessing.split import load_split

# most_frequent : prédit toujours la classe majoritaire du train.
# stratified    : tire une classe au hasard, selon les proportions du train.
STRATEGIES = ("most_frequent", "stratified")


def evaluate_baselines(
    train: pd.DataFrame,
    test: pd.DataFrame,
    strategies: tuple[str, ...] = STRATEGIES,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Entraîne chaque baseline sur `train` et l'évalue sur `test`.

    Retourne une ligne par stratégie, avec `f1_macro` (métrique principale)
    et `accuracy` (à titre indicatif).
    """
    features = list(TEXT_COLUMNS)
    scores = {}
    for strategy in strategies:
        model = DummyClassifier(strategy=strategy, random_state=random_state)
        model.fit(train[features], train[TARGET])
        predictions = model.predict(test[features])
        scores[strategy] = {
            # Une classe jamais prédite compte pour un F1 de 0.
            "f1_macro": f1_score(
                test[TARGET], predictions, average="macro", zero_division=0
            ),
            "accuracy": accuracy_score(test[TARGET], predictions),
        }
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("strategie")


def main() -> None:
    train, test = load_split()
    print(f"Baselines évaluées sur {len(test)} tickets de test :")
    print(evaluate_baselines(train, test).round(4).to_string())


if __name__ == "__main__":
    main()
