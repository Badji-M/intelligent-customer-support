import pandas as pd
import pytest

from icsupport.baseline import STRATEGIES, evaluate_baselines
from icsupport.config import TARGET


def make_tickets(queue_sizes):
    queues = [queue for queue, size in queue_sizes.items() for _ in range(size)]
    return pd.DataFrame({"subject": "", "body": "help", TARGET: queues})


@pytest.fixture
def split():
    train = make_tickets({"Technical Support": 24, "Billing and Payments": 16})
    test = make_tickets({"Technical Support": 6, "Billing and Payments": 4})
    return train, test


def test_baselines_run_and_return_valid_scores(split):
    scores = evaluate_baselines(*split)

    assert scores.index.tolist() == list(STRATEGIES)
    assert scores.columns.tolist() == ["f1_macro", "accuracy"]
    assert scores.notna().all().all()
    assert ((scores >= 0) & (scores <= 1)).all().all()


def test_most_frequent_matches_hand_computed_scores(split):
    scores = evaluate_baselines(*split).loc["most_frequent"]

    # Tout est prédit « Technical Support » : précision 0,6 et rappel 1, soit
    # un F1 de 0,75 ; l'autre classe a un F1 de 0. Macro = 0,75 / 2.
    assert scores["accuracy"] == pytest.approx(0.6)
    assert scores["f1_macro"] == pytest.approx(0.375)


def test_baselines_are_reproducible(split):
    pd.testing.assert_frame_equal(evaluate_baselines(*split), evaluate_baselines(*split))
