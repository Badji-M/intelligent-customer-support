"""Tests du split sur des tickets factices : data/raw/ n'existe pas en CI."""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from icsupport.config import SIMILARITY_THRESHOLD, TARGET, TEST_SIZE, TEXT_COLUMNS
from icsupport.preprocessing.clean import filter_tickets
from icsupport.preprocessing.split import load_split, split_and_save

QUEUE_SIZES = {"Technical Support": 100, "Billing and Payments": 40, "General Inquiry": 10}


def full_text(df):
    return df[list(TEXT_COLUMNS)].agg(" ".join, axis=1)


def max_similarity(train, test):
    """Plus forte similarité cosinus TF-IDF entre un ticket de train et un de test."""
    vectorizer = TfidfVectorizer().fit(pd.concat([full_text(train), full_text(test)]))
    return (vectorizer.transform(full_text(train)) @ vectorizer.transform(full_text(test)).T).max()


@pytest.fixture
def raw():
    """150 tickets anglais distincts, chacun suivi d'une reformulation, et 20 allemands."""
    rng = np.random.default_rng(0)
    vocabulary = np.array([f"word{i}" for i in range(400)])
    rows = []
    for queue, size in QUEUE_SIZES.items():
        for i in range(size):
            body = " ".join(rng.choice(vocabulary, size=20, replace=False))
            subject = None if i % 5 == 0 else "Help"
            rows.append((subject, body, "Reply", queue, "en"))
            rows.append((subject, f"{body.upper()}<br>please", "Reply", queue, "en"))
    rows += [("Hilfe", f"nachricht nummer{i}", "Antwort", "IT Support", "de") for i in range(20)]
    return pd.DataFrame(rows, columns=["subject", "body", "answer", TARGET, "language"])


@pytest.fixture
def tickets(raw):
    return filter_tickets(raw)


def test_no_leakage_between_train_and_test(raw, tickets, tmp_path):
    train, test = split_and_save(tickets, processed_dir=tmp_path)

    assert set(full_text(train)).isdisjoint(full_text(test))
    assert max_similarity(train, test) < SIMILARITY_THRESHOLD

    # Contrôle : sans dédoublonnage, le même split contient bien des fuites.
    english = raw[raw["language"] == "en"].fillna({"subject": ""})
    leaky_train, leaky_test = split_and_save(english, processed_dir=tmp_path / "leaky")
    assert max_similarity(leaky_train, leaky_test) >= SIMILARITY_THRESHOLD


def test_split_keeps_every_ticket_once(tickets, tmp_path):
    train, test = split_and_save(tickets, processed_dir=tmp_path)

    assert len(tickets) == sum(QUEUE_SIZES.values())
    assert len(test) == round(len(tickets) * TEST_SIZE)
    assert sorted(pd.concat([train, test])["body"]) == sorted(tickets["body"])


def test_split_is_stratified(tickets, tmp_path):
    train, test = split_and_save(tickets, processed_dir=tmp_path)

    for queue, size in QUEUE_SIZES.items():
        assert (test[TARGET] == queue).sum() == round(size * TEST_SIZE)
        assert (train[TARGET] == queue).sum() == size - round(size * TEST_SIZE)


def test_split_is_reproducible(tickets, tmp_path):
    first = split_and_save(tickets, processed_dir=tmp_path / "a")
    second = split_and_save(tickets, processed_dir=tmp_path / "b")
    for left, right in zip(first, second):
        pd.testing.assert_frame_equal(left, right)


def test_load_split_returns_what_was_saved(tickets, tmp_path):
    saved = split_and_save(tickets, processed_dir=tmp_path)
    loaded = load_split(tmp_path)

    assert (saved[0]["subject"] == "").any()  # les objets vides doivent survivre au CSV
    for left, right in zip(saved, loaded):
        pd.testing.assert_frame_equal(left, right)


def test_load_split_without_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="icsupport.preprocessing.split"):
        load_split(tmp_path)
