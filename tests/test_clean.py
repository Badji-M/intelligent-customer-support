import numpy as np
import pandas as pd
import pytest

from icsupport.preprocessing.clean import clean_text, filter_tickets


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_clean_text_missing_value_becomes_empty(missing):
    assert clean_text(missing) == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Account DISRUPTION", "account disruption"),
        (r"Dear Team,\n\nHelp", "dear team, help"),  # `\n` écrit en toutes lettres
        ("Dear Team,\r\nHelp", "dear team, help"),  # vrai retour à la ligne
        ("one<br>two<br/>three<BR />four", "one two three four"),
        ("  too   many\t spaces  ", "too many spaces"),
        (r" \n<br> ", ""),
        ("", ""),
    ],
)
def test_clean_text(text, expected):
    assert clean_text(text) == expected


def test_clean_text_keeps_anonymisation_markers():
    assert clean_text("Call <tel_num>, <name>") == "call <tel_num>, <name>"


def test_clean_text_is_idempotent():
    once = clean_text(r"Hello<br>\n  WORLD")
    assert clean_text(once) == once


def test_filter_tickets_keeps_language_and_drops_near_duplicates():
    body = "The analytics server crashes every morning during the scheduled backup"
    raw = pd.DataFrame(
        {
            "subject": ["Server crash", None, "Serverausfall", "Invoice"],
            "body": [
                body,
                f"Server crash<br>{body.upper()} again",  # reformulation du premier
                "Der Server stürzt jeden Morgen ab",
                "Please send me a copy of my last invoice",
            ],
            "language": ["en", "en", "de", "en"],
        }
    )
    before = raw.copy()

    tickets = filter_tickets(raw)

    assert tickets["subject"].tolist() == ["server crash", "invoice"]
    assert tickets["language"].eq("en").all()
    assert tickets.index.tolist() == [0, 1]
    pd.testing.assert_frame_equal(raw, before)  # l'entrée n'est pas modifiée


def test_filter_tickets_threshold_is_applied():
    raw = pd.DataFrame(
        {
            "subject": ["", ""],
            "body": ["printer broken office", "printer broken warehouse"],
            "language": ["en", "en"],
        }
    )
    assert len(filter_tickets(raw, threshold=0.99)) == 2
    assert len(filter_tickets(raw, threshold=0.10)) == 1
