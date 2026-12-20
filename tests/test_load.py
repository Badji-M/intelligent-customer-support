import pytest

from icsupport.data.load import load_raw


def test_load_raw_requires_choice_when_several_files(tmp_path):
    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("subject,body\nx,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Plusieurs CSV"):
        load_raw(raw_dir=tmp_path)
    assert load_raw("a.csv", raw_dir=tmp_path).shape == (1, 2)


def test_load_raw_without_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(raw_dir=tmp_path)
