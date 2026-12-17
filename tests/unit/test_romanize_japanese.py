import pytest

from kanagul.romanize.japanese import romaji


@pytest.mark.parametrize("src,expected", [
    ("東京", "tōkyō"), ("ありがとう", "arigatō"), ("高校", "kōkō"), ("大きい", "ōkii"),
    ("ラーメン", "rāmen"), ("思う", "omou"), ("言う", "iu"), ("私は", "watashi wa"),
    ("本を読む", "hon o yomu"), ("最後のキス", "saigo no kisu"),
    ("first love 東京", "first love tōkyō"),
])
def test_romaji(src, expected):
    assert romaji(src) == expected


def test_romaji_keeps_latin_case_and_spaces_it_from_japanese():
    assert romaji("Baby大好き") == "Baby daisuki"


def test_romaji_needs_no_network(monkeypatch):
    import socket

    from kanagul.romanize.japanese import _MacronCutlet

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    assert _MacronCutlet().romaji("東京", capitalize=False) == "Tōkyō"
