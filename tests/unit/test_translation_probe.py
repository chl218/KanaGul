import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from translation_probe import (  # noqa: E402
    group_units,
    is_english_lyric,
    match_captions,
    normalize,
    parse_bilingual,
    validate_judge_reply,
)

SAMPLE = """\
alpha one
first meaning

beta two
second meaning
Hello there
Hello there

gamma three
third meaning
"""


def test_parse_bilingual_pairs_across_blocks():
    pairs = parse_bilingual(SAMPLE)
    assert [(p.native, p.english) for p in pairs] == [
        ("alpha one", "first meaning"),
        ("beta two", "second meaning"),
        ("Hello there", "Hello there"),
        ("gamma three", "third meaning"),
    ]


def test_parse_bilingual_handles_bom_crlf_and_odd_block():
    text = "\ufeffone\r\nuno\r\ntwo\r\n\r\nthree\r\ntres\r\n"
    pairs = parse_bilingual(text)
    assert [(p.native, p.english) for p in pairs] == [("one", "uno"), ("three", "tres")]


def test_english_lyric_pairs_are_detected():
    pairs = parse_bilingual(SAMPLE)
    assert [is_english_lyric(p) for p in pairs] == [False, False, True, False]


def test_normalize_collapses_whitespace():
    assert normalize("  a \t b\u3000c ") == "a b c"


def test_match_exact_ignores_spacing_and_handles_repeats():
    pairs = parse_bilingual(SAMPLE)
    matches = match_captions(["beta  two", "alpha one", "beta two"], pairs)
    assert [(m.kind, m.pair_index) for m in matches] == [("exact", 1), ("exact", 0), ("exact", 1)]


def test_match_fuzzy_and_none():
    pairs = parse_bilingual(SAMPLE)
    matches = match_captions(["gamma threee", "zzzzzz qqqq"], pairs)
    assert (matches[0].kind, matches[0].pair_index) == ("fuzzy", 3)
    assert (matches[1].kind, matches[1].pair_index) == ("none", None)


def test_validate_judge_reply_strict():
    ok = '{"results":[{"n":1,"same":true,"reason":"x"},{"n":2,"same":false,"reason":"y"}]}'
    assert validate_judge_reply(ok, [1, 2]) == {1: (True, "x"), 2: (False, "y")}
    assert validate_judge_reply(ok, [1, 2, 3]) is None
    assert validate_judge_reply("nope", [1]) is None
    assert validate_judge_reply('{"results":[{"n":1,"same":"yes","reason":"x"}]}', [1]) is None


def test_match_caption_that_is_part_of_a_longer_pair_is_fuzzy():
    pairs = parse_bilingual("alpha one, beta two\ncombined meaning\n")
    matches = match_captions(["alpha one,", "beta two"], pairs)
    assert [(m.kind, m.pair_index) for m in matches] == [("fuzzy", 0), ("fuzzy", 0)]


def test_group_units_merges_consecutive_captions_of_one_pair_and_dedupes():
    pairs = parse_bilingual("a b c d\nmeaning one\n\ne f\nmeaning two\n\nHi\nHi\n")
    caps = ["a b", "c d", "e f", "Hi", "a b", "c d"]
    matches = match_captions(caps, pairs)
    units = group_units(caps, matches, pairs, ["O1", "O2", "O3", "O4", "O1", "O2"])
    assert [(u.pair_index, u.native, u.ours) for u in units] == [
        (0, "a b c d", "O1 O2"),
        (1, "e f", "O3"),
    ]
