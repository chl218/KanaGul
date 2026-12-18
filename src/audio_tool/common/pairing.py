"""Pairing lyric lines with published lines by normalized native text (Task 5c)."""

from dataclasses import dataclass

from audio_tool.common.text import normalize_for_match

MAX_SPAN = 4


@dataclass
class Pairing:
    """For each LRC line, the indices of the published lines that cover it (None if none)."""

    spans: list[tuple[int, ...] | None]
    exact: int = 0
    fragments: int = 0
    joined: int = 0

    @property
    def matched(self) -> int:
        return self.exact + self.fragments + self.joined

    def values(self, published: list[str]) -> list[str | None]:
        return [None if sp is None else " ".join(published[k] for k in sp) for sp in self.spans]


def pair_by_native(lrc_natives: list[str], pub_natives: list[str]) -> Pairing:
    """Pair LRC lines with published lines by normalized native text.

    Per LRC line, in order: an exact key; else 2-4 consecutive LRC lines whose joined
    keys equal one whole published key (fragments, each gets that line); else a key
    equal to 2-4 consecutive published lines joined (it gets them joined). The longest
    span wins; mid-line substrings never match.
    """
    keys = [normalize_for_match(t) for t in lrc_natives]
    pub_keys = [normalize_for_match(t) for t in pub_natives]
    exact: dict[str, int] = {}
    for k, key in enumerate(pub_keys):
        if key:
            exact.setdefault(key, k)
    joins: dict[int, dict[str, int]] = {}
    for n in range(2, MAX_SPAN + 1):
        table = joins[n] = {}
        for k in range(len(pub_keys) - n + 1):
            window = pub_keys[k : k + n]
            if all(window):
                table.setdefault("".join(window), k)
    result = Pairing([None] * len(keys))
    i = 0
    while i < len(keys):
        if keys[i] in exact:
            result.spans[i] = (exact[keys[i]],)
            result.exact += 1
            i += 1
            continue
        for n in range(min(MAX_SPAN, len(keys) - i), 1, -1):
            window = keys[i : i + n]
            if all(window) and "".join(window) in exact:
                for j in range(i, i + n):
                    result.spans[j] = (exact["".join(window)],)
                result.fragments += n
                i += n
                break
        else:
            if keys[i]:
                for n in range(MAX_SPAN, 1, -1):
                    k = joins[n].get(keys[i])
                    if k is not None:
                        result.spans[i] = tuple(range(k, k + n))
                        result.joined += 1
                        break
            i += 1
    return result
