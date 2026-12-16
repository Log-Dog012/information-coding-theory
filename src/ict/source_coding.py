"""Constructive source-coding algorithms and code checks."""

from __future__ import annotations

import heapq
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import count

_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_DUMMY = object()


@dataclass(frozen=True)
class _HuffmanNode:
    children: tuple[object, ...]


def _probabilities(probabilities: Mapping[Hashable, float]) -> dict[Hashable, float]:
    if not probabilities:
        raise ValueError("at least one source symbol is required")
    if any(p < 0 for p in probabilities.values()):
        raise ValueError("probabilities must be non-negative")
    total = float(sum(probabilities.values()))
    if total <= 0:
        raise ValueError("probabilities must have positive sum")
    return {s: float(p) / total for s, p in probabilities.items()}


def kraft_sum(lengths: Sequence[int], radix: int = 2) -> float:
    """Return sum(radix**(-length)) for a list of codeword lengths."""
    if radix < 2 or any(length < 0 for length in lengths):
        raise ValueError("radix must be >= 2 and lengths must be non-negative")
    return sum(radix ** (-length) for length in lengths)


def is_prefix_free(code: Mapping[Hashable, str]) -> bool:
    words = list(code.values())
    if any(word == "" for word in words) or len(set(words)) != len(words):
        return False
    ordered = sorted(words, key=len)
    return all(not longer.startswith(shorter)
               for i, shorter in enumerate(ordered)
               for longer in ordered[i + 1:])


def is_instantaneous(code: Mapping[Hashable, str]) -> bool:
    """An instantaneous code is exactly a prefix-free code."""
    return is_prefix_free(code)


def sardinas_patterson(codewords: Sequence[str]) -> bool:
    """Test unique decodability using the Sardinas-Patterson procedure.

    Returns True exactly when the code is uniquely decodable.
    """
    words = set(codewords)
    if not words or "" in words:
        return False
    if len(words) != len(codewords):
        return False

    def left_quotient(prefixes: set[str], strings: set[str]) -> set[str]:
        out: set[str] = set()
        for prefix in prefixes:
            for string in strings:
                if string.startswith(prefix):
                    out.add(string[len(prefix):])
        return out

    # S_1 = C^{-1}C, with equal codewords omitted at this first stage.
    current = {
        b[len(a):]
        for a in words for b in words
        if a != b and b.startswith(a)
    }
    seen: set[frozenset[str]] = set()
    while current:
        if "" in current:
            return False
        frozen = frozenset(current)
        if frozen in seen:
            return True
        seen.add(frozen)
        current = left_quotient(words, current) | left_quotient(current, words)
    return True


def canonical_prefix_code(
    lengths: Mapping[Hashable, int], radix: int = 2
) -> dict[Hashable, str]:
    """Construct a canonical radix-r prefix code from feasible lengths."""
    if radix < 2 or not lengths:
        raise ValueError("radix must be >= 2 and lengths must be non-empty")
    if radix > len(_DIGITS):
        raise ValueError(f"radix must be <= {len(_DIGITS)} for string output")
    if any(not isinstance(n, int) or n < 1 for n in lengths.values()):
        raise ValueError("all codeword lengths must be positive integers")
    if kraft_sum(list(lengths.values()), radix) > 1 + 1e-12:
        raise ValueError("lengths violate Kraft's inequality")

    ordered = sorted(lengths.items(), key=lambda item: (item[1], str(item[0])))
    result: dict[Hashable, str] = {}
    code_value = 0
    previous_length = ordered[0][1]
    for index, (symbol, length) in enumerate(ordered):
        if index:
            code_value *= radix ** (length - previous_length)
        if code_value >= radix ** length:
            raise ValueError("no prefix code exists for these lengths")
        value = code_value
        digits = [0] * length
        for pos in range(length - 1, -1, -1):
            digits[pos] = value % radix
            value //= radix
        result[symbol] = "".join(_DIGITS[d] for d in digits)
        code_value += 1
        previous_length = length
    return result


def shannon_code(
    probabilities: Mapping[Hashable, float], radix: int = 2
) -> dict[Hashable, str]:
    """Construct Shannon codewords from symbol probabilities."""
    if radix < 2 or radix > len(_DIGITS):
        raise ValueError("unsupported radix")
    p = _probabilities(probabilities)
    ordered = sorted(p.items(), key=lambda item: (-item[1], str(item[0])))
    result: dict[Hashable, str] = {}
    cumulative = Fraction(0, 1)
    for symbol, probability in ordered:
        if probability == 0:
            raise ValueError("Shannon code requires strictly positive probabilities")
        length = max(1, math.ceil(-math.log(probability, radix) - 1e-14))
        exact_p = Fraction(str(probabilities[symbol]))
        # Use the original scale-independent probability distribution.
        total_exact = sum(Fraction(str(v)) for v in probabilities.values())
        exact_p /= total_exact
        value = (cumulative.numerator * (radix ** length)) // cumulative.denominator
        digits = [0] * length
        for pos in range(length - 1, -1, -1):
            digits[pos] = value % radix
            value //= radix
        result[symbol] = "".join(_DIGITS[d] for d in digits)
        cumulative += exact_p
    return result


def shannon_fano_code(
    probabilities: Mapping[Hashable, float]
) -> dict[Hashable, str]:
    """Construct a binary Shannon-Fano code by recursive probability splits."""
    p = _probabilities(probabilities)
    if any(value <= 0 for value in p.values()):
        raise ValueError("Shannon-Fano coding requires positive probabilities")
    ordered = sorted(p.items(), key=lambda item: (-item[1], str(item[0])))
    result: dict[Hashable, str] = {}

    def split(items: list[tuple[Hashable, float]], prefix: str) -> None:
        if len(items) == 1:
            result[items[0][0]] = prefix or "0"
            return
        total = sum(prob for _, prob in items)
        running = 0.0
        best_index = 1
        best_gap = float("inf")
        for i in range(1, len(items)):
            running += items[i - 1][1]
            gap = abs(total - 2 * running)
            if gap < best_gap:
                best_gap, best_index = gap, i
        split(items[:best_index], prefix + "0")
        split(items[best_index:], prefix + "1")

    split(ordered, "")
    return result


def huffman_code(
    probabilities: Mapping[Hashable, float], radix: int = 2
) -> dict[Hashable, str]:
    """Construct an optimal r-ary Huffman code.

    Ties are resolved deterministically using insertion order and symbol text.
    Dummy leaves required by the r-ary algorithm are omitted from the result.
    """
    if radix < 2 or radix > len(_DIGITS):
        raise ValueError("unsupported radix")
    p = _probabilities(probabilities)
    if any(value <= 0 for value in p.values()):
        raise ValueError("Huffman coding requires positive probabilities")
    if len(p) == 1:
        return {next(iter(p)): "0"}

    serial = count()
    heap: list[tuple[float, int, object]] = []
    for symbol, probability in p.items():
        heapq.heappush(heap, (probability, next(serial), symbol))
    remainder = (len(heap) - 1) % (radix - 1)
    if remainder:
        for _ in range((radix - 1) - remainder):
            heapq.heappush(heap, (0.0, next(serial), _DUMMY))

    while len(heap) > 1:
        children = [heapq.heappop(heap) for _ in range(radix)]
        weight = sum(child[0] for child in children)
        node = _HuffmanNode(tuple(child[2] for child in children))
        heapq.heappush(heap, (weight, next(serial), node))

    root = heap[0][2]
    result: dict[Hashable, str] = {}

    def visit(node: object, prefix: str) -> None:
        if isinstance(node, _HuffmanNode):
            for digit, child in enumerate(node.children):
                visit(child, prefix + _DIGITS[digit])
        elif node is not _DUMMY:
            result[node] = prefix or "0"

    visit(root, "")
    return result


def encode_symbols(symbols: Sequence[Hashable], code: Mapping[Hashable, str]) -> str:
    """Encode a symbol sequence with a prefix code."""
    try:
        return "".join(code[symbol] for symbol in symbols)
    except KeyError as exc:
        raise ValueError(f"symbol {exc.args[0]!r} is not in the code") from exc


def decode_symbols(bits: str, code: Mapping[Hashable, str]) -> list[Hashable]:
    """Decode a bit/radix string using a prefix code."""
    if not is_prefix_free(code):
        raise ValueError("decoder requires a prefix-free code")
    reverse = {word: symbol for symbol, word in code.items()}
    output: list[Hashable] = []
    buffer = ""
    for digit in bits:
        buffer += digit
        if buffer in reverse:
            output.append(reverse[buffer])
            buffer = ""
        elif not any(word.startswith(buffer) for word in reverse):
            raise ValueError(f"invalid code sequence near {buffer!r}")
    if buffer:
        raise ValueError("incomplete codeword at end of input")
    return output
