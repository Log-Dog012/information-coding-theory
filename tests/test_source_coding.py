from ict import (
    canonical_prefix_code, decode_symbols, encode_symbols, huffman_code,
    is_prefix_free, kraft_sum, sardinas_patterson, shannon_code,
    shannon_fano_code,
)


def test_huffman_round_trip_and_prefix_property():
    probabilities = {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1}
    code = huffman_code(probabilities)
    message = ["A", "D", "B", "A", "C"]
    assert is_prefix_free(code)
    assert decode_symbols(encode_symbols(message, code), code) == message


def test_ternary_huffman():
    code = huffman_code({"a": 0.5, "b": 0.25, "c": 0.15, "d": 0.1}, radix=3)
    assert is_prefix_free(code)
    assert all(set(word) <= set("012") for word in code.values())


def test_canonical_prefix_code():
    code = canonical_prefix_code({"a": 1, "b": 2, "c": 3, "d": 3})
    assert is_prefix_free(code)
    assert abs(kraft_sum([1, 2, 3, 3]) - 1.0) < 1e-12


def test_shannon_and_shannon_fano():
    probabilities = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
    for code in (shannon_code(probabilities), shannon_fano_code(probabilities)):
        assert is_prefix_free(code)
        message = list("abcdab")
        assert decode_symbols(encode_symbols(message, code), code) == message


def test_sardinas_patterson():
    assert sardinas_patterson(["0", "01", "11"])
    assert not sardinas_patterson(["0", "01", "10"])
