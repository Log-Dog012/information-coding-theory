# Information and Coding Theory — Computational Companion

A Python implementation of the **constructive algorithms** appearing in two
course textbooks:

1. Gareth A. Jones and J. Mary Jones, *Information and Coding Theory*,
   Springer Undergraduate Mathematics Series, 2000.
2. 沈世镒、陈鲁生：《信息论与编码理论》（第二版），科学出版社，2010。

The goal is to make the constructions executable and testable. Algorithms are
implemented directly in ordinary functions and classes: calling a constructor
returns the resulting code, field, or encoder. The implementation does **not**
require a verbose step-by-step trace interface. Intermediate mathematical
objects remain available as normal attributes when useful (for example, the
BCH generator polynomial).

This project implements algorithms, not a transcription of either textbook.
It does not copy textbook prose or exercise solutions.

## Implemented in the initial release

| Area | Implementations |
|---|---|
| Information measures | Entropy, joint entropy, conditional entropy, mutual information |
| Discrete memoryless channels | Blahut–Arimoto numerical capacity calculation |
| Source coding | Kraft sum, canonical prefix codes, Shannon, Shannon–Fano, binary/r-ary Huffman |
| Code properties | Prefix-free test, Sardinas–Patterson unique-decodability test, encode/decode |
| Finite fields | Polynomial arithmetic over GF(p), irreducibility test, GF(p^m) arithmetic, primitive elements |
| Linear block codes | Binary and q-ary generator/parity-check matrices, systematic encoding, coordinate equivalence, exhaustive distance, dual codes, standard arrays, syndrome and nearest-neighbour decoding |
| Classical code families | Hamming, binary Golay, Reed–Muller, Hadamard, quadratic-residue and binary Goppa constructions |
| Cyclic/algebraic codes | Cyclic encoding, minimal polynomials, primitive binary BCH construction and bounded-distance decoding, primitive cyclic Reed–Solomon construction and error correction |
| Convolutional codes | Rate-1/n encoder and hard-decision Viterbi decoder |
| Lossy source coding | Empirical Lloyd–Max scalar quantizer, finite-alphabet rate-distortion BA algorithm |

## Textbook-oriented coverage map

### Jones & Jones — *Information and Coding Theory*

| Sections | Implemented algorithms |
|---|---|
| §§1.2–1.6 | Sardinas–Patterson test, prefix/instantaneous-code checks, Kraft sum and canonical prefix-code construction |
| §§2.2–2.5 | Binary and r-ary Huffman coding |
| §3.4 | Shannon–Fano coding; entropy routines support the surrounding calculations |
| §§4.2–4.8 | Discrete-channel information quantities and numerical channel-capacity calculation |
| §§5.1, 5.3 | Nearest-neighbour decoding and Hamming distance |
| §§6.2–6.3, 6.6 | Classical code examples, minimum distance, Hadamard matrices and Hadamard codes |
| §§7.1–7.7 | Linear-code matrices, equivalence by coordinate permutation, Hamming/Golay codes, standard arrays and syndrome decoding |

The book explicitly does not cover cyclic codes; those are implemented from
the second textbook and standard algebraic coding constructions.

### 沈世镒、陈鲁生 —《信息论与编码理论》（第二版）

| Sections | Implemented algorithms |
|---|---|
| Chapter 2 | Entropy, joint/conditional entropy and mutual information calculations |
| §§3.2–3.4 | Prefix codes, instantaneous codes, Kraft construction and Huffman coding |
| §§4.2–4.5 | Discrete-channel models and numerical capacity calculations |
| §§5.4–5.6 | Polynomial arithmetic over GF(p), irreducibility, primitive polynomials and GF(p^m) arithmetic |
| Chapters 6–8 | Code parameters, binary/q-ary linear codes, systematic forms, Hamming codes and syndrome decoding |
| Chapter 9 | Cyclic-code construction, generator/parity-check matrices and encoding |
| Chapter 10 | BCH and Reed–Solomon construction, encoding and bounded-distance decoding |
| Chapter 11 | Golay, Reed–Muller, quadratic-residue and binary Goppa constructions |
| §§12.1–12.2 | Scalar quantisation, finite-alphabet rate-distortion computation and convolutional encoding/Viterbi decoding |

This is an algorithm-oriented companion, not a claim that every paragraph,
exercise, theorem or application in either book has been implemented.

## Installation

Python 3.10 or newer is required. The core package has no third-party runtime
dependencies.

```bash
python -m pip install -e ".[test]"
pytest
```

## Quick examples

### Huffman coding

```python
from ict import huffman_code, encode_symbols, decode_symbols

p = {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1}
code = huffman_code(p)
message = ["A", "D", "B", "A", "C"]
bits = encode_symbols(message, code)
assert decode_symbols(bits, code) == message
```

### A primitive binary BCH code

```python
from ict import FiniteField, BCHCode

# x^4 + x + 1 is primitive over GF(2).
field = FiniteField(2, [1, 1, 0, 0, 1])
code = BCHCode(field, designed_distance=5)
print(code.parameters)  # (15, 7, 5)

word = code.encode(0b1011011)
received = word ^ (1 << 2) ^ (1 << 9)  # two bit errors
result = code.decode(received)
assert result.codeword == tuple((word >> i) & 1 for i in range(code.n))
```

### Reed–Solomon coding

```python
from ict import FiniteField, ReedSolomonCode

field = FiniteField(2, [1, 1, 0, 0, 1])  # GF(16)
code = ReedSolomonCode(field, designed_distance=5)
word = code.encode([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
received = word.copy()
received[1] = field.add(received[1], 7)
received[8] = field.add(received[8], 5)
result = code.decode(received)
assert list(result.codeword) == word
```

### Hamming code

```python
from ict import hamming_code

code = hamming_code(3)  # [7, 4, 3]
word = code.encode([1, 0, 1, 1])
received = word ^ (1 << 5)
assert code.decode(received, max_weight=1) == word
```

## Conventions

- Polynomial coefficient arrays are **low-degree first**: `[a0, a1, ...]`
  represents `a0 + a1*x + ...`.
- Binary words represented as integers use bit `i` for the coefficient or
  coordinate at position `i` (least-significant bit first).
- Finite-field elements are integers whose base-p digits are coefficients in
  the polynomial basis determined by the supplied irreducible polynomial.
- BCH and Reed–Solomon constructors in this release are primitive, full-length
  cyclic constructions of length `q - 1`.
- Decoders report a failure when the received word is outside the guaranteed
  correction radius or the locator/magnitude checks fail. They do not promise
  to detect every possible beyond-radius error.

## Scope policy

The repository focuses on **constructive algorithms**: a routine must actually
produce a code, encoder, decoder, field operation, quantizer, or numerical
solution. Pure existence bounds and proof-only statements (for example, a
standalone Gilbert–Varshamov existence-bound calculator) are intentionally
outside the implementation scope.

## Development status

This is the initial `0.1.0` implementation. The test suite is being expanded
alongside the algorithms. Planned additions include soft-decision Viterbi
decoding, erasure decoding, and more textbook examples.

Run the end-to-end examples with:

```bash
PYTHONPATH=src python examples/quickstart.py
```
