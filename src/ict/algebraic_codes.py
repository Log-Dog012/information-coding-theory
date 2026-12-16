"""Constructive cyclic, BCH and Reed-Solomon code algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .finite_field import FiniteField


def _trim(poly: Iterable[int]) -> list[int]:
    out = list(poly)
    while out and out[-1] == 0:
        out.pop()
    return out


def _padd(a: Sequence[int], b: Sequence[int], field: FiniteField) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        x = a[i] if i < len(a) else 0
        y = b[i] if i < len(b) else 0
        out[i] = field.add(x, y)
    return _trim(out)


def _psub(a: Sequence[int], b: Sequence[int], field: FiniteField) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        x = a[i] if i < len(a) else 0
        y = b[i] if i < len(b) else 0
        out[i] = field.sub(x, y)
    return _trim(out)


def _pmul(a: Sequence[int], b: Sequence[int], field: FiniteField) -> list[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = field.add(out[i + j], field.mul(x, y))
    return _trim(out)


def _pdivmod(a: Sequence[int], b: Sequence[int], field: FiniteField) -> tuple[list[int], list[int]]:
    remainder = _trim(a)
    divisor = _trim(b)
    if not divisor:
        raise ZeroDivisionError("polynomial division by zero")
    quotient = [0] * max(0, len(remainder) - len(divisor) + 1)
    inverse_lead = field.inv(divisor[-1])
    while remainder and len(remainder) >= len(divisor):
        shift = len(remainder) - len(divisor)
        factor = field.mul(remainder[-1], inverse_lead)
        quotient[shift] = factor
        for i, coefficient in enumerate(divisor):
            remainder[i + shift] = field.sub(
                remainder[i + shift], field.mul(factor, coefficient)
            )
        remainder = _trim(remainder)
    return _trim(quotient), remainder


def _peval(poly: Sequence[int], x: int, field: FiniteField) -> int:
    value = 0
    for coefficient in reversed(poly):
        value = field.add(field.mul(value, x), coefficient)
    return value


def _pgcd(a: Sequence[int], b: Sequence[int], field: FiniteField) -> list[int]:
    left, right = _trim(a), _trim(b)
    while right:
        _, remainder = _pdivmod(left, right, field)
        left, right = right, remainder
    if not left:
        return []
    inverse = field.inv(left[-1])
    return [field.mul(value, inverse) for value in left]


def _poly_mul_base(a: Sequence[int], b: Sequence[int], p: int) -> list[int]:
    out = [0] * max(0, len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = (out[i + j] + x * y) % p
    return _trim(out)


def minimal_polynomial(
    field: FiniteField, exponent: int, primitive_element: int | None = None
) -> list[int]:
    """Minimal polynomial over GF(p) of alpha**exponent in GF(p^m).

    The returned coefficient list is low-degree first and lies in GF(p).
    """
    alpha = primitive_element if primitive_element is not None else field.primitive_element()
    n = field.order - 1
    exponent %= n
    exponents: list[int] = []
    current = exponent
    while current not in exponents:
        exponents.append(current)
        current = (current * field.p) % n
    roots = [field.pow(alpha, e) for e in exponents]
    polynomial = [field.one]
    for root in roots:
        # Multiply by (X - root).
        updated = [field.zero] * (len(polynomial) + 1)
        for i, coefficient in enumerate(polynomial):
            updated[i] = field.add(updated[i], field.neg(field.mul(root, coefficient)))
            updated[i + 1] = field.add(updated[i + 1], coefficient)
        polynomial = updated
    result: list[int] = []
    for coefficient in polynomial:
        if coefficient >= field.p:
            raise ArithmeticError("Frobenius conjugate product did not descend to GF(p)")
        result.append(coefficient)
    return _trim(result)


def _binary_poly_mul(a: int, b: int) -> int:
    result = 0
    while b:
        if b & 1:
            result ^= a
        a <<= 1
        b >>= 1
    return result


def _binary_poly_mod(a: int, modulus: int) -> int:
    degree = modulus.bit_length() - 1
    while a.bit_length() - 1 >= degree:
        a ^= modulus << ((a.bit_length() - 1) - degree)
    return a


def _binary_poly_divmod(a: int, modulus: int) -> tuple[int, int]:
    quotient = 0
    degree = modulus.bit_length() - 1
    remainder = a
    while remainder and remainder.bit_length() - 1 >= degree:
        shift = remainder.bit_length() - 1 - degree
        quotient ^= 1 << shift
        remainder ^= modulus << shift
    return quotient, remainder


def berlekamp_massey(field: FiniteField, sequence: Sequence[int]) -> list[int]:
    """Return the shortest connection polynomial for a field sequence."""
    n = len(sequence)
    c = [field.zero] * (n + 1)
    b_poly = [field.zero] * (n + 1)
    c[0] = b_poly[0] = field.one
    length, shift, previous_discrepancy = 0, 1, field.one

    for index in range(n):
        discrepancy = sequence[index]
        for i in range(1, length + 1):
            discrepancy = field.add(
                discrepancy, field.mul(c[i], sequence[index - i])
            )
        if discrepancy == 0:
            shift += 1
            continue
        old_c = c[:]
        scale = field.div(discrepancy, previous_discrepancy)
        for i in range(n + 1 - shift):
            if b_poly[i] != 0:
                c[i + shift] = field.sub(
                    c[i + shift], field.mul(scale, b_poly[i])
                )
        if 2 * length <= index:
            length = index + 1 - length
            b_poly = old_c
            previous_discrepancy = discrepancy
            shift = 1
        else:
            shift += 1
    return _trim(c[: length + 1])


def _solve_field_system(
    matrix: Sequence[Sequence[int]], rhs: Sequence[int], field: FiniteField
) -> list[int]:
    """Solve a square linear system over GF(q) by Gaussian elimination."""
    n = len(rhs)
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("coefficient matrix must be square")
    augmented = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for column in range(n):
        pivot = next((r for r in range(column, n) if augmented[r][column] != 0), None)
        if pivot is None:
            raise ValueError("singular error-magnitude system")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        inverse = field.inv(augmented[column][column])
        augmented[column] = [field.mul(x, inverse) for x in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    field.sub(augmented[row][j], field.mul(factor, augmented[column][j]))
                    for j in range(n + 1)
                ]
    return [augmented[i][-1] for i in range(n)]


def _decode_cyclic_errors(
    received: Sequence[int],
    field: FiniteField,
    alpha: int,
    first_root: int,
    parity_symbols: int,
    max_errors: int,
) -> tuple[list[int], list[int]]:
    n = len(received)
    syndromes = [
        _peval(received, field.pow(alpha, first_root + j), field)
        for j in range(parity_symbols)
    ]
    if not any(syndromes):
        return list(received), []
    locator = berlekamp_massey(field, syndromes[: 2 * max_errors])
    errors = len(locator) - 1
    if errors == 0 or errors > max_errors:
        raise ValueError("received word has too many errors to correct")
    positions = [
        i for i in range(n)
        if _peval(locator, field.pow(alpha, -i), field) == 0
    ]
    if len(positions) != errors:
        raise ValueError("error-locator polynomial has an invalid number of roots")
    vandermonde = [
        [field.pow(alpha, (first_root + row) * position) for position in positions]
        for row in range(errors)
    ]
    amplitudes = _solve_field_system(vandermonde, syndromes[:errors], field)
    corrected = list(received)
    for position, amplitude in zip(positions, amplitudes):
        corrected[position] = field.sub(corrected[position], amplitude)
    check = [
        _peval(corrected, field.pow(alpha, first_root + j), field)
        for j in range(parity_symbols)
    ]
    if any(check):
        raise ValueError("decoding failed: corrected word is not a codeword")
    return corrected, positions


@dataclass(frozen=True)
class DecodeResult:
    codeword: tuple[int, ...]
    error_positions: tuple[int, ...]


class CyclicCode:
    """A q-ary cyclic code specified by its generator polynomial."""

    def __init__(self, field: FiniteField, length: int, generator: Sequence[int]):
        self.field = field
        self.n = length
        self.generator = _trim(generator)
        if self.n <= 0 or not self.generator:
            raise ValueError("invalid cyclic-code parameters")
        if self.generator[-1] != field.one:
            raise ValueError("generator polynomial must be monic")
        self.k = self.n - (len(self.generator) - 1)
        if self.k <= 0:
            raise ValueError("generator polynomial degree must be less than n")
        x_to_n_minus_one = [field.neg(field.one)] + [field.zero] * (self.n - 1) + [field.one]
        if _pdivmod(x_to_n_minus_one, self.generator, field)[1]:
            raise ValueError("generator polynomial must divide X^n - 1")

    @property
    def parameters(self) -> tuple[int, int]:
        return self.n, self.k

    def encode(self, message: Sequence[int]) -> list[int]:
        if len(message) != self.k or any(not 0 <= x < self.field.order for x in message):
            raise ValueError("message must contain k field symbols")
        shifted = [self.field.zero] * (len(self.generator) - 1) + list(message)
        _, remainder = _pdivmod(shifted, self.generator, self.field)
        codeword = shifted[:]
        for i, value in enumerate(remainder):
            codeword[i] = self.field.sub(codeword[i], value)
        return codeword

    def is_codeword(self, word: Sequence[int]) -> bool:
        if len(word) != self.n:
            return False
        return not _pdivmod(word, self.generator, self.field)[1]

    def generator_matrix(self) -> list[list[int]]:
        """Return the standard shifted-generator matrix over GF(q)."""
        matrix = [[self.field.zero] * self.n for _ in range(self.k)]
        for shift in range(self.k):
            for degree, coefficient in enumerate(self.generator):
                matrix[shift][shift + degree] = coefficient
        return matrix

    def linear_code(self):
        """Return this cyclic code as a generic q-ary linear-code object."""
        from .linear_codes import QaryLinearCode
        return QaryLinearCode(self.field, self.generator_matrix())

    def parity_check_matrix(self) -> list[list[int]]:
        return self.linear_code().parity_check_matrix()

    def minimum_distance(self, max_dimension: int = 10) -> int:
        return self.linear_code().minimum_distance(max_dimension=max_dimension)

    def syndrome(self, received: Sequence[int]) -> tuple[int, ...]:
        return self.linear_code().syndrome(received)


class BCHCode:
    """Primitive binary BCH code of length 2^m-1."""

    def __init__(
        self,
        field: FiniteField,
        designed_distance: int,
        first_root: int = 1,
        primitive_element: int | None = None,
    ):
        if field.p != 2:
            raise ValueError("binary BCH construction requires a field of characteristic 2")
        if designed_distance < 2:
            raise ValueError("designed distance must be at least 2")
        self.field = field
        self.n = field.order - 1
        if designed_distance > self.n:
            raise ValueError("designed distance must not exceed the code length")
        self.delta = designed_distance
        self.first_root = first_root
        self.alpha = primitive_element if primitive_element is not None else field.primitive_element()
        if not field.is_primitive(self.alpha):
            raise ValueError("primitive_element must generate the multiplicative group")
        factors: list[int] = []
        seen: set[tuple[int, ...]] = set()
        for exponent in range(first_root, first_root + designed_distance - 1):
            minimal = tuple(minimal_polynomial(field, exponent, self.alpha))
            if minimal not in seen:
                seen.add(minimal)
                factor = sum((coefficient & 1) << i for i, coefficient in enumerate(minimal))
                factors.append(factor)
        generator = 1
        for factor in factors:
            generator = _binary_poly_mul(generator, factor)
        if generator.bit_length() - 1 >= self.n:
            raise ValueError("designed distance produces a generator of degree >= n")
        self.generator_polynomial = generator
        self.k = self.n - (generator.bit_length() - 1)
        self.max_errors = (designed_distance - 1) // 2
        self.factors = tuple(factors)

    @property
    def parameters(self) -> tuple[int, int, int]:
        return self.n, self.k, self.delta

    def encode(self, message: int | Sequence[int]) -> int:
        if isinstance(message, int):
            value = message
        else:
            bits = [int(x) for x in message]
            if len(bits) != self.k or any(x not in (0, 1) for x in bits):
                raise ValueError("message must contain exactly k bits")
            value = sum(bit << i for i, bit in enumerate(bits))
        return _binary_cyclic_encode(value, self.generator_polynomial, self.n, self.k)

    def syndromes(self, word: int, count: int | None = None) -> tuple[int, ...]:
        count = count if count is not None else max(0, 2 * self.max_errors)
        values = []
        for j in range(count):
            root = self.field.pow(self.alpha, self.first_root + j)
            value = self.field.zero
            power = self.field.one
            for i in range(self.n):
                if (word >> i) & 1:
                    value = self.field.add(value, power)
                power = self.field.mul(power, root)
            values.append(value)
        return tuple(values)

    def generator_matrix(self) -> list[int]:
        """Return binary generator rows as integer bit masks."""
        return [self.generator_polynomial << shift for shift in range(self.k)]

    def linear_code(self):
        from .linear_codes import LinearCode
        return LinearCode(self.generator_matrix(), self.n)

    def parity_check_matrix(self) -> list[int]:
        return self.linear_code().parity_check_matrix()

    def minimum_distance(self, max_dimension: int = 24) -> int:
        return self.linear_code().minimum_distance(max_dimension=max_dimension)

    def decode(self, received: int) -> DecodeResult:
        if received < 0 or received >= (1 << self.n):
            raise ValueError("received word must fit in n bits")
        if self.max_errors == 0:
            if any(self.syndromes(received, self.delta - 1)):
                raise ValueError("this BCH code has no guaranteed error-correction capability")
            return DecodeResult(tuple((received >> i) & 1 for i in range(self.n)), ())
        corrected, positions = _decode_cyclic_errors(
            [(received >> i) & 1 for i in range(self.n)],
            self.field,
            self.alpha,
            self.first_root,
            self.delta - 1,
            self.max_errors,
        )
        word = sum(bit << i for i, bit in enumerate(corrected))
        return DecodeResult(tuple((word >> i) & 1 for i in range(self.n)), tuple(positions))


def _binary_cyclic_encode(message: int, generator: int, n: int, k: int) -> int:
    if message < 0 or message >= (1 << k):
        raise ValueError("message must fit in k bits")
    shifted = message << (n - k)
    remainder = _binary_poly_mod(shifted, generator)
    return shifted ^ remainder


class ReedSolomonCode:
    """Primitive cyclic Reed-Solomon code over GF(q), length q-1."""

    def __init__(
        self,
        field: FiniteField,
        designed_distance: int,
        first_root: int = 0,
        primitive_element: int | None = None,
    ):
        if designed_distance < 2 or designed_distance > field.order - 1:
            raise ValueError("designed distance must satisfy 2 <= delta <= q-1")
        self.field = field
        self.n = field.order - 1
        self.delta = designed_distance
        self.first_root = first_root
        self.alpha = primitive_element if primitive_element is not None else field.primitive_element()
        if not field.is_primitive(self.alpha):
            raise ValueError("primitive_element must generate the multiplicative group")
        generator = [field.one]
        for exponent in range(first_root, first_root + designed_distance - 1):
            root = field.pow(self.alpha, exponent)
            generator = _pmul(generator, [field.neg(root), field.one], field)
        self.cyclic_code = CyclicCode(field, self.n, generator)
        self.k = self.cyclic_code.k
        self.max_errors = (designed_distance - 1) // 2

    @property
    def parameters(self) -> tuple[int, int, int]:
        return self.n, self.k, self.delta

    @property
    def generator_polynomial(self) -> tuple[int, ...]:
        return tuple(self.cyclic_code.generator)

    def encode(self, message: Sequence[int]) -> list[int]:
        return self.cyclic_code.encode(message)

    def generator_matrix(self) -> list[list[int]]:
        return self.cyclic_code.generator_matrix()

    def parity_check_matrix(self) -> list[list[int]]:
        return self.cyclic_code.parity_check_matrix()

    def linear_code(self):
        return self.cyclic_code.linear_code()

    def syndromes(self, word: Sequence[int]) -> tuple[int, ...]:
        if len(word) != self.n:
            raise ValueError("word length must equal n")
        return tuple(
            _peval(word, self.field.pow(self.alpha, self.first_root + j), self.field)
            for j in range(self.delta - 1)
        )

    def decode(self, received: Sequence[int]) -> DecodeResult:
        if len(received) != self.n or any(not 0 <= x < self.field.order for x in received):
            raise ValueError("received word must contain n field symbols")
        if self.max_errors == 0:
            if any(self.syndromes(received)):
                raise ValueError("this Reed-Solomon code has no guaranteed error-correction capability")
            return DecodeResult(tuple(received), ())
        corrected, positions = _decode_cyclic_errors(
            received, self.field, self.alpha, self.first_root,
            self.delta - 1, self.max_errors
        )
        return DecodeResult(tuple(corrected), tuple(positions))


def primitive_binary_bch(m: int, designed_distance: int) -> BCHCode:
    """Convenience constructor; finds a primitive polynomial for GF(2^m)."""
    modulus = find_primitive_polynomial(2, m)
    return BCHCode(FiniteField(2, modulus), designed_distance)


def find_primitive_polynomial(p: int, degree: int) -> list[int]:
    """Find the first monic primitive polynomial of the requested degree."""
    if degree < 1:
        raise ValueError("degree must be positive")
    for lower in range(p ** degree):
        candidate = [(lower // (p ** i)) % p for i in range(degree)] + [1]
        if not _is_irreducible_candidate(candidate, p):
            continue
        field = FiniteField(p, candidate)
        alpha = p if degree > 1 else (-candidate[0]) % p
        if field.is_primitive(alpha):
            return candidate
    raise RuntimeError("no primitive polynomial found")


def _is_irreducible_candidate(candidate: Sequence[int], p: int) -> bool:
    from .finite_field import is_irreducible
    return is_irreducible(candidate, p)


def _prime_factors(n: int) -> list[int]:
    result = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            result.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        result.append(n)
    return result


def binary_goppa_code(
    field: FiniteField,
    goppa_polynomial: Sequence[int],
    support: Sequence[int] | None = None,
):
    """Construct a binary Goppa code as a binary linear code.

    ``field`` must be GF(2^m). The support is a list of distinct field
    elements at which the Goppa polynomial is non-zero. If omitted, all
    elements not roots of the polynomial are used.

    The parity-check equations are expanded from GF(2^m) to GF(2) using the
    polynomial basis of ``field``.
    """
    from .linear_codes import LinearCode, _nullspace_gf2

    if field.p != 2:
        raise ValueError("binary Goppa codes require a field of characteristic 2")
    g = _trim(goppa_polynomial)
    if len(g) < 2:
        raise ValueError("Goppa polynomial must have positive degree")
    if support is None:
        support_values = [a for a in range(field.order) if _peval(g, a, field) != 0]
    else:
        support_values = [int(a) for a in support]
    if len(set(support_values)) != len(support_values):
        raise ValueError("support elements must be distinct")
    if any(not 0 <= a < field.order for a in support_values):
        raise ValueError("support element is not in the field")
    if any(_peval(g, a, field) == 0 for a in support_values):
        raise ValueError("Goppa polynomial must be non-zero on the support")
    if not support_values:
        raise ValueError("support must not be empty")

    degree = len(g) - 1
    derivative = [field.mul(field.element([i % field.p]), g[i])
                  for i in range(1, len(g))]
    if len(_pgcd(g, derivative, field)) > 1:
        raise ValueError("binary Goppa polynomial must be square-free")
    columns: list[list[int]] = []
    for a in support_values:
        inverse = field.inv(_peval(g, a, field))
        powers = [field.one]
        for _ in range(1, degree):
            powers.append(field.mul(powers[-1], a))
        columns.append([field.mul(power, inverse) for power in powers])

    parity_rows: list[int] = []
    for power_index in range(degree):
        for basis_index in range(field.m):
            row = 0
            for column_index, column in enumerate(columns):
                coefficient = (column[power_index] // (field.p ** basis_index)) % field.p
                if coefficient:
                    row |= 1 << column_index
            parity_rows.append(row)
    generator_rows = _nullspace_gf2(parity_rows, len(support_values))
    code = LinearCode(generator_rows, len(support_values))
    # Attach construction data without introducing a second code abstraction.
    code.goppa_field = field
    code.goppa_polynomial = tuple(g)
    code.goppa_degree = degree
    code.support = tuple(support_values)
    code.expanded_parity_check = tuple(parity_rows)
    return code


def quadratic_residue_code(prime_length: int, extended: bool = False):
    """Construct a binary quadratic-residue code of prime length.

    The implementation uses the standard cyclic construction for primes
    p == +/-1 (mod 8), where 2 has order (p-1)/2 modulo p. The optional
    extension appends an overall parity coordinate.
    """
    from .linear_codes import LinearCode, _cyclic_encode_bits, _parity

    p = int(prime_length)
    if p < 3 or p % 2 == 0:
        raise ValueError("prime_length must be an odd prime")
    for divisor in range(2, int(p**0.5) + 1):
        if p % divisor == 0:
            raise ValueError("prime_length must be prime")
    if p % 8 not in (1, 7):
        raise ValueError("binary quadratic-residue construction requires p = +/-1 mod 8")

    order = 1
    value = 2 % p
    while value != 1:
        value = (2 * value) % p
        order += 1
    if order != (p - 1) // 2:
        raise ValueError("2 must have order (p-1)/2 modulo p for this construction")

    modulus = find_primitive_polynomial(2, order)
    field = FiniteField(2, modulus)
    alpha = field.primitive_element()
    exponent_step = (field.order - 1) // p
    residues = {pow(i, 2, p) for i in range(1, p)}

    factors: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for residue in sorted(residues):
        factor = tuple(minimal_polynomial(field, exponent_step * residue, alpha))
        if factor not in seen:
            seen.add(factor)
            factors.append(factor)
    generator = 1
    for factor in factors:
        generator = _binary_poly_mul(
            generator,
            sum((coefficient & 1) << i for i, coefficient in enumerate(factor)),
        )
    degree = generator.bit_length() - 1
    if degree != (p - 1) // 2:
        raise ArithmeticError("unexpected quadratic-residue generator degree")
    k = p - degree
    rows = [_cyclic_encode_bits(1 << i, generator, p) for i in range(k)]
    n = p
    if extended:
        rows = [row | (_parity(row) << p) for row in rows]
        n += 1
    code = LinearCode(rows, n)
    code.generator_polynomial = generator
    code.quadratic_residues = tuple(sorted(residues))
    return code
