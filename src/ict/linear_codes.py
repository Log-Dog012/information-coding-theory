"""Binary linear block codes and standard constructions."""

from __future__ import annotations

from itertools import combinations, product as cartesian_product
from math import comb
from typing import Iterable, Sequence


def hamming_weight(word: int) -> int:
    return int(word).bit_count()


def hamming_distance(a: int, b: int) -> int:
    return hamming_weight(a ^ b)


def _rank_gf2(rows: Sequence[int], ncols: int) -> int:
    pivots: dict[int, int] = {}
    for original in rows:
        value = original
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)


def _nullspace_gf2(rows: Sequence[int], ncols: int) -> list[int]:
    """Return a basis of {x: row*x = 0} over GF(2), using bit vectors."""
    pivots: dict[int, int] = {}
    for original in rows:
        value = original
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    pivot_columns = set(pivots)
    basis: list[int] = []
    for free in range(ncols):
        if free in pivot_columns:
            continue
        vector = 1 << free
        for pivot in sorted(pivot_columns):
            row = pivots[pivot]
            if (row & vector).bit_count() & 1:
                vector |= 1 << pivot
        basis.append(vector)
    return basis


def _parity(value: int) -> int:
    return value.bit_count() & 1


class LinearCode:
    """A binary linear [n,k] code represented by generator-row bit masks."""

    def __init__(self, generator_rows: Iterable[int], n: int):
        if n < 1:
            raise ValueError("code length must be positive")
        mask = (1 << n) - 1
        rows = [int(row) for row in generator_rows]
        if any(row < 0 or row & ~mask for row in rows):
            raise ValueError("generator row contains a coordinate outside length n")
        independent: list[int] = []
        pivots: dict[int, int] = {}
        for original in rows:
            value = original
            while value:
                pivot = value.bit_length() - 1
                if pivot in pivots:
                    value ^= pivots[pivot]
                else:
                    pivots[pivot] = value
                    independent.append(original)
                    break
        self.n = n
        self.generator = independent
        self.k = len(independent)
        self._parity_check_cache: list[int] | None = None

    @property
    def parameters(self) -> tuple[int, int]:
        return self.n, self.k

    @property
    def rate(self) -> float:
        return self.k / self.n

    def encode(self, message: int | Sequence[int]) -> int:
        if isinstance(message, int):
            if message < 0 or message >= (1 << self.k):
                raise ValueError("message integer must fit in k bits")
            bits = [(message >> i) & 1 for i in range(self.k)]
        else:
            bits = [int(bit) for bit in message]
            if len(bits) != self.k or any(bit not in (0, 1) for bit in bits):
                raise ValueError("message must contain exactly k binary symbols")
        word = 0
        for bit, row in zip(bits, self.generator):
            if bit:
                word ^= row
        return word

    def codewords(self) -> list[int]:
        return [self.encode(message) for message in range(1 << self.k)]

    def minimum_distance(self, max_dimension: int = 24) -> int:
        if self.k == 0:
            raise ValueError("the zero code has no non-zero codewords")
        if self.k > max_dimension:
            raise ValueError("exhaustive minimum-distance search is too large")
        return min(hamming_weight(self.encode(message))
                   for message in range(1, 1 << self.k))

    def parity_check_matrix(self) -> list[int]:
        if self._parity_check_cache is None:
            self._parity_check_cache = _nullspace_gf2(self.generator, self.n)
        return self._parity_check_cache[:]

    def syndrome(self, received: int) -> tuple[int, ...]:
        if received < 0 or received >= (1 << self.n):
            raise ValueError("received word must fit in n bits")
        return tuple(_parity(row & received) for row in self.parity_check_matrix())

    def dual_code(self) -> "LinearCode":
        """Return the Euclidean dual code C^perp."""
        return LinearCode(self.parity_check_matrix(), self.n)

    def permute_coordinates(self, permutation: Sequence[int]) -> "LinearCode":
        """Return the equivalent code obtained by reordering coordinates.

        ``permutation[i]`` is the old coordinate placed at new position i.
        """
        permutation = tuple(permutation)
        if sorted(permutation) != list(range(self.n)):
            raise ValueError("permutation must contain each coordinate exactly once")
        rows = []
        for row in self.generator:
            reordered = sum(((row >> old) & 1) << new
                            for new, old in enumerate(permutation))
            rows.append(reordered)
        return LinearCode(rows, self.n)

    def systematic_generator_matrix(self) -> tuple[list[list[int]], tuple[int, ...]]:
        """Return a systematic generator matrix and its coordinate permutation.

        After permuting coordinates as returned, the first k columns form I_k.
        """
        matrix = [[(row >> column) & 1 for column in range(self.n)]
                  for row in self.generator]
        selected: list[int] = []
        selected_vectors: list[int] = []
        current_rank = 0
        for column in range(self.n):
            vector = sum(matrix[row][column] << row for row in range(self.k))
            candidate = selected_vectors + [vector]
            rank = _rank_gf2(candidate, self.k)
            if rank > current_rank:
                selected.append(column)
                selected_vectors.append(vector)
                current_rank = rank
            if current_rank == self.k:
                break
        if current_rank != self.k:
            raise RuntimeError("could not find an information set")
        permutation = tuple(selected + [j for j in range(self.n) if j not in selected])
        reordered = [[row[j] for j in permutation] for row in matrix]
        # Gaussian elimination on rows makes the selected k-by-k block identity.
        for column in range(self.k):
            pivot = next((r for r in range(column, self.k) if reordered[r][column]), None)
            if pivot is None:
                raise RuntimeError("selected information set is singular")
            reordered[column], reordered[pivot] = reordered[pivot], reordered[column]
            for row in range(self.k):
                if row != column and reordered[row][column]:
                    reordered[row] = [a ^ b for a, b in zip(reordered[row], reordered[column])]
        return reordered, permutation

    def systematic_encode(self, message: int | Sequence[int]) -> int:
        """Encode k information bits in the first k positions of systematic order."""
        if isinstance(message, int):
            if message < 0 or message >= (1 << self.k):
                raise ValueError("message integer must fit in k bits")
            bits = [(message >> i) & 1 for i in range(self.k)]
        else:
            bits = [int(bit) for bit in message]
            if len(bits) != self.k or any(bit not in (0, 1) for bit in bits):
                raise ValueError("message must contain exactly k binary symbols")
        matrix, permutation = self.systematic_generator_matrix()
        reordered_word = [0] * self.n
        for coefficient, row in zip(bits, matrix):
            if coefficient:
                reordered_word = [a ^ b for a, b in zip(reordered_word, row)]
        original_word = [0] * self.n
        for new_position, old_position in enumerate(permutation):
            original_word[old_position] = reordered_word[new_position]
        return sum(bit << i for i, bit in enumerate(original_word))

    def weight_distribution(self, max_dimension: int = 24) -> dict[int, int]:
        """Return the number of codewords of each Hamming weight."""
        if self.k > max_dimension:
            raise ValueError("exhaustive weight distribution is too large")
        distribution: dict[int, int] = {}
        for word in self.codewords():
            weight = hamming_weight(word)
            distribution[weight] = distribution.get(weight, 0) + 1
        return dict(sorted(distribution.items()))

    def standard_array(self, max_length: int = 20) -> list[list[int]]:
        """Construct the complete standard array (for small codes only).

        Each row is a coset, beginning with its minimum-weight coset leader.
        Codewords within each row follow the same order as ``codewords()``.
        """
        if self.n > max_length:
            raise ValueError("standard array is too large for exhaustive construction")
        codewords = self.codewords()
        seen: set[tuple[int, ...]] = set()
        rows: list[list[int]] = []
        for weight in range(self.n + 1):
            for positions in combinations(range(self.n), weight):
                leader = sum(1 << pos for pos in positions)
                syndrome = self.syndrome(leader)
                if syndrome in seen:
                    continue
                seen.add(syndrome)
                rows.append([leader ^ word for word in codewords])
                if len(seen) == (1 << (self.n - self.k)):
                    return rows
        return rows

    def syndrome_table(self, max_weight: int) -> dict[tuple[int, ...], int]:
        """Map correctable error syndromes to their lowest-weight leaders."""
        if max_weight < 0:
            raise ValueError("max_weight must be non-negative")
        table: dict[tuple[int, ...], int] = {self.syndrome(0): 0}
        for weight in range(1, max_weight + 1):
            for positions in combinations(range(self.n), weight):
                error = sum(1 << pos for pos in positions)
                syndrome = self.syndrome(error)
                table.setdefault(syndrome, error)
        return table

    def decode(self, received: int, max_weight: int = 1) -> int:
        """Correct a received word using a syndrome lookup table."""
        table = self.syndrome_table(max_weight)
        syndrome = self.syndrome(received)
        if syndrome not in table:
            raise ValueError("syndrome is not covered by this decoding radius")
        return received ^ table[syndrome]

    def nearest_neighbor_decode(self, received: int, max_dimension: int = 20) -> list[int]:
        """Return all codewords at minimum Hamming distance from ``received``.

        For a binary symmetric channel with crossover probability below 1/2,
        this is maximum-likelihood decoding. A list is returned to preserve
        ties rather than silently choosing one candidate.
        """
        if self.k > max_dimension:
            raise ValueError("exhaustive nearest-neighbour decoding is too large")
        if received < 0 or received >= (1 << self.n):
            raise ValueError("received word must fit in n bits")
        distances = [(hamming_distance(received, word), word) for word in self.codewords()]
        minimum = min(distance for distance, _ in distances)
        return [word for distance, word in distances if distance == minimum]



class QaryLinearCode:
    """A linear block code over GF(q), with matrix-based construction."""

    def __init__(
        self,
        field,
        generator_matrix: Sequence[Sequence[int]],
        length: int | None = None,
    ):
        from .finite_field import FiniteField

        if not isinstance(field, FiniteField):
            raise TypeError("field must be a FiniteField instance")
        if not generator_matrix:
            if length is None or length < 1:
                raise ValueError("length is required when the generator matrix is empty")
            n = length
            reduced, pivots = [], []
        else:
            if not generator_matrix[0]:
                raise ValueError("generator matrix rows must have positive length")
            n = len(generator_matrix[0])
            if any(len(row) != n for row in generator_matrix):
                raise ValueError("generator matrix must be rectangular")
            if any(not 0 <= value < field.order for row in generator_matrix for value in row):
                raise ValueError("matrix entry is not a field element")
            reduced, pivots = self._rref(generator_matrix, field)
        self.field = field
        self.n = n
        self.generator = [row[:] for row in reduced if any(row)]
        self.k = len(self.generator)
        self.pivot_columns = tuple(pivots)
        self._parity_check_cache: list[list[int]] | None = None

    @staticmethod
    def _rref(matrix, field):
        a = [list(row) for row in matrix]
        rows, columns = len(a), len(a[0])
        pivot_columns = []
        pivot_row = 0
        for column in range(columns):
            pivot = next((r for r in range(pivot_row, rows) if a[r][column] != 0), None)
            if pivot is None:
                continue
            a[pivot_row], a[pivot] = a[pivot], a[pivot_row]
            inverse = field.inv(a[pivot_row][column])
            a[pivot_row] = [field.mul(x, inverse) for x in a[pivot_row]]
            for r in range(rows):
                if r == pivot_row:
                    continue
                factor = a[r][column]
                if factor:
                    a[r] = [
                        field.sub(a[r][j], field.mul(factor, a[pivot_row][j]))
                        for j in range(columns)
                    ]
            pivot_columns.append(column)
            pivot_row += 1
            if pivot_row == rows:
                break
        return a, pivot_columns

    @property
    def parameters(self) -> tuple[int, int]:
        return self.n, self.k

    def encode(self, message: Sequence[int]) -> list[int]:
        if len(message) != self.k or any(not 0 <= x < self.field.order for x in message):
            raise ValueError("message must contain k symbols from GF(q)")
        word = [self.field.zero] * self.n
        for coefficient, row in zip(message, self.generator):
            if coefficient:
                for j, value in enumerate(row):
                    word[j] = self.field.add(word[j], self.field.mul(coefficient, value))
        return word

    def codewords(self, max_dimension: int = 10) -> list[list[int]]:
        if self.k > max_dimension:
            raise ValueError("exhaustive codeword enumeration is too large")
        return [self.encode(message)
                for message in cartesian_product(range(self.field.order), repeat=self.k)]

    def parity_check_matrix(self) -> list[list[int]]:
        if self._parity_check_cache is None:
            if self.k == 0:
                basis = [
                    [self.field.one if i == j else self.field.zero for i in range(self.n)]
                    for j in range(self.n)
                ]
            else:
                reduced, pivots = self._rref(self.generator, self.field)
                free_columns = [j for j in range(self.n) if j not in pivots]
                basis = []
                for free in free_columns:
                    vector = [self.field.zero] * self.n
                    vector[free] = self.field.one
                    for row_index, pivot in enumerate(pivots):
                        vector[pivot] = self.field.neg(reduced[row_index][free])
                    basis.append(vector)
            self._parity_check_cache = basis
        return [row[:] for row in self._parity_check_cache]

    def syndrome(self, received: Sequence[int]) -> tuple[int, ...]:
        if len(received) != self.n or any(not 0 <= x < self.field.order for x in received):
            raise ValueError("received word must contain n field symbols")
        result = []
        for row in self.parity_check_matrix():
            value = self.field.zero
            for a, b in zip(row, received):
                value = self.field.add(value, self.field.mul(a, b))
            result.append(value)
        return tuple(result)

    def minimum_distance(self, max_dimension: int = 10) -> int:
        if self.k == 0:
            raise ValueError("the zero code has no non-zero codewords")
        if self.k > max_dimension:
            raise ValueError("exhaustive minimum-distance search is too large")
        distance = self.n + 1
        for message in cartesian_product(range(self.field.order), repeat=self.k):
            if not any(message):
                continue
            word = self.encode(message)
            distance = min(distance, sum(value != 0 for value in word))
        return distance

    def syndrome_table(self, max_weight: int) -> dict[tuple[int, ...], tuple[int, ...]]:
        if max_weight < 0:
            raise ValueError("max_weight must be non-negative")
        zero = (self.field.zero,) * self.n
        table = {self.syndrome(zero): zero}
        nonzero = range(1, self.field.order)
        for weight in range(1, max_weight + 1):
            for positions in combinations(range(self.n), weight):
                for values in cartesian_product(nonzero, repeat=weight):
                    error = [self.field.zero] * self.n
                    for position, value in zip(positions, values):
                        error[position] = value
                    error_tuple = tuple(error)
                    table.setdefault(self.syndrome(error_tuple), error_tuple)
        return table

    def decode(self, received: Sequence[int], max_weight: int = 1) -> list[int]:
        table = self.syndrome_table(max_weight)
        syndrome = self.syndrome(received)
        if syndrome not in table:
            raise ValueError("syndrome is not covered by this decoding radius")
        error = table[syndrome]
        return [self.field.sub(x, e) for x, e in zip(received, error)]

    def dual_code(self) -> "QaryLinearCode":
        return QaryLinearCode(self.field, self.parity_check_matrix(), length=self.n)

    def permute_coordinates(self, permutation: Sequence[int]) -> "QaryLinearCode":
        permutation = tuple(permutation)
        if sorted(permutation) != list(range(self.n)):
            raise ValueError("permutation must contain each coordinate exactly once")
        return QaryLinearCode(self.field, [[row[j] for j in permutation]
                                           for row in self.generator])

    def systematic_generator_matrix(self) -> tuple[list[list[int]], tuple[int, ...]]:
        """Return a systematic generator matrix and its coordinate permutation."""
        field = self.field
        selected: list[int] = []
        selected_columns: list[list[int]] = []
        rank = 0
        for column in range(self.n):
            vector = [row[column] for row in self.generator]
            candidate = selected_columns + [vector]
            _, pivots = self._rref(candidate, field)
            if len(pivots) > rank:
                selected.append(column)
                selected_columns.append(vector)
                rank = len(pivots)
            if rank == self.k:
                break
        if rank != self.k:
            raise RuntimeError("could not find an information set")
        permutation = tuple(selected + [j for j in range(self.n) if j not in selected])
        reordered = [[row[j] for j in permutation] for row in self.generator]
        reduced, pivots = self._rref(reordered, field)
        if pivots[:self.k] != list(range(self.k)):
            raise RuntimeError("selected information set is singular")
        return [row[:] for row in reduced[:self.k]], permutation

    def systematic_encode(self, message: Sequence[int]) -> list[int]:
        if len(message) != self.k or any(not 0 <= x < self.field.order for x in message):
            raise ValueError("message must contain k symbols from GF(q)")
        matrix, permutation = self.systematic_generator_matrix()
        reordered_word = [self.field.zero] * self.n
        for coefficient, row in zip(message, matrix):
            for j, value in enumerate(row):
                reordered_word[j] = self.field.add(
                    reordered_word[j], self.field.mul(coefficient, value)
                )
        original_word = [self.field.zero] * self.n
        for new_position, old_position in enumerate(permutation):
            original_word[old_position] = reordered_word[new_position]
        return original_word

def qary_hamming_code(field, parity_checks: int) -> "QaryLinearCode":
    """Construct the q-ary Hamming code with ``parity_checks`` check rows.

    Columns of the parity-check matrix are representatives of the non-zero
    projective points in GF(q)^m, normalised so their first non-zero entry is 1.
    The resulting parameters are [ (q^m-1)/(q-1), n-m, 3 ]_q.
    """
    from itertools import product as cartesian_product

    if parity_checks < 2:
        raise ValueError("parity_checks must be at least 2")
    q = field.order
    columns = set()
    for vector in cartesian_product(range(q), repeat=parity_checks):
        first = next((value for value in vector if value != 0), None)
        if first is None:
            continue
        scale = field.inv(first)
        normalised = tuple(field.mul(value, scale) for value in vector)
        columns.add(normalised)
    ordered_columns = sorted(columns)
    expected_length = (q ** parity_checks - 1) // (q - 1)
    if len(ordered_columns) != expected_length:
        raise RuntimeError("projective column construction produced an invalid length")
    parity_check = [
        [column[row] for column in ordered_columns]
        for row in range(parity_checks)
    ]
    return QaryLinearCode(field, parity_check).dual_code()


def hadamard_matrix(order: int) -> list[list[int]]:
    """Construct the Sylvester Hadamard matrix of order 2^m (entries +/-1)."""
    if order < 1 or order & (order - 1):
        raise ValueError("Hadamard order must be a positive power of two")
    matrix = [[1]]
    while len(matrix) < order:
        top = [row + row for row in matrix]
        bottom = [row + [-x for x in row] for row in matrix]
        matrix = top + bottom
    return matrix


def hadamard_code(m: int) -> LinearCode:
    """Construct the binary Hadamard code RM(1,m)."""
    if m < 2:
        raise ValueError("Hadamard code requires m >= 2")
    return reed_muller_code(1, m)


def hamming_code(m: int) -> LinearCode:
    """Construct the binary Hamming code [2^m-1, 2^m-m-1, 3]."""
    if m < 2:
        raise ValueError("Hamming code requires m >= 2")
    n = (1 << m) - 1
    columns = list(range(1, n + 1))
    parity_rows = []
    for bit in range(m):
        row = 0
        for column_index, column in enumerate(columns):
            if (column >> bit) & 1:
                row |= 1 << column_index
        parity_rows.append(row)
    return LinearCode(_nullspace_gf2(parity_rows, n), n)


def _cyclic_encode_bits(message: int, generator_polynomial: int, n: int) -> int:
    degree = generator_polynomial.bit_length() - 1
    k = n - degree
    if message < 0 or message >= (1 << k):
        raise ValueError("message does not fit the cyclic code dimension")
    shifted = message << degree
    remainder = shifted
    while remainder.bit_length() - 1 >= degree:
        remainder ^= generator_polynomial << ((remainder.bit_length() - 1) - degree)
    return shifted ^ remainder


def golay_code(extended: bool = False) -> LinearCode:
    """Construct the binary (23,12,7) Golay code or its (24,12,8) extension."""
    # g(x) = x^11 + x^9 + x^7 + x^6 + x^5 + x + 1.
    generator_polynomial = sum(1 << i for i in (0, 1, 5, 6, 7, 9, 11))
    n = 23
    k = 12
    rows = [_cyclic_encode_bits(1 << i, generator_polynomial, n) for i in range(k)]
    if extended:
        rows = [row | (_parity(row) << 23) for row in rows]
        n = 24
    return LinearCode(rows, n)


def reed_muller_code(order: int, variables: int) -> LinearCode:
    """Construct the binary Reed-Muller code RM(order, variables)."""
    if variables < 1 or not 0 <= order <= variables:
        raise ValueError("require variables >= 1 and 0 <= order <= variables")
    n = 1 << variables
    rows: list[int] = []
    subsets = [subset for degree in range(order + 1)
               for subset in combinations(range(variables), degree)]
    for subset in subsets:
        row = 0
        for x in range(n):
            value = 1
            for variable in subset:
                value &= (x >> variable) & 1
            if value:
                row |= 1 << x
        rows.append(row)
    code = LinearCode(rows, n)
    expected_k = sum(comb(variables, i) for i in range(order + 1))
    if code.k != expected_k:
        raise RuntimeError("internal error: Reed-Muller generator rows are dependent")
    return code
