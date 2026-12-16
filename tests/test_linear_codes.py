from ict import golay_code, hamming_code, reed_muller_code


def test_hamming_7_4():
    code = hamming_code(3)
    assert code.parameters == (7, 4)
    assert code.minimum_distance() == 3
    word = code.encode([1, 0, 1, 1])
    for position in range(code.n):
        assert code.decode(word ^ (1 << position), max_weight=1) == word


def test_golay_codes():
    code = golay_code()
    assert code.parameters == (23, 12)
    assert code.minimum_distance() == 7
    extended = golay_code(extended=True)
    assert extended.parameters == (24, 12)
    assert extended.minimum_distance() == 8


def test_reed_muller_parameters():
    code = reed_muller_code(1, 3)
    assert code.parameters == (8, 4)
    assert code.minimum_distance() == 4


def test_standard_array_and_dual():
    code = hamming_code(2)
    array = code.standard_array()
    assert len(array) == 2 ** (code.n - code.k)
    assert all(len(row) == 2 ** code.k for row in array)
    dual = code.dual_code()
    assert dual.k == code.n - code.k
    for g in code.generator:
        for h in dual.generator:
            assert (g & h).bit_count() % 2 == 0


def test_hadamard_construction():
    from ict import hadamard_code, hadamard_matrix
    matrix = hadamard_matrix(4)
    for i, row in enumerate(matrix):
        for j, other in enumerate(matrix):
            assert sum(a * b for a, b in zip(row, other)) == (4 if i == j else 0)
    code = hadamard_code(3)
    assert code.parameters == (8, 4)
    assert code.minimum_distance() == 4


def test_qary_linear_code_over_gf4():
    from ict import FiniteField, QaryLinearCode
    field = FiniteField(2, [1, 1, 1])
    code = QaryLinearCode(field, [[1, 1, 1]])
    assert code.parameters == (3, 1)
    assert code.minimum_distance() == 3
    word = code.encode([2])
    received = word.copy()
    received[1] = field.add(received[1], 3)
    assert code.decode(received, max_weight=1) == word
    dual = code.dual_code()
    for g in code.generator:
        for h in dual.generator:
            total = 0
            for a, b in zip(g, h):
                total = field.add(total, field.mul(a, b))
            assert total == 0


def test_systematic_encoding_and_coordinate_equivalence():
    code = hamming_code(3)
    message = [1, 0, 1, 1]
    word = code.systematic_encode(message)
    matrix, permutation = code.systematic_generator_matrix()
    reordered = [(word >> old) & 1 for old in permutation]
    assert reordered[:code.k] == message
    assert word in code.codewords()

    permuted = code.permute_coordinates(permutation)
    assert permuted.parameters == code.parameters
    assert permuted.minimum_distance() == code.minimum_distance()


def test_qary_systematic_encoding():
    from ict import FiniteField, QaryLinearCode
    field = FiniteField(2, [1, 1, 1])
    code = QaryLinearCode(field, [[1, 0, 1], [0, 1, 1]])
    message = [2, 3]
    word = code.systematic_encode(message)
    matrix, permutation = code.systematic_generator_matrix()
    assert [word[j] for j in permutation[:code.k]] == message
    assert word in code.codewords()


def test_qary_dual_of_full_space_and_zero_code():
    from ict import FiniteField, QaryLinearCode
    field = FiniteField(2, [1, 1, 1])
    full = QaryLinearCode(field, [[1, 0], [0, 1]])
    zero = full.dual_code()
    assert zero.parameters == (2, 0)
    assert zero.parity_check_matrix() == [[1, 0], [0, 1]]
    assert zero.dual_code().parameters == (2, 2)


def test_qary_hamming_code():
    from ict import FiniteField, qary_hamming_code
    field = FiniteField(2, [1, 1, 1])
    code = qary_hamming_code(field, 2)
    assert code.parameters == (5, 3)
    assert code.minimum_distance() == 3
