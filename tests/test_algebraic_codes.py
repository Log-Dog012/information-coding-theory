from ict import BCHCode, FiniteField, ReedSolomonCode


def test_primitive_bch_15_7_5_corrects_two_errors():
    field = FiniteField(2, [1, 1, 0, 0, 1])
    code = BCHCode(field, designed_distance=5)
    assert code.parameters == (15, 7, 5)
    message = 0b1011011
    word = code.encode(message)
    received = word ^ (1 << 2) ^ (1 << 9)
    decoded = code.decode(received)
    expected = tuple((word >> i) & 1 for i in range(code.n))
    assert decoded.codeword == expected
    assert set(decoded.error_positions) == {2, 9}


def test_reed_solomon_corrects_two_symbol_errors():
    field = FiniteField(2, [1, 1, 0, 0, 1])
    code = ReedSolomonCode(field, designed_distance=5)
    message = list(range(1, 12))
    word = code.encode(message)
    received = word.copy()
    received[1] = field.add(received[1], 7)
    received[8] = field.add(received[8], 5)
    decoded = code.decode(received)
    assert list(decoded.codeword) == word
    assert set(decoded.error_positions) == {1, 8}


def test_quadratic_residue_code_length_7():
    from ict import quadratic_residue_code
    code = quadratic_residue_code(7)
    assert code.parameters == (7, 4)
    assert code.minimum_distance() == 3


def test_binary_goppa_code_construction():
    from ict import binary_goppa_code
    field = FiniteField(2, [1, 1, 0, 0, 1])
    # g(x) = x^3 + x + 1 has no root in GF(16).
    code = binary_goppa_code(field, [1, 1, 0, 1])
    assert code.n == 16
    assert code.k >= 4
    assert code.minimum_distance() >= 7


def test_cyclic_generator_and_parity_check_matrices():
    field = FiniteField(2, [1, 1, 0, 0, 1])
    code = BCHCode(field, designed_distance=5)
    linear = code.linear_code()
    assert len(code.generator_matrix()) == code.k
    assert len(code.parity_check_matrix()) == code.n - code.k
    for word in linear.codewords():
        assert all(value == 0 for value in code.syndromes(word))

    rs = ReedSolomonCode(field, designed_distance=5)
    qary = rs.linear_code()
    assert len(rs.generator_matrix()) == rs.k
    assert len(rs.parity_check_matrix()) == rs.n - rs.k
    assert qary.parameters == (rs.n, rs.k)


def test_extended_quadratic_residue_golay_parameters():
    from ict import quadratic_residue_code
    code = quadratic_residue_code(23, extended=True)
    assert code.parameters == (24, 12)
    assert code.minimum_distance() == 8


def test_primitive_bch_convenience_constructor():
    from ict import primitive_binary_bch
    code = primitive_binary_bch(4, 5)
    assert code.parameters == (15, 7, 5)
