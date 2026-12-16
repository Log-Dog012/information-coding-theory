from ict import FiniteField, is_irreducible


def test_gf16_arithmetic():
    field = FiniteField(2, [1, 1, 0, 0, 1])
    alpha = 2
    assert field.order == 16
    assert field.is_primitive(alpha)
    for a in range(1, 16):
        assert field.mul(a, field.inv(a)) == 1
    assert field.pow(alpha, 15) == 1
    assert field.pow(alpha, 5) != 1


def test_irreducibility():
    assert is_irreducible([1, 1, 0, 0, 1], 2)
    assert not is_irreducible([1, 0, 1], 2)


def test_prime_field_degree_one_primitive_polynomials():
    from ict import find_primitive_polynomial
    for p in (2, 3, 5):
        field = FiniteField(p, find_primitive_polynomial(p, 1))
        assert field.order == p
        assert field.is_primitive(field.primitive_element())
