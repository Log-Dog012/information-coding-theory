"""Finite fields GF(p^m) represented by polynomial-basis integers.

An element ``a`` is an integer whose base-p digits are the coefficients of
its polynomial representative, from constant term upward. For example, in
GF(2^4), integer 11 (binary 1011) represents 1 + x + x^3.
"""

from __future__ import annotations

import math
from typing import Iterable


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _trim(poly: Iterable[int]) -> list[int]:
    out = list(poly)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_add(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        out[i] = ((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p
    return _trim(out)


def poly_sub(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        out[i] = ((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p
    return _trim(out)


def poly_mul(a: list[int], b: list[int], p: int) -> list[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = (out[i + j] + x * y) % p
    return _trim(out)


def poly_divmod(a: list[int], b: list[int], p: int) -> tuple[list[int], list[int]]:
    a = _trim(x % p for x in a)
    b = _trim(x % p for x in b)
    if not b:
        raise ZeroDivisionError("polynomial division by zero")
    quotient = [0] * max(0, len(a) - len(b) + 1)
    inv_lead = pow(b[-1], -1, p)
    while len(a) >= len(b) and a:
        shift = len(a) - len(b)
        factor = a[-1] * inv_lead % p
        quotient[shift] = factor
        for i, coefficient in enumerate(b):
            a[i + shift] = (a[i + shift] - factor * coefficient) % p
        a = _trim(a)
    return _trim(quotient), a


def poly_gcd(a: list[int], b: list[int], p: int) -> list[int]:
    while b:
        _, remainder = poly_divmod(a, b, p)
        a, b = b, remainder
    if not a:
        return []
    scale = pow(a[-1], -1, p)
    return [(x * scale) % p for x in a]


def _poly_powmod(base: list[int], exponent: int, modulus: list[int], p: int) -> list[int]:
    result = [1]
    value = base[:]
    while exponent:
        if exponent & 1:
            _, result = poly_divmod(poly_mul(result, value, p), modulus, p)
        exponent >>= 1
        if exponent:
            _, value = poly_divmod(poly_mul(value, value, p), modulus, p)
    return result


def is_irreducible(modulus: Iterable[int], p: int) -> bool:
    """Rabin irreducibility test for a monic polynomial over GF(p)."""
    f = _trim(x % p for x in modulus)
    if not _is_prime(p) or len(f) < 2 or f[-1] != 1:
        return False
    m = len(f) - 1
    _, x = poly_divmod([0, 1], f, p)
    # x^(p^m) = x mod f, and gcd(x^(p^(m/r))-x, f)=1 for prime r|m.
    power = x
    for _ in range(m):
        power = _poly_powmod(power, p, f, p)
    if poly_sub(power, x, p):
        return False
    prime_divisors = {d for d in range(2, m + 1) if m % d == 0 and _is_prime(d)}
    for r in prime_divisors:
        power = x
        for _ in range(m // r):
            power = _poly_powmod(power, p, f, p)
        if len(poly_gcd(poly_sub(power, x, p), f, p)) > 1:
            return False
    return True


def _factor_integer(n: int) -> list[int]:
    factors: list[int] = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


class FiniteField:
    """The extension field GF(p^m) defined by an irreducible polynomial."""

    def __init__(self, p: int, modulus: Iterable[int]):
        self.p = int(p)
        self.modulus = _trim(int(x) % self.p for x in modulus)
        if not _is_prime(self.p):
            raise ValueError("p must be prime")
        if len(self.modulus) < 2 or self.modulus[-1] != 1:
            raise ValueError("modulus must be monic and have positive degree")
        if not is_irreducible(self.modulus, self.p):
            raise ValueError("modulus polynomial must be irreducible over GF(p)")
        self.m = len(self.modulus) - 1
        self.order = self.p ** self.m
        self.zero = 0
        self.one = 1

    def coefficients(self, value: int) -> list[int]:
        if not 0 <= value < self.order:
            raise ValueError("field element is out of range")
        out = []
        for _ in range(self.m):
            out.append(value % self.p)
            value //= self.p
        return out

    def element(self, coefficients: Iterable[int]) -> int:
        coeffs = [int(coefficient) % self.p for coefficient in coefficients]
        _, remainder = poly_divmod(coeffs, self.modulus, self.p)
        value = 0
        for i, coefficient in enumerate(remainder):
            value += coefficient * self.p ** i
        return value

    def add(self, a: int, b: int) -> int:
        return self.element([
            (x + y) % self.p
            for x, y in zip(self.coefficients(a), self.coefficients(b))
        ])

    def neg(self, a: int) -> int:
        return self.element([(-x) % self.p for x in self.coefficients(a)])

    def sub(self, a: int, b: int) -> int:
        return self.add(a, self.neg(b))

    def mul(self, a: int, b: int) -> int:
        product = poly_mul(self.coefficients(a), self.coefficients(b), self.p)
        _, remainder = poly_divmod(product, self.modulus, self.p)
        return self.element(remainder)

    def pow(self, a: int, exponent: int) -> int:
        if exponent < 0:
            return self.pow(self.inv(a), -exponent)
        result, value = self.one, a
        while exponent:
            if exponent & 1:
                result = self.mul(result, value)
            value = self.mul(value, value)
            exponent >>= 1
        return result

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("zero has no multiplicative inverse")
        return self.pow(a, self.order - 2)

    def div(self, a: int, b: int) -> int:
        return self.mul(a, self.inv(b))

    def is_primitive(self, a: int) -> bool:
        if a == 0:
            return False
        for prime in _factor_integer(self.order - 1):
            if self.pow(a, (self.order - 1) // prime) == 1:
                return False
        return self.pow(a, self.order - 1) == 1

    def primitive_element(self) -> int:
        for value in range(1, self.order):
            if self.is_primitive(value):
                return value
        raise RuntimeError("no primitive element found")

    def __repr__(self) -> str:
        return f"GF({self.p}^{self.m}, modulus={self.modulus})"
