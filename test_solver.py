import pytest
import numpy as np
from polynomial import Polynomial
from solver import solve_polynomial
from utils import clean_roots, sort_roots

def assert_roots_close(calculated_roots, analytical_roots, tol=1e-5):
    """
    Helper function to check if roots match analytical roots.
    We sort them by real and imag part to do 1-to-1 matching.
    """
    calc = sort_roots(clean_roots(calculated_roots))
    anal = sort_roots(clean_roots(analytical_roots))
    
    assert len(calc) == len(anal), f"Expected {len(anal)} roots, got {len(calc)}"
    
    for c, a in zip(calc, anal):
        assert abs(c - a) < tol, f"Root mismatch: {c} != {a}"

def test_linear():
    p = Polynomial([2, -4]) # 2x - 4 = 0
    roots = solve_polynomial(p)
    assert_roots_close(roots, [2.0])

def test_quadratic_real():
    p = Polynomial([1, -5, 6]) # x^2 - 5x + 6 = 0 -> roots: 2, 3
    roots = solve_polynomial(p)
    assert_roots_close(roots, [2.0, 3.0])

def test_quadratic_complex():
    p = Polynomial([1, 0, 1]) # x^2 + 1 = 0 -> roots: i, -i
    roots = solve_polynomial(p)
    assert_roots_close(roots, [1j, -1j])

def test_cubic():
    # (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6 = 0
    p = Polynomial([1, -6, 11, -6])
    roots = solve_polynomial(p)
    assert_roots_close(roots, [1.0, 2.0, 3.0])

def test_repeated_roots():
    # (x-2)^3 = x^3 - 6x^2 + 12x - 8 = 0
    p = Polynomial([1, -6, 12, -8])
    roots = solve_polynomial(p)
    assert_roots_close(roots, [2.0, 2.0, 2.0], tol=1e-4)

def test_high_degree():
    # x^5 - 1 = 0 (Roots of unity)
    p = Polynomial([1, 0, 0, 0, 0, -1])
    roots = solve_polynomial(p)
    analytical_roots = [np.exp(2j * np.pi * k / 5) for k in range(5)]
    assert_roots_close(roots, analytical_roots)

def test_leading_zero():
    # 0x^3 + x^2 - 4 = 0 -> x^2 - 4 = 0
    p = Polynomial([0, 1, 0, -4])
    roots = solve_polynomial(p)
    assert_roots_close(roots, [2.0, -2.0])
