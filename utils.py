import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

def clean_roots(roots, tol=1e-8, round_decimals=8):
    """
    Cleans up root values for cleaner output.
    - Sets very small imaginary parts to 0.
    - Rounds to the specified number of decimal places.
    """
    cleaned = []
    for r in roots:
        real_part = np.real(r)
        imag_part = np.imag(r)
        
        if abs(imag_part) < tol:
            imag_part = 0.0
            
        if abs(real_part) < tol:
            real_part = 0.0
            
        cleaned_r = complex(np.round(real_part, round_decimals), 
                            np.round(imag_part, round_decimals))
        
        if imag_part == 0.0:
            cleaned.append(cleaned_r.real)
        else:
            cleaned.append(cleaned_r)
            
    return cleaned

def sort_roots(roots):
    """
    Sort roots in a standard order:
    1. Real roots first, sorted ascending.
    2. Complex roots next, sorted by real part then imaginary part.
    """
    real_roots = [r for r in roots if not isinstance(r, complex) or r.imag == 0]
    complex_roots = [r for r in roots if isinstance(r, complex) and r.imag != 0]
    
    real_roots.sort(key=lambda x: np.real(x))
    complex_roots.sort(key=lambda x: (np.real(x), np.imag(x)))
    
    return real_roots + complex_roots

def parse_polynomial_string(poly_str):
    """
    Parse a polynomial string into a list of coefficients (highest degree first).
    E.g. 'x^3 - 2x^2 + 1' -> [1, -2, 0, 1]
    """
    x = sp.Symbol('x')
    # Sympy can parse standard expressions
    expr = sp.sympify(poly_str)
    poly = sp.Poly(expr, x)
    # the all_coeffs returns them ordered from highest degree to lowest
    coeffs = poly.all_coeffs()
    return [float(c) for c in coeffs]

def plot_polynomial(poly, roots, margin=1.0, points=500):
    """
    Plot the polynomial along the real axis and mark the real roots.
    """
    real_roots = [np.real(r) for r in roots if not isinstance(r, complex) or abs(np.imag(r)) < 1e-8]
    
    if len(real_roots) > 0:
        min_x = min(real_roots) - margin
        max_x = max(real_roots) + margin
    else:
        min_x = -5
        max_x = 5
        
    x_vals = np.linspace(min_x, max_x, points)
    # Evaluate polynomial using the real line
    y_vals = np.real(poly(x_vals))

    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, y_vals, label='P(x)', color='blue')
    plt.axhline(0, color='black', linewidth=1)
    
    # Mark real roots
    if len(real_roots) > 0:
        plt.scatter(real_roots, [0]*len(real_roots), color='red', s=50, zorder=5, label='Real Roots')
        
    plt.title("Polynomial Plot")
    plt.xlabel("x")
    plt.ylabel("P(x)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()
