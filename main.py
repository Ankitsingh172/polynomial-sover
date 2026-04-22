import argparse
from polynomial import Polynomial
from solver import solve_polynomial
from utils import clean_roots, sort_roots, parse_polynomial_string, plot_polynomial

def main():
    parser = argparse.ArgumentParser(description="Robust Polynomial Solver using Durand-Kerner method.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--coeffs", nargs="+", type=float, 
                             help="Coefficients of the polynomial, highest degree first (e.g. 1 -2 1 for x^2 - 2x + 1)")
    input_group.add_argument("--expr", type=str, 
                             help="String expression of the polynomial. E.g. 'x^3 - 2*x^2 + 1'")
    
    parser.add_argument("--tol", type=float, default=1e-8, help="Tolerance for convergence (default: 1e-8).")
    parser.add_argument("--max_iter", type=int, default=2000, help="Maximum iterations (default: 2000).")
    parser.add_argument("--precision", type=int, default=8, help="Decimal precision for output rounding (default: 8).")
    parser.add_argument("--plot", action="store_true", help="Plot the polynomial and its real roots.")
    
    args = parser.parse_args()
    
    if args.expr:
        try:
            coeffs = parse_polynomial_string(args.expr)
            print(f"Parsed coefficients from expression: {coeffs}")
        except Exception as e:
            print(f"Error parsing expression: {e}")
            print("Please ensure you use a valid mathematical string dependent on 'x'.")
            return
    else:
        coeffs = args.coeffs
        
    try:
        poly = Polynomial(coeffs)
    except Exception as e:
        print(f"Error creating polynomial: {e}")
        return
        
    if poly.degree() <= 0:
        print("Polynomial must have a degree >= 1 to find roots.")
        return
        
    print(f"Solving Polynomial of degree {poly.degree()}...")
    raw_roots = solve_polynomial(poly, tol=args.tol, max_iter=args.max_iter)
    
    cleaned_roots = clean_roots(raw_roots, tol=args.tol, round_decimals=args.precision)
    sorted_roots = sort_roots(cleaned_roots)
    
    print("\n--- Found Roots ---")
    for i, r in enumerate(sorted_roots, 1):
        if isinstance(r, complex):
            # Print complex roots nicely
            sign = '+' if r.imag >= 0 else '-'
            print(f"Root {i}: {r.real} {sign} {abs(r.imag)}j")
        else:
            print(f"Root {i}: {r}")
            
    if args.plot:
        plot_polynomial(poly, raw_roots)

if __name__ == "__main__":
    main()
