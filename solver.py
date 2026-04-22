import numpy as np

def durand_kerner(poly, tol=1e-8, max_iter=2000):
    """
    Simultaneously find all roots of a polynomial using the Durand-Kerner method.
    """
    n = poly.degree()
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([-poly.coeffs[1] / poly.coeffs[0]])
        
    # Initialization using Cauchy's bound
    R = poly.get_cauchy_bound()
    
    # Generate roots of unity. 
    # Multiply by a slightly offset complex component to break symmetry problems.
    # z_j = R * exp(i * (2*pi*j/n + offset))
    offset = 0.3 # arbitrary radian offset
    roots = np.zeros(n, dtype=complex)
    for j in range(n):
        angle = (2 * np.pi * j / n) + offset
        roots[j] = R * np.exp(1j * angle)
        
    for k in range(max_iter):
        max_diff = 0.0
        new_roots = np.copy(roots)
        
        for i in range(n):
            # Evaluate P(r_i)
            p_val = poly(roots[i])
            
            # Evaluate product_{j != i} (r_i - r_j) using current root estimates
            denominator = 1.0 + 0.0j
            for j in range(n):
                if i != j:
                    denominator *= (roots[i] - roots[j])
                    
            if abs(denominator) < 1e-15:
                # Avoid division by zero in clustered roots
                diff = 0
            else:
                diff = p_val / denominator
                
            new_roots[i] -= diff
            max_diff = max(max_diff, abs(diff))
            
        roots = new_roots
        
        # Check convergence
        if max_diff < tol:
            return roots
            
    # Raise an exception or specific string to indicate non-convergence
    raise TimeoutError("Durand-Kerner failed to converge within maximum iterations.")

def newton_raphson_refine(poly, roots, tol=1e-10, max_iter=20):
    """
    Refine given roots using the Newton-Raphson method.
    """
    deriv = poly.derivative()
    refined = np.copy(roots)
    
    for i in range(len(refined)):
        r = refined[i]
        for _ in range(max_iter):
            p_val = poly(r)
            if abs(p_val) < tol:
                break
                
            d_val = deriv(r)
            if abs(d_val) < 1e-15:
                break # Avoid division by generic zero derivative
                
            diff = p_val / d_val
            r -= diff
            if abs(diff) < tol:
                break
        refined[i] = r
        
    return refined

def fallback_companion_matrix(poly):
    """
    Fallback solver utilizing numpy's eigenvalue approach (companion matrix).
    """
    return np.roots(poly.coeffs)

def solve_polynomial(poly, tol=1e-8, max_iter=2000):
    """
    Orchestrator to solve polynomials safely.
    Attempts Durand-Kerner -> Refines with Newton Raphson -> Falls back to numpy roots.
    """
    if poly.degree() == 0:
        return []
        
    try:
        # Step 1: Attempt Durand-Kerner
        roots = durand_kerner(poly, tol=tol, max_iter=max_iter)
        
        # Step 2: Refine roots via Newton-Raphson
        roots = newton_raphson_refine(poly, roots, tol=tol*1e-2)
        
    except TimeoutError:
        # Step 3: Fallback if Durand-Kerner fails to converge
        print("Warning: Durand-Kerner failed to converge. Falling back to companion matrix.")
        roots = fallback_companion_matrix(poly)
        
    return roots
