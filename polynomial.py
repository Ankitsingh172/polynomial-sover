import numpy as np

class Polynomial:
    def __init__(self, coeffs):
        """
        Initialize a Polynomial with coefficients.
        coeffs: iterable of coefficients, highest degree first.
                Example: [1, -3, 2] represents x^2 - 3x + 2.
        """
        # Convert to numpy array of complex numbers for generality
        coeffs = np.array(coeffs, dtype=complex)
        
        # Trim leading zeros
        non_zero_indices = np.nonzero(coeffs)[0]
        if len(non_zero_indices) == 0:
            self.coeffs = np.array([0.0], dtype=complex)
        else:
            self.coeffs = coeffs[non_zero_indices[0]:]
            
        # Normalize so the leading coefficient is 1
        if self.degree() >= 1 and self.coeffs[0] != 0:
            self.coeffs = self.coeffs / self.coeffs[0]
            
    def degree(self):
        return len(self.coeffs) - 1
        
    def __call__(self, x):
        """
        Evaluate the polynomial at point x using Horner's method.
        Supports both single values and numpy arrays.
        """
        result = np.zeros_like(x, dtype=complex)
        for coeff in self.coeffs:
            result = result * x + coeff
        return result
        
    def derivative(self):
        """
        Compute and return the derivative of the polynomial as a new Polynomial object.
        """
        n = self.degree()
        if n == 0:
            return Polynomial([0])
            
        deriv_coeffs = [self.coeffs[i] * (n - i) for i in range(n)]
        return Polynomial(deriv_coeffs)
        
    def get_cauchy_bound(self):
        """
        Calculate Cauchy's bound for the magnitude of roots.
        For p(x) = x^n + c_{n-1}x^{n-1} + ... + c_0,
        Bound = 1 + max(|c_i|)
        """
        if self.degree() == 0:
            return 0.0
        # Since coeffs are normalized, coeffs[0] is 1
        max_coeff_mag = np.max(np.abs(self.coeffs[1:]))
        return 1.0 + max_coeff_mag

    def get_companion_matrix(self):
        """
        Generate the companion matrix for the normalized polynomial.
        """
        n = self.degree()
        if n == 0:
            return np.array([[]])
            
        matrix = np.zeros((n, n), dtype=complex)
        # Shift ones for subdiagonal
        for i in range(1, n):
            matrix[i, i-1] = 1.0
            
        # Top row has the negative coefficients
        for i in range(n):
            matrix[0, n - 1 - i] = -self.coeffs[i + 1]
            
        return matrix
