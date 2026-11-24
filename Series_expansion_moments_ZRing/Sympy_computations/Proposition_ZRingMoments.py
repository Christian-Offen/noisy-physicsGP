import sympy as sp

def compute_zring_expansion():
    # 1. Define symbolic variables
    sigma = sp.Symbol('sigma', positive=True)
    z = sp.Symbol('z', real=True)         # Observation z*
    m_y = sp.Symbol('m_y', real=True)     # Prior mean at y: m(y)
    x = sp.Symbol('x', real=True)         # Noisy observation position
    
    # Define abstract functions for spatially varying terms to keep the CAS general
    F = sp.Function('F')(x)       # f(x)(m)
    S = sp.Function('S')(x)       # Sigma_WW(x)
    k_x = sp.Function('k_x')(x)   # Cross-covariance k_x(y)

    print("Building symbolic expressions...")

    # 2. Define explicit probability density p_{W|X}(z*|x)
    # Using the 1D normal distribution PDF
    P = (1 / sp.sqrt(2 * sp.pi * S)) * sp.exp(-(z - F)**2 / (2 * S))

    # 3. Define conditional mean mu_ring_x(y) from Eq. (7)
    mu = m_y + k_x * (z - F) / S

    # 4. Define g(x) = mu_ring_x(y) * p_{W|X}(z*|x)
    g = mu * P

    print("Computing partial derivatives (Laplacians)...")
    
    # 5. Compute Laplacians (2nd derivatives w.r.t x for the 1D case)
    Delta_P = sp.diff(P, x, 2)
    Delta_g = sp.diff(g, x, 2)

    # 6. Form the expansions (Eq. 16 and 17)
    # p_W(z*) = P + (sigma**2 / 2) * Delta_P + O(sigma^4)
    p_W_approx = P + (sigma**2 / 2) * Delta_P

    # E[g(X)] = g + (sigma**2 / 2) * Delta_g + O(sigma^4)
    E_g_approx = g + (sigma**2 / 2) * Delta_g

    print("Expanding ratio in Taylor series...")

    # 7. Compute the Total Expectation ratio: E[Z_ring] = E[g(X)] / p_W(z*)
    ratio = E_g_approx / p_W_approx

    # 8. Expand the ratio in a Taylor series around sigma = 0 up to O(sigma^2)
    # The '3' indicates dropping terms of O(sigma^3) and higher.
    expansion = sp.series(ratio, sigma, 0, 3)

    # 9. Extract and simplify the zero-order and second-order terms
    base_term = expansion.coeff(sigma, 0)
    sigma2_term = expansion.coeff(sigma, 2)
    
    print("\n--- RESULTS ---")
    print("\nBase term O(1):")
    sp.pprint(sp.simplify(base_term))
    
    print("\nCorrection term O(sigma^2):")
    # Simplification of the full expanded derivative can take a moment
    simplified_sigma2 = sp.simplify(sigma2_term)
    sp.pprint(simplified_sigma2)
    
    return expansion

if __name__ == "__main__":
    compute_zring_expansion()