import sympy as sp


# 1. Define all mathematical symbols
# Means
mu_A, mu_Y, b = sp.symbols('mu_A mu_Y b', real=True)

# Variances (using var_A instead of sigma_A**2 to keep expressions clean)
var_A, var_Y, var_B = sp.symbols('var_A var_Y var_B', positive=True)

# Covariances
cov_YA, cov_YB, cov_AB = sp.symbols('cov_YA cov_YB cov_AB', real=True)

# Noise parameter (sigma) and specific noise realization (eps)
sigma = sp.symbols('sigma', positive=True)
eps = sp.symbols('eps', real=True)

print("--- Deriving expansions up to O(sigma^2) ---\n")

# ==========================================
# PART A: Expansion for \tilde{X} (Deterministic b)
# \tilde{X} = Y | A + \epsilon b = 0
# ==========================================
# Z_tilde = A + \epsilon b is exactly Gaussian unconditionally

E_Z_tilde = mu_A
V_Z_tilde = var_A + b**2 * sigma**2
C_YZ_tilde = cov_YA

# Conditional moments formulas for jointly Gaussian variables
E_X_tilde_exact = mu_Y - (C_YZ_tilde / V_Z_tilde) * E_Z_tilde
Var_X_tilde_exact = var_Y - (C_YZ_tilde**2 / V_Z_tilde)

# Taylor expand in sigma around 0
E_X_tilde_series = sp.series(E_X_tilde_exact, sigma, 0, 3).removeO()
Var_X_tilde_series = sp.series(Var_X_tilde_exact, sigma, 0, 3).removeO()

print("1. Expected Value of \tilde{X}:")
sp.pprint(sp.collect(sp.simplify(E_X_tilde_series), sigma**2))
print("\n2. Variance of \tilde{X}:")
sp.pprint(sp.collect(sp.simplify(Var_X_tilde_series), sigma**2))
print("\n" + "="*50 + "\n")

# ==========================================
# PART B: Expansion for X (Stochastic B)
# X = Y | A + \epsilon B = 0
# ==========================================
# Condition first on \epsilon = eps. The system is then Gaussian.
# Z_eps = A + eps * B

E_Z_eps = mu_A + eps * b
V_Z_eps = var_A + 2 * eps * cov_AB + eps**2 * var_B
C_YZ_eps = cov_YA + eps * cov_YB

# Conditional moments given eps and Z_eps = 0
M_eps = mu_Y - (C_YZ_eps / V_Z_eps) * E_Z_eps
V_eps = var_Y - (C_YZ_eps**2 / V_Z_eps)

# The likelihood of observing Z_eps = 0 given eps (evaluated at 0)
# We drop the 1/sqrt(2*pi) factor as it cancels out in the numerator/denominator ratio
h_eps = (1 / sp.sqrt(V_Z_eps)) * sp.exp(-E_Z_eps**2 / (2 * V_Z_eps))

# Helper function to take expectation wrt eps ~ N(0, sigma^2) up to order sigma^2
def E_gaussian(expr):
    # Taylor expand the expression in eps around 0 up to 2nd order
    series_eps = sp.series(expr, eps, 0, 3).removeO()
    
    # Extract coefficients: c0 (eps^0) and c2 (eps^2)
    # We ignore eps^1 because E[eps] = 0 for centered Gaussian
    c0 = series_eps.subs(eps, 0)
    c2 = sp.diff(series_eps, eps, 2).subs(eps, 0) / 2
    
    # Substitute E[eps^2] = sigma^2
    return c0 + c2 * sigma**2

# To find E[X], we integrate the conditional mean over the posterior of eps
# E[X] = E_eps[M_eps * h_eps] / E_eps[h_eps]
num_E = E_gaussian(M_eps * h_eps)
den_E = E_gaussian(h_eps)

E_X_series = sp.series(num_E / den_E, sigma, 0, 3).removeO()

# To find Var(X), we first find the second moment E[X^2]
# E[X^2] = E_eps[(V_eps + M_eps^2) * h_eps] / E_eps[h_eps]
num_E2 = E_gaussian((V_eps + M_eps**2) * h_eps)
E_X2_series = sp.series(num_E2 / den_E, sigma, 0, 3).removeO()

# Var(X) = E[X^2] - (E[X])^2
Var_X_series = sp.series(E_X2_series - E_X_series**2, sigma, 0, 3).removeO()

print("3. Expected Value of X:")
sp.pprint(sp.collect(sp.simplify(E_X_series), sigma**2))
print("\n4. Variance of X:")
sp.pprint(sp.collect(sp.simplify(Var_X_series), sigma**2))
