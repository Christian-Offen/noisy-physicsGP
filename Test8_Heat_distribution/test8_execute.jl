using LinearAlgebra, Distributions, ForwardDiff, Turing, Plots, MCMCChains

include("test8_setup.jl")

# --- 1. Generate Synthetic Example Data ---
# 5 noisy observation locations (e.g., sensor placements)
Y_noisy = [
    [-1.0, -1.0], 
    [ 1.0,  1.0], 
    [-1.0,  1.0], 
    [ 1.0, -1.0], 
    [ 0.0,  0.0]
]

# Observed temperature values at the noisy locations
Z_noisy = [0.2, 0.1, 0.3, 0.2, 1.5]

# 9 noise-free collocation points on a grid to enforce the PDE
Y_colloc = [[x, y] for x in -1.5:1.5:1.5 for y in -1.5:1.5:1.5]

# Input location noise covariance (Σ_ϵ) - e.g., 0.1 standard deviation
Σ_ϵ = [0.01 0.0; 0.0 0.01]

# Output temperature noise covariance (Σ_η) - e.g., 0.05 standard deviation
n1 = length(Y_noisy)
Σ_η = Matrix(0.0025 * I, n1, n1)


# --- 2. Execute Main Theorem Approximation ---
println("Computing iterative GP posterior approximation...")
m_inf, k_inf = compute_approximate_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η)


approx_plot = plot_results(m_inf, k_inf, Y_noisy, Y_colloc; bounds=(-2.0, 2.0), res=50)
display(approx_plot)

savefig(approx_plot,"Test8/heat_distribution.pdf")




# --- MCMC Exact Posterior ---
println("Running MCMC for exact posterior verification...")

# Instantiate the model with our data
mcmc_model = exact_gp_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η)

# Explicitly specify MCMCChains.Chains for stable indexing
chain = sample(mcmc_model, NUTS(), 5000; chain_type = MCMCChains.Chains)

exact_plot = plot_exact_posterior_fast(chain, Y_noisy, Z_noisy, Y_colloc, Σ_η; bounds=(-2.0, 2.0), res=50)
display(exact_plot)

savefig(exact_plot,"Test8/heat_distribution_MCMC.pdf")
