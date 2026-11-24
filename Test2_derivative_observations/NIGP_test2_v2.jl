# ==============================================================================
# NIGP experiment: function + derivative observations at noisy input locations.
#
# Compares
#   (i)   MCMC reference for the exact posterior  Z̊  (non-Gaussian),
#   (ii)  NIGP  S  from the main theorem (fixed-point iteration for b),
#   (iii) standard GP regression with output noise only (b = 0, i.e. j = -1).
#
# Reproducibility practices used here
#   * No global RNG state: every stochastic function takes an explicit `rng`.
#   * StableRNGs.jl: streams are stable across Julia versions (the default
#     Xoshiro/MersenneTwister streams are NOT guaranteed to be).
#   * One master seed → independent child seeds, one per source of randomness
#     (input noise, output noise, each MCMC chain). Changing MCMC settings
#     therefore never changes the synthetic data, and vice versa.
#   * Normal draws use `σ .* randn(rng, n)` rather than `rand(rng, Normal(...))`,
#     because Distributions.jl does not promise stable sampling algorithms
#     (Distributions.jl is therefore not needed at all).
#   * MCMC chains run in parallel but each owns its RNG and writes to its own
#     slot → results are identical for any number of threads.
#   * Seeds, configuration and Julia version are saved with the results.
#   * Run inside a project with a committed Manifest.toml, e.g.
#       julia --project=. -e 'using Pkg; Pkg.add(["StableRNGs","Plots","LaTeXStrings","JLD2"])'
#       julia --project=. -t 4 NIGP_test2_reproducible.jl
# ==============================================================================

using LinearAlgebra
using Statistics
using Random
using StableRNGs
using Plots
using LaTeXStrings
using JLD2
using Printf

# ==============================================================================
# 1. Kernel and mixed derivatives (SE kernel, d = 1)
# ==============================================================================

struct SEKernel{T<:Real}
    ℓ::T     # lengthscale
    σ_f::T   # signal standard deviation
end

k_00(k::SEKernel, x, x′) = k.σ_f^2 * exp(-0.5 * ((x - x′) / k.ℓ)^2)                       # k
k_10(k::SEKernel, x, x′) = -((x - x′) / k.ℓ^2) * k_00(k, x, x′)                            # ∂ₓk
k_01(k::SEKernel, x, x′) = ((x - x′) / k.ℓ^2) * k_00(k, x, x′)                             # ∂ₓ′k
k_11(k::SEKernel, x, x′) = (1.0 - ((x - x′) / k.ℓ)^2) / k.ℓ^2 * k_00(k, x, x′)              # ∂ₓ∂ₓ′k
k_20(k::SEKernel, x, x′) = -k_11(k, x, x′)                                                 # ∂ₓ²k
k_21(k::SEKernel, x, x′) = ((x - x′) / k.ℓ^4) * (((x - x′) / k.ℓ)^2 - 3.0) * k_00(k, x, x′) # ∂ₓ²∂ₓ′k

# ⟨f(y1), f(y2)⟩ : covariance between two observations
function cov_kernel(k::SEKernel, y1, t1, y2, t2)
    t1 == :std && t2 == :std && return k_00(k, y1, y2)
    t1 == :std && t2 == :der && return k_01(k, y1, y2)
    t1 == :der && t2 == :std && return k_10(k, y1, y2)
    return k_11(k, y1, y2)
end

# ∇f(y1)_[1] f(y2)_[2] k : entries of K′
function grad_kernel(k::SEKernel, y1, t1, y2, t2)
    t1 == :std && t2 == :std && return k_10(k, y1, y2)
    t1 == :std && t2 == :der && return k_11(k, y1, y2)
    t1 == :der && t2 == :std && return k_20(k, y1, y2)
    return k_21(k, y1, y2)
end

noise_variances(obs_types, σ_y_std, σ_y_der) =
    [t == :std ? σ_y_std^2 : σ_y_der^2 for t in obs_types]

gram_matrix(k, x, types) =
    [cov_kernel(k, x[i], types[i], x[j], types[j]) for i in eachindex(x), j in eachindex(x)]

grad_gram_matrix(k, x, types) =
    [grad_kernel(k, x[i], types[i], x[j], types[j]) for i in eachindex(x), j in eachindex(x)]

# c(y) for all test points y (point evaluations): n_obs × n_test
cross_cov(k, x, types, y_test) =
    [types[j] == :std ? k_00(k, x[j], y) : k_10(k, x[j], y) for j in eachindex(x), y in y_test]

# ==============================================================================
# 2. Synthetic data (function + derivative observations)
# ==============================================================================

function generate_mixed_data(rng_ε::AbstractRNG, rng_η::AbstractRNG, n_std, n_der;
                             σ_x, σ_y_std, σ_y_der)
    y_star    = vcat(collect(range(-3.0, 3.0, length=n_std)),
                     collect(range(-2.0, 2.0, length=n_der)))
    obs_types = vcat(fill(:std, n_std), fill(:der, n_der))
    n = length(y_star)

    ϵ_true = σ_x .* randn(rng_ε, n)                 # input noise
    x_true = y_star .- ϵ_true                       # latent true positions

    σ_η = [t == :std ? σ_y_std : σ_y_der for t in obs_types]
    η   = σ_η .* randn(rng_η, n)                    # output noise

    f_true = [t == :std ? sin(x) : cos(x) for (x, t) in zip(x_true, obs_types)]
    z_star = f_true .+ η

    return (; y_star, z_star, x_true, ϵ_true, obs_types)
end

# ==============================================================================
# 3. Gaussian posteriors: NIGP S (main theorem) and standard GP (b = 0)
# ==============================================================================

struct GPPosterior
    C::Cholesky{Float64,Matrix{Float64}}   # chol(Σ_AA + B Σ_ε Bᵀ)
    w::Vector{Float64}                     # (Σ_AA + B Σ_ε Bᵀ)⁻¹ a
    b::Vector{Float64}
    iterations::Int
end

function assemble(y_star, z_star, obs_types, kernel, σ_y_std, σ_y_der)
    Σ_AA = gram_matrix(kernel, y_star, obs_types) +
           Diagonal(noise_variances(obs_types, σ_y_std, σ_y_der))
    a = -z_star          # a = f(y*)(m) - z*, prior mean m = 0  ⇒  f′(m) = 0
    return Σ_AA, a
end

effective_cov(Σ_AA, b, σ_x) = Symmetric(Σ_AA + σ_x^2 * Diagonal(abs2.(b)))   # Σ_ε = σ_x² I, d = 1

function solve_nigp(y_star, z_star, obs_types, kernel, σ_x, σ_y_std, σ_y_der;
                    max_iter=100, rtol=1e-10)
    Σ_AA, a = assemble(y_star, z_star, obs_types, kernel, σ_y_std, σ_y_der)
    K′ = grad_gram_matrix(kernel, y_star, obs_types)

    b = zeros(length(y_star))            # b^[-1]
    iters, converged = 0, false
    for j in 1:max_iter
        b_next = -K′ * (cholesky(effective_cov(Σ_AA, b, σ_x)) \ a)
        Δ = norm(b_next - b)
        b, iters = b_next, j
        if Δ ≤ rtol * (1 + norm(b))
            converged = true
            break
        end
    end
    converged || @warn "NIGP fixed-point iteration did not converge in $max_iter iterations"

    C = cholesky(effective_cov(Σ_AA, b, σ_x))
    return GPPosterior(C, C \ a, b, iters)
end

# Standard GPR with output noise only = theorem with b = b^[-1] = 0
function solve_standard_gp(y_star, z_star, obs_types, kernel, σ_y_std, σ_y_der)
    Σ_AA, a = assemble(y_star, z_star, obs_types, kernel, σ_y_std, σ_y_der)
    C = cholesky(Symmetric(Σ_AA))
    return GPPosterior(C, C \ a, zeros(length(y_star)), 0)
end

function predict(post::GPPosterior, y_test, y_star, obs_types, kernel::SEKernel)
    Cx = cross_cov(kernel, y_star, obs_types, y_test)
    m  = -(Cx' * post.w)
    V  = post.C.L \ Cx
    v  = kernel.σ_f^2 .- vec(sum(abs2, V; dims=1))
    return m, max.(v, 0.0)
end

# ==============================================================================
# 4. MCMC reference for Z̊ (random-walk Metropolis on ϵ, Z marginalised)
# ==============================================================================

function log_target(ϵ, y_star, z_star, obs_types, kernel, σ_x, noise_var)
    x = y_star .- ϵ
    C = cholesky(Symmetric(gram_matrix(kernel, x, obs_types) + Diagonal(noise_var)); check=false)
    issuccess(C) || return -Inf
    α = C.L \ z_star
    log_prior = -0.5 * sum(abs2, ϵ) / σ_x^2           # up to a constant
    return log_prior - 0.5 * (logdet(C) + sum(abs2, α))
end

function run_chain(rng::AbstractRNG, logp, n; σ_init, n_samples, burn_in, step_size)
    ϵ  = σ_init .* randn(rng, n)          # over-dispersed start drawn from the prior
    lp = logp(ϵ)
    samples = Matrix{Float64}(undef, n, n_samples)
    accepts = 0
    for iter in 1:(burn_in + n_samples)
        ϵ_prop  = ϵ .+ step_size .* randn(rng, n)
        lp_prop = logp(ϵ_prop)
        if log(rand(rng)) < lp_prop - lp
            ϵ, lp = ϵ_prop, lp_prop
            iter > burn_in && (accepts += 1)
        end
        iter > burn_in && (samples[:, iter - burn_in] = ϵ)
    end
    return samples, accepts / n_samples
end

# Gelman–Rubin R̂ per component of ϵ
function gelman_rubin(chains::Vector{<:AbstractMatrix})
    N = size(first(chains), 2)
    means = reduce(hcat, [vec(mean(c; dims=2)) for c in chains])
    W = vec(mean(reduce(hcat, [vec(var(c; dims=2)) for c in chains]); dims=2))
    B = N .* vec(var(means; dims=2))
    return sqrt.(((N - 1) / N .* W .+ B ./ N) ./ W)
end

function predict_mcmc(ϵ_samples, y_test, y_star, z_star, obs_types, kernel::SEKernel, noise_var)
    S, nt = size(ϵ_samples, 2), length(y_test)
    M, V = zeros(nt, S), zeros(nt, S)
    for s in 1:S
        x  = y_star .- view(ϵ_samples, :, s)
        C  = cholesky(Symmetric(gram_matrix(kernel, x, obs_types) + Diagonal(noise_var)))
        Cx = cross_cov(kernel, x, obs_types, y_test)
        M[:, s] = Cx' * (C \ z_star)
        V[:, s] = kernel.σ_f^2 .- vec(sum(abs2, C.L \ Cx; dims=1))
    end
    # law of total variance over the mixture
    return vec(mean(M; dims=2)), vec(mean(V; dims=2)) .+ vec(var(M; dims=2))
end

# ==============================================================================
# 5. Comparison metrics
# ==============================================================================

# KL( N(m1,v1) ‖ N(m2,v2) )
gauss_kl(m1, v1, m2, v2) = 0.5 * (log(v2 / v1) + (v1 + (m1 - m2)^2) / v2 - 1)

function metrics(m, v, m_ref, v_ref, f_true)
    return (rmse_mean_vs_mcmc = sqrt(mean(abs2, m .- m_ref)),
            max_std_diff      = maximum(abs, sqrt.(v) .- sqrt.(v_ref)),
            mean_kl_from_mcmc = mean(gauss_kl.(m_ref, v_ref, m, v)),
            rmse_vs_truth     = sqrt(mean(abs2, m .- f_true)),
            coverage_2σ       = mean(abs.(f_true .- m) .<= 2 .* sqrt.(v)))
end

# ==============================================================================
# 6. Experiment
# ==============================================================================

function main(; master_seed::Integer = 20261106, outdir::AbstractString = "Test2/v2/")
    mkpath(outdir)

    # --- configuration (hyperparameters as in the original experiment) --------
    σ_x, σ_y_std, σ_y_der = 0.2, 0.1, 0.1
    kernel = SEKernel(1.0, 1.0)
    n_std, n_der = 12, 5
    y_test = collect(range(-4.0, 4.0, length=120))
    n_chains, n_samples, burn_in, step_size = 4, 30000, 1000, 0.03   # 20 000 draws in total

    # --- seeds: master → independent children, data seeds drawn first ---------
    seeder      = StableRNG(master_seed)
    seed_ε      = rand(seeder, UInt32)
    seed_η      = rand(seeder, UInt32)
    chain_seeds = rand(seeder, UInt32, n_chains)
    @info "Seeds" master_seed seed_ε seed_η chain_seeds

    # --- data -------------------------------------------------------------------
    data = generate_mixed_data(StableRNG(seed_ε), StableRNG(seed_η), n_std, n_der;
                               σ_x, σ_y_std, σ_y_der)
    (; y_star, z_star, obs_types) = data
    noise_var = noise_variances(obs_types, σ_y_std, σ_y_der)

    # --- analytical posteriors (deterministic given data) ----------------------
    post_nigp = solve_nigp(y_star, z_star, obs_types, kernel, σ_x, σ_y_std, σ_y_der)
    post_std  = solve_standard_gp(y_star, z_star, obs_types, kernel, σ_y_std, σ_y_der)
    @info "NIGP fixed point reached after $(post_nigp.iterations) iterations"

    m_nigp, var_nigp = predict(post_nigp, y_test, y_star, obs_types, kernel)
    m_std,  var_std  = predict(post_std,  y_test, y_star, obs_types, kernel)

    # --- MCMC reference (one RNG per chain → thread-count independent) --------
    logp = ϵ -> log_target(ϵ, y_star, z_star, obs_types, kernel, σ_x, noise_var)
    chains = Vector{Matrix{Float64}}(undef, n_chains)
    acc    = Vector{Float64}(undef, n_chains)
    Threads.@threads for c in 1:n_chains
        chains[c], acc[c] = run_chain(StableRNG(chain_seeds[c]), logp, length(y_star);
                                      σ_init=σ_x, n_samples, burn_in, step_size)
    end
    R̂ = gelman_rubin(chains)
    @printf("MCMC acceptance rates: %s   max R̂ = %.4f\n",
            join((@sprintf("%.1f%%", 100a) for a in acc), ", "), maximum(R̂))
    maximum(R̂) > 1.01 && @warn "R̂ > 1.01: increase n_samples / burn_in"

    ϵ_samples = reduce(hcat, chains)
    m_mcmc, var_mcmc = predict_mcmc(ϵ_samples, y_test, y_star, z_star, obs_types, kernel, noise_var)

    # --- quantitative comparison ------------------------------------------------
    f_true = sin.(y_test)
    met_nigp = metrics(m_nigp, var_nigp, m_mcmc, var_mcmc, f_true)
    met_std  = metrics(m_std,  var_std,  m_mcmc, var_mcmc, f_true)
    met_mcmc = metrics(m_mcmc, var_mcmc, m_mcmc, var_mcmc, f_true)

    println("\nComparison on y_test ∈ [-4, 4] (reference: MCMC Z̊; truth: sin)")
    @printf("%-14s %14s %12s %14s %13s %12s\n",
            "method", "RMSE mean–MC", "max |Δσ|", "mean KL(MC‖·)", "RMSE vs sin", "2σ coverage")
    for (name, mt) in (("MCMC Z̊", met_mcmc), ("NIGP S", met_nigp), ("Standard GP", met_std))
        @printf("%-14s %14.4e %12.4e %14.4e %13.4e %12.3f\n", name,
                mt.rmse_mean_vs_mcmc, mt.max_std_diff, mt.mean_kl_from_mcmc,
                mt.rmse_vs_truth, mt.coverage_2σ)
    end

    # --- save everything needed to reproduce / re-plot -------------------------
    jldsave(joinpath(outdir, "plot_data.jld2");
            y_test, m_mcmc, var_mcmc, m_nigp, var_nigp, m_std, var_std,
            obs_types, y_star, z_star, x_true = data.x_true, ϵ_true = data.ϵ_true,
            b_nigp = post_nigp.b, R̂, acceptance = acc,
            master_seed, seed_ε, seed_η, chain_seeds,
            config = (; σ_x, σ_y_std, σ_y_der, ℓ = kernel.ℓ, σ_f = kernel.σ_f,
                        n_std, n_der, n_chains, n_samples, burn_in, step_size),
            julia_version = string(VERSION),
            metrics = (; nigp = met_nigp, standard_gp = met_std))

    # --- plots ------------------------------------------------------------------
    gr()
    idx_std = findall(==(:std), obs_types)
    idx_der = findall(==(:der), obs_types)

    p1 = plot(y_test, f_true, label=L"truth $\sin(y)$", color=:gray, lw=1, ls=:dot,
              xlabel=L"y", ylabel=L"z", legend=:outertop, legendcolumns=3, title="NIGP vs standard GP vs sampling")
    plot!(p1, y_test, m_mcmc, ribbon=2 .* sqrt.(var_mcmc), fillalpha=0.20,
          label=L"MCMC $\mathring{Z}$", color=:royalblue, lw=2)
    plot!(p1, y_test, m_nigp, ribbon=2 .* sqrt.(var_nigp), fillalpha=0.15,
          label=L"NIGP $S$", color=:darkorange, ls=:dash, lw=2)
    plot!(p1, y_test, m_std, ribbon=2 .* sqrt.(var_std), fillalpha=0.10,
          label="GP (noisy output only)", color=:seagreen, ls=:dashdot, lw=2)
    scatter!(p1, y_star[idx_std], z_star[idx_std], color=:crimson,
             label=L"noisy $(y^\ast,z^\ast)$", ms=4, msw=0)
    scatter!(p1, y_star[idx_der], z_star[idx_der], color=:purple, shape=:utriangle,
             label=L"noisy deriv. obs $(y^\ast,\dot z^\ast)$", ms=5, msw=0)

    p2 = plot(y_test, sqrt.(var_mcmc), label=L"MCMC $\sigma(\mathring{Z})$",
              color=:royalblue, lw=2, xlabel=L"y", ylabel=L"\sigma",
              legend=:outertop, legendcolumns=3, title="Posterior standard deviation")
    plot!(p2, y_test, sqrt.(var_nigp), label=L"NIGP $\sigma(S)$", color=:darkorange, ls=:dash, lw=2)
    plot!(p2, y_test, sqrt.(var_std), label="GP (noisy output only) σ", color=:seagreen, ls=:dashdot, lw=2)

    p3 = plot(y_test, m_nigp .- m_mcmc, label=L"NIGP $-$ MCMC", color=:darkorange, ls=:dash, lw=2,
              xlabel=L"y", ylabel="mean error vs. MCMC", legend=:outertop, legendcolumns=2)
    plot!(p3, y_test, m_std .- m_mcmc, label=L"Standard GP $-$ MCMC", color=:seagreen, ls=:dashdot, lw=2)
    hline!(p3, [0.0], color=:black, lw=0.5, label=false)

    p4 = plot(y_test, var_nigp .- var_mcmc, label=L"NIGP $-$ MCMC", color=:darkorange, ls=:dash, lw=2,
              xlabel=L"y", ylabel="variance error vs. MCMC", legend=:outertop, legendcolumns=2)
    plot!(p4, y_test, var_std .- var_mcmc, label=L"Standard GP $-$ MCMC", color=:seagreen, ls=:dashdot, lw=2)
    hline!(p4, [0.0], color=:black, lw=0.5, label=false)

    #plot_all = plot(p1, p2, p3, p4, layout=(4, 1), size=(800, 1250), dpi=300)
	plot_all = plot(p1, p2, layout=(2, 1), size=(800, 600), dpi=300)

    savefig(p1,       joinpath(outdir, "t2.pdf"))
    savefig(p2,       joinpath(outdir, "t2_std.pdf"))
    savefig(p3,       joinpath(outdir, "t2_mean_err.pdf"))
    savefig(p4,       joinpath(outdir, "t2_var_err.pdf"))
    savefig(plot_all, joinpath(outdir, "t2_joint.pdf"))

    return (; data, post_nigp, post_std, m_mcmc, var_mcmc, m_nigp, var_nigp, m_std, var_std,
              met_nigp, met_std, R̂, acc)
end

results = main()
