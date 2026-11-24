# ==============================================================================
# NIGP_test1_reproducible.jl
#
# Reproducible version of Test 1:
#   * analytical NIGP S (fixed-point iteration of the main theorem)
#   * "exact" posterior Z̊ via Metropolis–Hastings over the input errors ε
#   * standard GP regression with output noise only (input noise ignored)
#
# Reported metrics (identical to the Test 2 table), all on the full y_test grid:
#   RMSE mean–MC   : RMSE between posterior mean and the MCMC mean of Z̊
#   max|Δσ|        : max over y_test of |σ_method − σ_Z̊|
#   KL(Z̊ ‖ ·)      : mean over y_test of KL(N(μ_Z̊,σ²_Z̊) ‖ N(μ,σ²))
#   RMSE vs sin    : RMSE between posterior mean and the true function
#   2σ coverage    : fraction of y_test with |sin(y) − μ(y)| ≤ 2σ(y)
#
# Reproducibility practices:
#   1. No global RNG state: every random draw uses an explicitly passed RNG.
#   2. StableRNGs.jl: the stream is guaranteed identical across Julia versions
#      (Random.default_rng / Xoshiro streams are NOT guaranteed stable).
#   3. Independent, named seeds per stochastic component (data, MCMC), so
#      changing e.g. the MCMC length does not change the data set.
#   4. Only rand(rng) / randn(rng) are used (no Distributions.jl samplers,
#      whose algorithms may change between package versions).
#   5. Seeds, Julia version and the full package manifest are saved next to
#      the results. Run inside a project with a committed Manifest.toml.
# ==============================================================================

using LinearAlgebra
using Random
using Statistics
using Printf
using Pkg
using StableRNGs
using Plots
using LaTeXStrings
using JLD2

# ------------------------------------------------------------------------------
# 0. Experiment configuration (all settings in one place)
# ------------------------------------------------------------------------------

const SEEDS = (data = 20260903, mcmc = 20260904)

const CONFIG = (
    n_obs       = 15,
    σ_x         = 0.25,              # input-noise std  (Σ_ε = σ_x² I)
    σ_y         = 0.10,              # output-noise std (Σ_η = σ_y² I)
    ℓ           = 1.0,
    σ_f         = 1.0,
    y_range     = (-3.0, 3.0),
    y_test      = range(-4.0, 4.0, length = 120),
    mcmc        = (n_samples = 4000, burn_in = 1000, step_size = 0.04),
    fixed_point = (max_iter = 200, tol = 1e-10),
)

const f_true = sin
const OUTDIR = joinpath(@__DIR__, "Test1_v2")

# ------------------------------------------------------------------------------
# 1. Kernel
# ------------------------------------------------------------------------------

struct SEKernel{T<:Real}
    ℓ::T
    σ_f::T
end

(k::SEKernel)(x, x′) = k.σ_f^2 * exp(-0.5 * ((x - x′) / k.ℓ)^2)

# ∂k(x, x′)/∂x
dk_dx1(k::SEKernel, x, x′) = -(x - x′) / k.ℓ^2 * k(x, x′)

kernel_matrix(k, xs, ys) = [k(x, y) for x in xs, y in ys]

# ------------------------------------------------------------------------------
# 2. Synthetic data
# ------------------------------------------------------------------------------

function generate_data(rng::AbstractRNG, n; σ_x, σ_y, y_range)
    y_star = collect(range(y_range..., length = n))
    ϵ_true = σ_x .* randn(rng, n)
    η_true = σ_y .* randn(rng, n)
    x_true = y_star .- ϵ_true                 # y* = x + ε
    z_star = f_true.(x_true) .+ η_true        # z* = f(x) + η
    return (; y_star, z_star, x_true, ϵ_true, η_true)
end

# ------------------------------------------------------------------------------
# 3. Analytical NIGP (main theorem), zero prior mean m ≡ 0, f(y)(u) = u(y)
# ------------------------------------------------------------------------------

BΣB(b, σ_x) = Diagonal(σ_x^2 .* abs2.(b))     # B(b) Σ_ε B(b)ᵀ for d = 1

function solve_nigp(y_star, z_star, kernel::SEKernel, σ_x, σ_y; max_iter, tol)
    n    = length(y_star)
    Σ_AA = Symmetric(kernel_matrix(kernel, y_star, y_star) + σ_y^2 * I)
    K′   = [dk_dx1(kernel, yi, yk) for yi in y_star, yk in y_star]   # K′_ik
    f′m  = zeros(n)                       # f′(m) = ∇m(y_i*) = 0
    a    = zeros(n) .- z_star             # a_i = m(y_i*) − z_i*

    b = f′m - K′ * (cholesky(Σ_AA) \ a)   # b^[0]
    converged, iters, δ = false, 0, Inf
    for j in 1:max_iter
        C      = cholesky(Symmetric(Σ_AA + BΣB(b, σ_x)))
        b_next = f′m - K′ * (C \ a)       # b^[j+1]
        δ      = norm(b_next - b)
        b, iters = b_next, j
        if δ ≤ tol * (1 + norm(b))
            converged = true
            break
        end
    end
    converged || @warn "NIGP fixed-point iteration did not converge" iters δ

    C_eff = cholesky(Symmetric(Σ_AA + BΣB(b, σ_x)))
    return (; b, C_eff, a, Σ_AA, iters, converged)
end

# Standard GP: output noise only. Equivalent to the theorem with B ≡ 0.
function solve_standard_gp(y_star, z_star, kernel::SEKernel, σ_y)
    Σ_AA = Symmetric(kernel_matrix(kernel, y_star, y_star) + σ_y^2 * I)
    a    = zeros(length(y_star)) .- z_star
    return (; C = cholesky(Σ_AA), a)
end

# Posterior m(y) = −c(y)ᵀ C⁻¹ a,  k(y,y) − c(y)ᵀ C⁻¹ c(y)  (m ≡ 0)
function predict_gp(y_test, X, kernel::SEKernel, C::Cholesky, a)
    Kc = kernel_matrix(kernel, X, y_test)            # columns c(y)
    μ  = -(Kc' * (C \ a))
    V  = C.L \ Kc
    σ² = [kernel(y, y) for y in y_test] .- vec(sum(abs2, V; dims = 1))
    return μ, max.(σ², 0.0)
end

# ------------------------------------------------------------------------------
# 4. MCMC reference for Z̊ (random-walk Metropolis over ε)
# ------------------------------------------------------------------------------

function sample_mcmc(rng::AbstractRNG, y_star, z_star, kernel::SEKernel, σ_x, σ_y;
                     n_samples, burn_in, step_size)
    n = length(y_star)

    # log p(ε | z*) up to an additive constant
    function log_target(ϵ)
        x = y_star .- ϵ
        C = cholesky(Symmetric(kernel_matrix(kernel, x, x) + σ_y^2 * I); check = false)
        issuccess(C) || return -Inf
        α = C.L \ z_star
        return -0.5 * sum(abs2, ϵ) / σ_x^2 - 0.5 * (logdet(C) + sum(abs2, α))
    end

    ϵ_curr     = zeros(n)
    log_p_curr = log_target(ϵ_curr)
    samples    = zeros(n, n_samples)
    accepts    = 0

    for iter in 1:(burn_in + n_samples)
        ϵ_prop     = ϵ_curr .+ step_size .* randn(rng, n)
        log_p_prop = log_target(ϵ_prop)
        # exactly one uniform per iteration → RNG consumption is deterministic
        if log(rand(rng)) < log_p_prop - log_p_curr
            ϵ_curr, log_p_curr = ϵ_prop, log_p_prop
            iter > burn_in && (accepts += 1)
        end
        iter > burn_in && (samples[:, iter - burn_in] .= ϵ_curr)
    end

    return samples, accepts / n_samples
end

function predict_mcmc(y_test, y_star, z_star, kernel::SEKernel, σ_y, ϵ_samples)
    n_samples = size(ϵ_samples, 2)
    a = zeros(length(y_star)) .- z_star
    m_cond   = zeros(length(y_test), n_samples)
    var_cond = similar(m_cond)

    for s in 1:n_samples
        x_s = y_star .- @view(ϵ_samples[:, s])
        C_s = cholesky(Symmetric(kernel_matrix(kernel, x_s, x_s) + σ_y^2 * I))
        m_cond[:, s], var_cond[:, s] = predict_gp(y_test, x_s, kernel, C_s, a)
    end

    # laws of total expectation / variance
    m = vec(mean(m_cond; dims = 2))
    v = vec(mean(var_cond; dims = 2)) .+ vec(var(m_cond; dims = 2))
    return m, v
end

# ------------------------------------------------------------------------------
# 5. Comparison metrics (same columns as the Test 2 table)
# ------------------------------------------------------------------------------

# KL( N(m1,v1) ‖ N(m2,v2) ).
# Used with (m1,v1) = MCMC moments of the NON-Gaussian Z̊(y), i.e. KL(P_G ‖ Q) with P_G the
# moment-matched Gaussian of P = law(Z̊(y)). Exact identity: KL(P‖Q) = KL(P‖P_G) + KL(P_G‖Q),
# so this is a lower bound on the true pointwise KL, and differences between methods are exact
# (the negentropy KL(P‖P_G) does not depend on Q).
gauss_kl(μ0, v0, μ1, v1) = 0.5 * (log(v1 / v0) + (v0 + (μ0 - μ1)^2) / v1 - 1)

# All metrics on the full y_test grid; reference = MCMC moments of Z̊.
function compare(name, latex_name, μ, v, μ_ref, v_ref, y_test)
    ftrue = f_true.(y_test)
    σ, σ_ref = sqrt.(v), sqrt.(v_ref)
    return (
        method        = name,
        latex_name    = latex_name,
        rmse_mean_ref = sqrt(mean(abs2, μ .- μ_ref)),                 # RMSE mean–MC
        max_std_ref   = maximum(abs, σ .- σ_ref),                     # max |Δσ|
        mean_kl_ref   = mean(gauss_kl.(μ_ref, v_ref, μ, v)),          # KL(Z̊ ‖ ·)
        rmse_true     = sqrt(mean(abs2, μ .- ftrue)),                 # RMSE vs sin
        coverage_2σ   = mean(abs.(ftrue .- μ) .≤ 2 .* σ),             # 2σ coverage
    )
end

# "$4.399 \times 10^{-2}$"; exact zero → "$0$"
function latex_sci(x)
    x == 0 && return "\$0\$"
    e = floor(Int, log10(abs(x)))
    m = x / 10.0^e
    if abs(round(m; digits = 3)) ≥ 10       # e.g. 9.9996 → 10.000
        m /= 10
        e += 1
    end
    return @sprintf("\$%.3f \\times 10^{%d}\$", m, e)
end

function print_table(rows)
    @printf("\n%-14s %14s %14s %14s %14s %12s\n", "method",
            "RMSE mean-MC", "max|Δσ|", "KL(Z̊‖·)", "RMSE vs sin", "2σ coverage")
    for r in rows
        @printf("%-14s %14.4e %14.4e %14.4e %14.4e %12.3f\n", r.method,
                r.rmse_mean_ref, r.max_std_ref, r.mean_kl_ref,
                r.rmse_true, r.coverage_2σ)
    end
    println("(MC = MCMC moments of Z̊; KL = mean over y_test of KL(Z̊ ‖ method) of",
            " Gaussian marginals; coverage = fraction of the $(length(CONFIG.y_test))",
            " test points with |sin(y) − μ(y)| ≤ 2σ(y); all on y_test ∈ ",
            "[$(first(CONFIG.y_test)), $(last(CONFIG.y_test))])")

    println("\nLaTeX rows:")
    for r in rows
        @printf("\t%s & %s & %s & %s & %s & \$%.3f\$ \\\\\n", r.latex_name,
                latex_sci(r.rmse_mean_ref), latex_sci(r.max_std_ref),
                latex_sci(r.mean_kl_ref), latex_sci(r.rmse_true), r.coverage_2σ)
    end
end

# ------------------------------------------------------------------------------
# 6. Main
# ------------------------------------------------------------------------------

function main()
    mkpath(OUTDIR)
    c      = CONFIG
    kernel = SEKernel(c.ℓ, c.σ_f)
    y_test = collect(c.y_test)

    # independent RNG streams
    rng_data = StableRNG(SEEDS.data)
    rng_mcmc = StableRNG(SEEDS.mcmc)

    data = generate_data(rng_data, c.n_obs; σ_x = c.σ_x, σ_y = c.σ_y, y_range = c.y_range)
    (; y_star, z_star, x_true) = data

    # (a) analytical NIGP S
    nigp = solve_nigp(y_star, z_star, kernel, c.σ_x, c.σ_y; c.fixed_point...)
    m_nigp, var_nigp = predict_gp(y_test, y_star, kernel, nigp.C_eff, nigp.a)
    println("NIGP fixed point: converged = $(nigp.converged) after $(nigp.iters) iterations")

    # (b) standard GP, input noise ignored
    gp = solve_standard_gp(y_star, z_star, kernel, c.σ_y)
    m_gp, var_gp = predict_gp(y_test, y_star, kernel, gp.C, gp.a)

    # (c) MCMC reference Z̊
    ϵ_samples, acc_rate = sample_mcmc(rng_mcmc, y_star, z_star, kernel, c.σ_x, c.σ_y; c.mcmc...)
    @printf("MCMC acceptance rate: %.1f%%\n", 100acc_rate)
    m_mcmc, var_mcmc = predict_mcmc(y_test, y_star, z_star, kernel, c.σ_y, ϵ_samples)

    # (d) metrics (Z̊ row: reference vs itself → first three columns are 0)
    rows = [compare("Z̊ (MCMC)",    "\$\\mathring{Z}\$", m_mcmc, var_mcmc, m_mcmc, var_mcmc, y_test),
            compare("NIGP (S)",    "NIGP \$S\$",        m_nigp, var_nigp, m_mcmc, var_mcmc, y_test),
            compare("Standard GP", "GP",                m_gp,   var_gp,   m_mcmc, var_mcmc, y_test)]
    print_table(rows)

    # (e) save results + provenance
    @save joinpath(OUTDIR, "plot_data.jld2") y_test m_mcmc var_mcmc m_nigp var_nigp m_gp var_gp y_star z_star x_true ϵ_samples acc_rate rows SEEDS CONFIG
    open(joinpath(OUTDIR, "environment.txt"), "w") do io
        println(io, "Julia version: ", VERSION)
        println(io, "Seeds: ", SEEDS)
        println(io, "Config: ", CONFIG)
        println(io, "NIGP iterations: ", nigp.iters, ", converged: ", nigp.converged)
        println(io, "MCMC acceptance rate: ", acc_rate, "\n")
        Pkg.status(; io = io, mode = Pkg.PKGMODE_MANIFEST)
    end

    # (f) plots
    gr(fmt = :png)
    ribbon(v) = 2 .* sqrt.(v)

    p1 = plot(y_test, f_true.(y_test), color = :gray, lw = 1, ls = :dot,
              label = L"True function $\sin(x)$",
              title = "NIGP vs. standard GP vs. sampling",
              xlabel = L"Input ($y$)", ylabel = L"Output ($z$)", legend=:outertop, legend_columns=3)
    plot!(p1, y_test, m_mcmc, ribbon = ribbon(var_mcmc), fillalpha = 0.20,
          label = L"MCMC $(\mathring{Z})$", color = :royalblue, lw = 2)
    plot!(p1, y_test, m_nigp, ribbon = ribbon(var_nigp), fillalpha = 0.15,
          label = L"NIGP ($S$)", color = :darkorange, ls = :dash, lw = 2)
    plot!(p1, y_test, m_gp, ribbon = ribbon(var_gp), fillalpha = 0.10,
          label = "GP (output noise only)", color = :forestgreen, ls = :dashdot, lw = 2)
    scatter!(p1, y_star, z_star, color = :crimson, ms = 4,
             label = L"Noisy $(y^\ast, z^\ast)$")
    scatter!(p1, x_true, z_star, color = :black, marker = :xcross, ms = 4,
             label = L"Output noisy $(x, z^\ast)$")

    p2 = plot(y_test, sqrt.(var_mcmc), label = L"MCMC $\sigma_{\mathring{Z}}$",
              color = :royalblue, lw = 2,
              title = "Posterior standard deviation", xlabel = L"Input ($y$)", ylabel = "Std dev", legend=:top, legend_columns=3)
    plot!(p2, y_test, sqrt.(var_nigp), label = L"NIGP $\sigma_S$",
          color = :darkorange, lw = 2, ls = :dash)
    plot!(p2, y_test, sqrt.(var_gp), label = "Standard GP",
          color = :forestgreen, lw = 2, ls = :dashdot)

    p3 = plot(y_test, abs.(m_nigp .- m_mcmc), label = "NIGP", color = :darkorange, lw = 2, ls = :dash,
              title = "Absolute deviation of posterior mean from MCMC",
              xlabel = L"Input ($y$)", ylabel = L"$|\mu - \mu_{\mathrm{MCMC}}|$")
    plot!(p3, y_test, abs.(m_gp .- m_mcmc), label = "GP (output noise only)",
          color = :forestgreen, lw = 2, ls = :dashdot)

    p_all = plot(p1, p2, p3, layout = (3, 1), size = (800, 950), dpi = 300)

    savefig(p1,    joinpath(OUTDIR, "test1.pdf"))
    savefig(p2,    joinpath(OUTDIR, "test1_std.pdf"))
    savefig(p3,    joinpath(OUTDIR, "test1_mean_error.pdf"))
    savefig(p_all, joinpath(OUTDIR, "test1_overview.pdf"))

    return (; data, nigp, m_nigp, var_nigp, m_gp, var_gp, m_mcmc, var_mcmc, rows)
end

results = main()
