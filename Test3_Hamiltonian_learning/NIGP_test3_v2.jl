# ==============================================================================
# NIGP_test3_reproducible.jl
#
# Reproducible version of Test 3: Hamiltonian learning for the mathematical
# pendulum H(q,p) = p²/2 + 1 − cos(q) from noisy vector-field observations
#   v1 = ∂_p H,   v2 = −∂_q H
# taken at noisy phase-space locations, plus a noise-free anchor H(0,0) = 0.
#
# Methods compared:
#   * analytical NIGP S (fixed-point iteration of the main theorem)
#   * "exact" posterior Z̊ via Metropolis–Hastings over the input errors ε
#   * standard GP regression with output noise only (input noise ignored,
#     i.e. the theorem with B ≡ 0, b^[-1] = 0)
#
# Reported metrics (identical to Test 1 / Test 2), all on the full test grid:
#   RMSE mean–MC   : RMSE between posterior mean and the MCMC mean of Z̊
#   max|Δσ|        : max over the grid of |σ_method − σ_Z̊|
#   KL(Z̊ ‖ ·)      : mean over the grid of KL(N(μ_Z̊,σ²_Z̊) ‖ N(μ,σ²))
#   RMSE vs H      : RMSE between posterior mean and the true Hamiltonian
#   2σ coverage    : fraction of grid points with |H − μ| ≤ 2σ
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

const SEEDS = (data = 20261106, mcmc = 20261107)

const CONFIG = (
    n_locs      = 18,                         # number of noisy phase-space locations
    σ_x         = 0.15,                       # input-noise std  (Σ_ε blocks σ_x² I₂)
    σ_y         = 0.05,                       # output-noise std (Σ_η = σ_y² I)
    σ_y_anchor  = 1e-6,                       # jitter for the anchor H(0,0) = 0
    ℓ           = 1.5,
    σ_f         = 2.0,
    loc_range   = (-2.5, 2.5),                # y* ~ U(loc_range)²
    q_test      = range(-3.0, 3.0, length = 30),
    p_test      = range(-3.0, 3.0, length = 30),
    mcmc        = (n_samples = 80_000, burn_in = 300, step_size = 0.06),
    fixed_point = (max_iter = 200, tol = 1e-10),
)

H_true(q, p) = 0.5 * p^2 + 1 - cos(q)
const OUTDIR = joinpath(@__DIR__, "Test3_v2")

# ------------------------------------------------------------------------------
# 1. Kernel and observables
# ------------------------------------------------------------------------------

struct SEKernel{T<:Real}
    ℓ::T
    σ_f::T
end

# ∂^{n1}_{Δ1} ∂^{n2}_{Δ2} K(Δ) with K(Δ) = σ_f² exp(−|Δ|²/(2ℓ²)), Δ = y − y′
function k_derivs(k::SEKernel, n1::Int, n2::Int, d1::Real, d2::Real)
    ℓ = k.ℓ
    K = k.σ_f^2 * exp(-0.5 * (d1^2 + d2^2) / ℓ^2)
    (n1, n2) == (0, 0) && return K
    (n1, n2) == (1, 0) && return -d1 / ℓ^2 * K
    (n1, n2) == (0, 1) && return -d2 / ℓ^2 * K
    (n1, n2) == (2, 0) && return (d1^2 - ℓ^2) / ℓ^4 * K
    (n1, n2) == (0, 2) && return (d2^2 - ℓ^2) / ℓ^4 * K
    (n1, n2) == (1, 1) && return d1 * d2 / ℓ^4 * K
    (n1, n2) == (3, 0) && return -d1 * (d1^2 - 3ℓ^2) / ℓ^6 * K
    (n1, n2) == (0, 3) && return -d2 * (d2^2 - 3ℓ^2) / ℓ^6 * K
    (n1, n2) == (2, 1) && return -d2 * (d1^2 - ℓ^2) / ℓ^6 * K
    (n1, n2) == (1, 2) && return -d1 * (d2^2 - ℓ^2) / ℓ^6 * K
    error("Derivative degree ($n1, $n2) not implemented.")
end

# Observables: :val = H,  :v1 = ∂₂H = ∂_p H,  :v2 = −∂₁H = −∂_q H.
# Returns (sign, #∂_{Δ1}, #∂_{Δ2}) such that
# cov(o1 H(y), o2 H(y′)) = sign · ∂^{n1}_{Δ1} ∂^{n2}_{Δ2} K(y − y′)   (∂_{y′} = −∂_Δ).
function op_desc(o1::Symbol, o2::Symbol)
    (o1, o2) == (:val, :val) && return (1.0, 0, 0)
    (o1, o2) == (:val, :v1)  && return (-1.0, 0, 1)
    (o1, o2) == (:val, :v2)  && return (1.0, 1, 0)
    (o1, o2) == (:v1,  :val) && return (1.0, 0, 1)
    (o1, o2) == (:v1,  :v1)  && return (-1.0, 0, 2)
    (o1, o2) == (:v1,  :v2)  && return (1.0, 1, 1)
    (o1, o2) == (:v2,  :val) && return (-1.0, 1, 0)
    (o1, o2) == (:v2,  :v1)  && return (1.0, 1, 1)
    (o1, o2) == (:v2,  :v2)  && return (-1.0, 2, 0)
    error("Unknown observable pair ($o1, $o2).")
end

# f(y1)_[1] g(y2)_[2] k(·,·)
function cov_obs(k::SEKernel, o1, o2, y1, y2)
    s, n1, n2 = op_desc(o1, o2)
    return s * k_derivs(k, n1, n2, y1[1] - y2[1], y1[2] - y2[2])
end

# ∇f(y1)_[1] g(y2)_[2] k(·,·)  ∈ ℝ²   (block K′_ik of the theorem)
function grad_cov_obs(k::SEKernel, o1, o2, y1, y2)
    s, n1, n2 = op_desc(o1, o2)
    d1, d2 = y1[1] - y2[1], y1[2] - y2[2]
    return (s * k_derivs(k, n1 + 1, n2, d1, d2), s * k_derivs(k, n1, n2 + 1, d1, d2))
end

gram(k::SEKernel, ops, X) =
    [cov_obs(k, ops[i], ops[j], X[i], X[j]) for i in eachindex(X), j in eachindex(X)]

# columns c(y) = (f(x_i)_[1] k(·, y))_i for all test points y
cross_cov(k::SEKernel, ops, X, test_pts) =
    [cov_obs(k, ops[i], :val, X[i], t) for i in eachindex(X), t in test_pts]

# ------------------------------------------------------------------------------
# 2. Synthetic data (mathematical pendulum)
# ------------------------------------------------------------------------------

function generate_data(rng::AbstractRNG, n_locs; σ_x, σ_y, σ_y_anchor, loc_range)
    lo, hi = loc_range
    Y = lo .+ (hi - lo) .* rand(rng, 2, n_locs)   # observed locations y*
    ϵ = σ_x .* randn(rng, 2, n_locs)              # input errors
    X = Y .- ϵ                                    # true locations x = y* − ε
    η = σ_y .* randn(rng, 2, n_locs)              # output errors

    # observation 1: noise-free anchor H(0,0) = 0 (loc = 0 ⇒ no input noise)
    pos = NTuple{2,Float64}[(0.0, 0.0)]
    ops = Symbol[:val]
    z   = Float64[0.0]
    loc = Int[0]
    σy  = Float64[σ_y_anchor]

    for i in 1:n_locs
        y    = (Y[1, i], Y[2, i])
        q, p = X[1, i], X[2, i]
        push!(pos, y, y)                      # both components share location and ε_i
        push!(ops, :v1, :v2)
        push!(z, p + η[1, i], -sin(q) + η[2, i])
        push!(loc, i, i)
        push!(σy, σ_y, σ_y)
    end

    obs = (; pos, ops, z, loc, σ_y = σy)
    return (; obs, Y, X_true = X, ϵ_true = ϵ, η_true = η)
end

# positions x_i = y_i* − ε_{loc(i)} (anchor unchanged)
perturb(obs, ϵ) = [l == 0 ? y : (y[1] - ϵ[1, l], y[2] - ϵ[2, l])
                   for (y, l) in zip(obs.pos, obs.loc)]

# ------------------------------------------------------------------------------
# 3. Analytical NIGP (main theorem), zero prior mean m ≡ 0
# ------------------------------------------------------------------------------

# Σ_ε ∈ ℝ^{2n×2n}: observations at the same location share the same ε,
# so Cov(ε_i, ε_j) = σ_x² I₂ whenever loc(i) = loc(j) ≠ 0.
function Σ_eps(obs, σ_x)
    n = length(obs.z)
    Σ = zeros(2n, 2n)
    for j in 1:n, i in 1:n
        li = obs.loc[i]
        if li != 0 && li == obs.loc[j]
            Σ[2i-1, 2j-1] = σ_x^2
            Σ[2i,   2j]   = σ_x^2
        end
    end
    return Σ
end

# B(b) ∈ ℝ^{n×2n}: block-diagonal with row blocks b_iᵀ
function Bmat(b)
    n = length(b) ÷ 2
    B = zeros(n, 2n)
    for i in 1:n
        B[i, 2i-1] = b[2i-1]
        B[i, 2i]   = b[2i]
    end
    return B
end

function solve_nigp(obs, kernel::SEKernel, σ_x; max_iter, tol)
    n    = length(obs.z)
    Σ_AA = Symmetric(gram(kernel, obs.ops, obs.pos) + Diagonal(obs.σ_y .^ 2))
    K′   = zeros(2n, n)
    for k in 1:n, i in 1:n
        g = grad_cov_obs(kernel, obs.ops[i], obs.ops[k], obs.pos[i], obs.pos[k])
        K′[2i-1, k], K′[2i, k] = g
    end
    Σε  = Σ_eps(obs, σ_x)
    f′m = zeros(2n)                          # f′(m) = 0 for m ≡ 0
    a   = zeros(n) .- obs.z                  # a_i = f(y_i*)(m) − z_i*

    eff_cov(b) = (B = Bmat(b); Symmetric(Σ_AA + B * Σε * B'))

    b = f′m - K′ * (cholesky(Σ_AA) \ a)      # b^[0]  (from b^[-1] = 0)
    converged, iters, δ = false, 0, Inf
    for j in 1:max_iter
        b_next = f′m - K′ * (cholesky(eff_cov(b)) \ a)   # b^[j+1]
        δ      = norm(b_next - b)
        b, iters = b_next, j
        if δ ≤ tol * (1 + norm(b))
            converged = true
            break
        end
    end
    converged || @warn "NIGP fixed-point iteration did not converge" iters δ

    C_eff = cholesky(eff_cov(b))
    return (; b, C_eff, a, Σ_AA, iters, converged)
end

# Standard GP: output noise only. Equivalent to the theorem with B ≡ 0.
function solve_standard_gp(obs, kernel::SEKernel)
    Σ_AA = Symmetric(gram(kernel, obs.ops, obs.pos) + Diagonal(obs.σ_y .^ 2))
    a    = zeros(length(obs.z)) .- obs.z
    return (; C = cholesky(Σ_AA), a)
end

# Posterior of H:  μ(y) = −c(y)ᵀ C⁻¹ a,  σ²(y) = k(y,y) − c(y)ᵀ C⁻¹ c(y)   (m ≡ 0)
function predict_gp(test_pts, X, ops, kernel::SEKernel, C::Cholesky, a)
    Kc = cross_cov(kernel, ops, X, test_pts)
    μ  = -(Kc' * (C \ a))
    V  = C.L \ Kc
    σ² = kernel.σ_f^2 .- vec(sum(abs2, V; dims = 1))
    return μ, max.(σ², 0.0)
end

# ------------------------------------------------------------------------------
# 4. MCMC reference for Z̊ (random-walk Metropolis over ε ∈ ℝ^{2×n_locs})
# ------------------------------------------------------------------------------

function sample_mcmc(rng::AbstractRNG, obs, kernel::SEKernel, σ_x;
                     n_samples, burn_in, step_size)
    n_locs = maximum(obs.loc)
    Σ_η    = Diagonal(obs.σ_y .^ 2)

    # log p(ε | z*) up to an additive constant
    function log_target(ϵ)
        X = perturb(obs, ϵ)
        C = cholesky(Symmetric(gram(kernel, obs.ops, X) + Σ_η); check = false)
        issuccess(C) || return -Inf
        α = C.L \ obs.z
        return -0.5 * sum(abs2, ϵ) / σ_x^2 - 0.5 * (logdet(C) + sum(abs2, α))
    end

    ϵ_curr     = zeros(2, n_locs)
    log_p_curr = log_target(ϵ_curr)
    samples    = zeros(2, n_locs, n_samples)
    accepts    = 0

    for iter in 1:(burn_in + n_samples)
        ϵ_prop     = ϵ_curr .+ step_size .* randn(rng, 2, n_locs)
        log_p_prop = log_target(ϵ_prop)
        # exactly one uniform per iteration → RNG consumption is deterministic
        if log(rand(rng)) < log_p_prop - log_p_curr
            ϵ_curr, log_p_curr = ϵ_prop, log_p_prop
            iter > burn_in && (accepts += 1)
        end
        iter > burn_in && (samples[:, :, iter - burn_in] .= ϵ_curr)
    end

    return samples, accepts / n_samples
end

# Laws of total expectation / variance, accumulated in streaming form (Welford)
# so that memory does not scale with n_samples × n_test.
function predict_mcmc(test_pts, obs, kernel::SEKernel, ϵ_samples)
    S   = size(ϵ_samples, 3)
    N   = length(test_pts)
    a   = zeros(length(obs.z)) .- obs.z
    Σ_η = Diagonal(obs.σ_y .^ 2)

    μ̄  = zeros(N)      # running mean of conditional means
    M2 = zeros(N)      # running sum of squared deviations of conditional means
    v̄  = zeros(N)      # running mean of conditional variances

    for s in 1:S
        X = perturb(obs, @view ϵ_samples[:, :, s])
        C = cholesky(Symmetric(gram(kernel, obs.ops, X) + Σ_η))
        μ_s, v_s = predict_gp(test_pts, X, obs.ops, kernel, C, a)
        δ    = μ_s .- μ̄
        μ̄  .+= δ ./ s
        M2 .+= δ .* (μ_s .- μ̄)
        v̄  .+= (v_s .- v̄) ./ s
    end

    return μ̄, v̄ .+ M2 ./ (S - 1)     # var with (S−1) normalisation, as Statistics.var
end

# ------------------------------------------------------------------------------
# 5. Comparison metrics (same columns as Test 1 / Test 2)
# ------------------------------------------------------------------------------

# KL( N(m1,v1) ‖ N(m2,v2) ).
# Used with (m1,v1) = MCMC moments of the NON-Gaussian Z̊(y), i.e. KL(P_G ‖ Q) with P_G the
# moment-matched Gaussian of P = law(Z̊(y)). Exact identity: KL(P‖Q) = KL(P‖P_G) + KL(P_G‖Q),
# so this is a lower bound on the true pointwise KL, and differences between methods are exact.
gauss_kl(μ0, v0, μ1, v1) = 0.5 * (log(v1 / v0) + (v0 + (μ0 - μ1)^2) / v1 - 1)

# All metrics on the full test grid; reference = MCMC moments of Z̊.
function compare(name, latex_name, μ, v, μ_ref, v_ref, htrue)
    any(≤(0), v) && @warn "$name has zero variance at some test points; KL may be Inf"
    σ, σ_ref = sqrt.(v), sqrt.(v_ref)
    return (
        method        = name,
        latex_name    = latex_name,
        rmse_mean_ref = sqrt(mean(abs2, μ .- μ_ref)),                 # RMSE mean–MC
        max_std_ref   = maximum(abs, σ .- σ_ref),                     # max |Δσ|
        mean_kl_ref   = mean(gauss_kl.(μ_ref, v_ref, μ, v)),          # KL(Z̊ ‖ ·)
        rmse_true     = sqrt(mean(abs2, μ .- htrue)),                 # RMSE vs H
        coverage_2σ   = mean(abs.(htrue .- μ) .≤ 2 .* σ),             # 2σ coverage
    )
end

# "$4.399 \times 10^{-2}$"; exact zero → "$0$"
function latex_sci(x)
    x == 0 && return "\$0\$"
    e = floor(Int, log10(abs(x)))
    m = x / 10.0^e
    if abs(round(m; digits = 3)) ≥ 10
        m /= 10
        e += 1
    end
    return @sprintf("\$%.3f \\times 10^{%d}\$", m, e)
end

function print_table(rows, n_test)
    @printf("\n%-14s %14s %14s %14s %14s %12s\n", "method",
            "RMSE mean-MC", "max|Δσ|", "KL(Z̊‖·)", "RMSE vs H", "2σ coverage")
    for r in rows
        @printf("%-14s %14.4e %14.4e %14.4e %14.4e %12.3f\n", r.method,
                r.rmse_mean_ref, r.max_std_ref, r.mean_kl_ref,
                r.rmse_true, r.coverage_2σ)
    end
    q, p = CONFIG.q_test, CONFIG.p_test
    println("(MC = MCMC moments of Z̊; KL = mean over the grid of KL(Z̊ ‖ method) of",
            " Gaussian marginals; coverage = fraction of the $n_test grid points with",
            " |H(q,p) − μ(q,p)| ≤ 2σ(q,p); grid (q,p) ∈ [$(first(q)), $(last(q))] × ",
            "[$(first(p)), $(last(p))], $(length(q)) × $(length(p)))")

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

    Q, P     = collect(c.q_test), collect(c.p_test)
    nq, np   = length(Q), length(P)
    test_pts = vec([(q, p) for q in Q, p in P])     # column-major: q varies fastest
    tomat(v) = reshape(v, nq, np)                   # [i, j] ↔ (Q[i], P[j])
    H        = H_true.(Q, P')                       # nq × np

    # independent RNG streams
    rng_data = StableRNG(SEEDS.data)
    rng_mcmc = StableRNG(SEEDS.mcmc)

    data = generate_data(rng_data, c.n_locs; σ_x = c.σ_x, σ_y = c.σ_y,
                         σ_y_anchor = c.σ_y_anchor, loc_range = c.loc_range)
    (; obs, Y, X_true) = data

    # (a) analytical NIGP S
    nigp = solve_nigp(obs, kernel, c.σ_x; c.fixed_point...)
    m_nigp, var_nigp = predict_gp(test_pts, obs.pos, obs.ops, kernel, nigp.C_eff, nigp.a)
    println("NIGP fixed point: converged = $(nigp.converged) after $(nigp.iters) iterations")

    # (b) standard GP, input noise ignored
    gp = solve_standard_gp(obs, kernel)
    m_gp, var_gp = predict_gp(test_pts, obs.pos, obs.ops, kernel, gp.C, gp.a)

    # (c) MCMC reference Z̊
    ϵ_samples, acc_rate = sample_mcmc(rng_mcmc, obs, kernel, c.σ_x; c.mcmc...)
    @printf("MCMC acceptance rate: %.1f%%\n", 100acc_rate)
    m_mcmc, var_mcmc = predict_mcmc(test_pts, obs, kernel, ϵ_samples)

    # (d) metrics (Z̊ row: reference vs itself → first three columns are 0)
    h = vec(H)
    rows = [compare("Z̊ (MCMC)",    "\$\\mathring{Z}\$", m_mcmc, var_mcmc, m_mcmc, var_mcmc, h),
            compare("NIGP (S)",    "NIGP \$S\$",        m_nigp, var_nigp, m_mcmc, var_mcmc, h),
            compare("Standard GP", "GP",                m_gp,   var_gp,   m_mcmc, var_mcmc, h)]
    print_table(rows, length(test_pts))

    # grid-shaped fields
    M_mcmc, M_nigp, M_gp = tomat(m_mcmc), tomat(m_nigp), tomat(m_gp)
    S_mcmc, S_nigp, S_gp = tomat(sqrt.(var_mcmc)), tomat(sqrt.(var_nigp)), tomat(sqrt.(var_gp))
    rsdd_nigp = (S_nigp .- S_mcmc) ./ S_mcmc        # relative std difference
    rsdd_gp   = (S_gp   .- S_mcmc) ./ S_mcmc
    pt_q, pt_p = Y[1, :], Y[2, :]                   # observed locations y*

    # (e) save results + provenance
    jldsave(joinpath(OUTDIR, "hamiltonian_plot_data.jld2");
            Q_test = Q, P_test = P, H_true = H,
            m_mcmc = M_mcmc, var_mcmc = tomat(var_mcmc),
            m_nigp = M_nigp, var_nigp = tomat(var_nigp),
            m_gp   = M_gp,   var_gp   = tomat(var_gp),
            rsdd = rsdd_nigp, rsdd_gp, pt_q, pt_p,
            obs, Y, X_true, ϵ_true = data.ϵ_true, η_true = data.η_true,
            b_nigp = nigp.b, ϵ_samples, acc_rate, rows, SEEDS, CONFIG)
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
    lims = (extrema(Q), extrema(P))
    function panel(M; title, clims = :auto, color = :viridis)
        pl = contourf(Q, P, M'; title, clims, color, aspect_ratio = :equal,
                      xlabel = L"$q$", ylabel = L"$p$", xlims = lims[1], ylims = lims[2],
                      titlefontsize = 10)
        scatter!(pl, pt_q, pt_p; color = :red, ms = 3, label = false)
        return pl
    end

    m_clims   = extrema(H)
    std_clims = (0.0, maximum(max.(S_mcmc, S_nigp, S_gp)))
    err_clims = (0.0, maximum(max.(abs.(M_nigp .- M_mcmc), abs.(M_gp .- M_mcmc))))
    r_max     = maximum(abs, [vec(rsdd_nigp); vec(rsdd_gp)])
    r_clims   = (-r_max, r_max)

    # observed y* (red) vs true x (black), joined by the input error
    p_data = plot(; title = L"Data: $y^\ast$ (red) and $x = y^\ast - \varepsilon$ (black)",
                  aspect_ratio = :equal, xlabel = L"$q$", ylabel = L"$p$",
                  xlims = lims[1], ylims = lims[2], titlefontsize = 10, legend = false)
    seg_q = vec([Y[1, :]'; X_true[1, :]'; fill(NaN, 1, c.n_locs)])
    seg_p = vec([Y[2, :]'; X_true[2, :]'; fill(NaN, 1, c.n_locs)])
    plot!(p_data, seg_q, seg_p; color = :gray, lw = 1)
    scatter!(p_data, pt_q, pt_p; color = :red, ms = 3)
    scatter!(p_data, X_true[1, :], X_true[2, :]; color = :black, marker = :xcross, ms = 3)

    panels = [
        panel(H;      title = "True Hamiltonian",                       clims = m_clims),
        panel(M_mcmc; title = L"MCMC mean $\mu_{\mathring{Z}}$",         clims = m_clims),
        panel(M_nigp; title = L"NIGP mean $\mu_S$",                      clims = m_clims),
        panel(M_gp;   title = "GP mean (output noise only)",             clims = m_clims),
        p_data,
        panel(S_mcmc; title = L"MCMC std $\sigma_{\mathring{Z}}$",       clims = std_clims),
        panel(S_nigp; title = L"NIGP std $\sigma_S$",                    clims = std_clims),
        panel(S_gp;   title = "GP std (output noise only)",              clims = std_clims),
        panel(abs.(M_nigp .- M_mcmc); title = L"NIGP $|\mu_S - \mu_{\mathring{Z}}|$",
              clims = err_clims),
        panel(abs.(M_gp .- M_mcmc);   title = L"GP $|\mu - \mu_{\mathring{Z}}|$",
              clims = err_clims),
        panel(rsdd_nigp; title = L"NIGP $(\sigma_S - \sigma_{\mathring{Z}})/\sigma_{\mathring{Z}}$",
              clims = r_clims, color = :balance),
        panel(rsdd_gp;   title = L"GP $(\sigma - \sigma_{\mathring{Z}})/\sigma_{\mathring{Z}}$",
              clims = r_clims, color = :balance),
    ]

    p_all = plot(panels...; layout = (3, 4), size = (1700, 1250), dpi = 300,
                 plot_title = "Hamiltonian learning: NIGP vs. standard GP vs. MCMC")
    savefig(p_all, joinpath(OUTDIR, "test3_overview.pdf"))

    return (; data, nigp, m_nigp, var_nigp, m_gp, var_gp, m_mcmc, var_mcmc, rows)
end

results = main()
