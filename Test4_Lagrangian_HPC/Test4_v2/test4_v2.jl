# =============================================================================
# test4_v2.jl
#
# Physics-informed NIGP for Euler-Lagrange observations with noisy inputs
# (Section "Noisy observations of trajectories of a Lagrangian dynamics").
#
# Usage (HPC, project folder with Project.toml / Manifest.toml, Julia 1.12.2):
#     julia --project=. --threads=$SLURM_CPUS_PER_TASK test4_v2.jl
#
# Environment overrides (all optional, all recorded in the metadata file):
#     TEST4_SEED           master seed                       (default 20261124)
#     TEST4_MCMC_SAMPLES   total post-burn-in draws          (default 10_000_000)
#     TEST4_CHAINS         number of independent chains      (default 4)
#     TEST4_OUTDIR         output directory                  (default Test4_multithread_safe)
# =============================================================================

using LinearAlgebra
using Random
using Statistics
using Printf
using Dates
using Distributions
using Plots
using LaTeXStrings
using JLD2
using Pkg

# -----------------------------------------------------------------------------
# 0. Reproducibility setup
# -----------------------------------------------------------------------------
# Best practices applied here:
#  (1) One master seed; every stochastic stage gets its own RNG object whose
#      seed is drawn deterministically from the master seed ("seed spawning").
#      No stage consumes the global RNG, so adding/removing/reordering a stage
#      cannot silently change another stage's stream.
#  (2) RNGs are passed explicitly as arguments; the global RNG is seeded only
#      as a defensive measure for third-party code.
#  (3) One RNG per MCMC chain, never shared between threads: no data races and
#      no dependence on thread scheduling.
#  (4) The number of chains and the number of reduction chunks are fixed
#      constants, NOT Threads.nthreads(), so the result does not depend on how
#      many CPUs Slurm hands out.
#  (5) Floating-point reductions over MCMC draws are performed in a fixed chunk
#      order, so the pooled sums are bitwise identical for any thread count.
#  (6) BLAS is restricted to one thread (nested threading would otherwise make
#      small linear-algebra reductions non-deterministic and slow).
#  (7) Julia version, package environment, seeds, thread count and git commit
#      are written to a metadata file next to the results.

const MASTER_SEED   = parse(Int, get(ENV, "TEST4_SEED", "20261124"))
const MCMC_SAMPLES  = parse(Int, get(ENV, "TEST4_MCMC_SAMPLES", "10000000"))
const N_CHAINS      = parse(Int, get(ENV, "TEST4_CHAINS", "4"))
const OUTDIR        = get(ENV, "TEST4_OUTDIR", "Test4_v2")
const EXPECTED_JULIA = v"1.12.2"
const N_REDUCE_CHUNKS = 64          # fixed: see (5) above
const MAX_STORED_TOTAL = 5000       # pooled thinned draws kept for prediction

BLAS.set_num_threads(1)

"""
    spawn_seeds(master, n) -> Vector{UInt64}

Derive `n` independent child seeds from the master seed.  Child streams are
reproducible and mutually independent for Xoshiro256++.
"""
spawn_seeds(master::Integer, n::Integer) = rand(Xoshiro(master), UInt64, n)

# -----------------------------------------------------------------------------
# 1. Functional operator algebra and kernel derivatives
# -----------------------------------------------------------------------------
# Separable squared-exponential prior covariance
#   k((q,v),(q',v')) = sigma_f^2 exp(-(q-q')^2/(2 l_q^2)) exp(-(v-v')^2/(2 l_v^2)).
# Derivatives of the SE kernel are expressed through probabilists' Hermite
# polynomials He_n.

struct Term
    c::Float64      # coefficient
    dq::Int         # order of d/dq
    dv::Int         # order of d/dv
end

struct HyperParams
    ℓ_q::Float64
    ℓ_v::Float64
    σ_f::Float64
    σ_ε::Float64
    jitter::Float64
end

@inline function He(n::Int, z::Float64)
    n == 0 && return 1.0
    n == 1 && return z
    n == 2 && return z^2 - 1.0
    n == 3 && return z^3 - 3.0z
    n == 4 && return z^4 - 6.0z^2 + 3.0
    n == 5 && return z^5 - 10.0z^3 + 15.0z
    n == 6 && return z^6 - 15.0z^4 + 45.0z^2 - 15.0
    error("Hermite degree $n not supported")
end

@inline function K_deriv(n::Int, Δ::Float64, ℓ::Float64)
    z = Δ / ℓ
    return ((-1.0)^n / (ℓ^n)) * He(n, z) * exp(-0.5 * z^2)
end

"""
    apply_cov(F, G, y1, y2, hp)

Covariance <F(y1), G(y2)>_{U*} of two differential functionals F, G applied to
the first and second kernel argument respectively.
"""
function apply_cov(F::Vector{Term}, G::Vector{Term}, y1, y2, hp::HyperParams)
    Δq = y1[1] - y2[1]
    Δv = y1[2] - y2[2]
    val = 0.0
    @inbounds for t1 in F, t2 in G
        sign_factor = (-1.0)^(t2.dq + t2.dv)   # derivatives w.r.t. 2nd argument
        Kq = K_deriv(t1.dq + t2.dq, Δq, hp.ℓ_q)
        Kv = K_deriv(t1.dv + t2.dv, Δv, hp.ℓ_v)
        val += t1.c * t2.c * sign_factor * Kq * Kv * hp.σ_f^2
    end
    return val
end

# -----------------------------------------------------------------------------
# 2. Physics operators (Euler-Lagrange, normalisation functionals, energy)
# -----------------------------------------------------------------------------
# op_type encodes which functional acts at a given input location:
#   1.0 : EL(q,v,a)(L) = v L_{vq} + a L_{vv} - L_q      (Euler-Lagrange)
#   2.0 : L(q,v)                                        (f_a, value)
#   3.0 : dL/dv (q,v)                                   (f_b, conjugate momentum)

function EL_op(q, v, a, op_type = 1.0)
    op_type == 2.0 && return [Term(1.0, 0, 0)]
    op_type == 3.0 && return [Term(1.0, 0, 1)]
    return [Term(a, 0, 2), Term(v, 1, 1), Term(-1.0, 1, 0)]
end

"Gradient of the EL functional w.r.t. the input location (q, v, a)."
function grad_EL_op(q, v, a, op_type = 1.0)
    dq_f = [Term(a, 1, 2), Term(v, 2, 1), Term(-1.0, 2, 0)]
    dv_f = [Term(a, 0, 3), Term(v, 1, 2)]
    da_f = [Term(1.0, 0, 2)]
    return [dq_f, dv_f, da_f]
end

"Energy functional H(q,v)(L) = v L_v - L."
H_op(q, v) = [Term(v, 0, 1), Term(-1.0, 0, 0)]

# Prior mean: harmonic oscillator Lagrangian.
mean_L(q, v) = 0.5 * v^2 - 0.5 * q^2

function mean_EL(q, v, a, op_type = 1.0)
    op_type == 2.0 && return mean_L(q, v)
    op_type == 3.0 && return v
    return a + q                      # EL of the harmonic prior mean
end

mean_H(q, v) = 0.5 * v^2 + 0.5 * q^2

# -----------------------------------------------------------------------------
# 3. Data generation (pendulum, a = -sin q, i.i.d. input noise)
# -----------------------------------------------------------------------------
# Normalisation conditions (Applications.tex, eq. (Normalisation)):
#   y_c = (0,0,1), z_c = 1   (EL functional, fixes the scaling)
#   y_a = (0,0),   z_a = 0   (value of L)
#   y_b = (0,0),   z_b       (conjugate momentum dL/dv)
# NOTE: the original test4.jl uses z_b = 1.0 while the text states z_b = 0.
# The default below reproduces the published run; set Z_B = 0.0 to follow the
# text exactly.
const Z_A = 0.0
const Z_B = 1.0
const Z_C = 1.0
const N_EXACT = 3

function generate_lagrangian_data(rng::AbstractRNG, n::Int, σ_ε::Float64)
    y_star = [[0.0, 0.0, 1.0, 1.0],    # f_c : EL at (0,0,1)
              [0.0, 0.0, 0.0, 2.0],    # f_a : L(0,0)
              [0.0, 0.0, 0.0, 3.0]]    # f_b : dL/dv(0,0)
    z_star = [Z_C, Z_A, Z_B]

    for _ in 1:n
        q = rand(rng, Uniform(-2.5, 2.5))
        v = rand(rng, Uniform(-2.5, 2.5))
        a = -sin(q)                                   # pendulum dynamics
        y_noisy = [q, v, a, 1.0] .+ [rand(rng, Normal(0.0, σ_ε), 3); 0.0]
        push!(y_star, y_noisy)
        push!(z_star, 0.0)
    end
    return y_star, z_star
end

# -----------------------------------------------------------------------------
# 4. Posterior S (NIGP, Theorem) and plain GP (input noise ignored)
# -----------------------------------------------------------------------------
function build_Sigma_AA(y_star, hp::HyperParams)
    n = length(y_star)
    Σ = zeros(n, n)
    ops = [EL_op(y...) for y in y_star]
    @inbounds for i in 1:n, j in 1:n
        Σ[i, j] = apply_cov(ops[i], ops[j], y_star[i], y_star[j], hp)
        i == j && (Σ[i, j] += hp.jitter)
    end
    return Σ
end

function build_Kprime(y_star, hp::HyperParams)
    n = length(y_star)
    ops = [EL_op(y...) for y in y_star]
    Kp = zeros(3 * (n - N_EXACT), n)
    @inbounds for i in (N_EXACT + 1):n
        ∇F = grad_EL_op(y_star[i]...)
        idx = 3 * (i - N_EXACT - 1)
        for j in 1:n, c in 1:3
            Kp[idx + c, j] = apply_cov(∇F[c], ops[j], y_star[i], y_star[j], hp)
        end
    end
    return Kp
end

mean_residual(y_star, z_star) = [mean_EL(y_star[i]...) - z_star[i] for i in eachindex(y_star)]

"""
    solve_nigp(y_star, z_star, hp; max_iter, tol)

Fixed-point iteration b^{[j+1]} = f'(m) - K' (Sigma_AA + B Sigma_eps B')^{-1} a
of the main theorem.  Here f'(m) = 0 because the prior mean is an exact
solution of the harmonic Euler-Lagrange equation at the observation locations
only up to the residual already contained in `a`; the published code uses the
same convention.  Returns the Cholesky factor of the effective covariance, the
mean residual vector, and iteration diagnostics.
"""
function solve_nigp(y_star, z_star, hp::HyperParams; max_iter::Int = 50, tol::Float64 = 1e-5)
    n = length(y_star)
    Σ_AA = build_Sigma_AA(y_star, hp)
    K_prime = build_Kprime(y_star, hp)
    a_vec = mean_residual(y_star, z_star)

    b = zeros(3 * (n - N_EXACT))
    iters, converged, Δ = 0, false, Inf
    BΣB = zeros(n, n)
    for it in 1:max_iter
        iters = it
        fill!(BΣB, 0.0)
        for i in (N_EXACT + 1):n
            idx = 3 * (i - N_EXACT - 1)
            BΣB[i, i] = sum(abs2, @view b[idx + 1:idx + 3]) * hp.σ_ε^2
        end
        b_next = -K_prime * (Symmetric(Σ_AA + BΣB) \ a_vec)
        Δ = norm(b_next - b)
        b = b_next
        if Δ < tol
            converged = true
            break
        end
    end

    fill!(BΣB, 0.0)
    for i in (N_EXACT + 1):n
        idx = 3 * (i - N_EXACT - 1)
        BΣB[i, i] = sum(abs2, @view b[idx + 1:idx + 3]) * hp.σ_ε^2
    end
    C_eff = cholesky(Symmetric(Σ_AA + BΣB))
    return (C = C_eff, a = a_vec, b = b, iters = iters, converged = converged, residual = Δ)
end

"Standard GP posterior: B(b) = 0, i.e. input noise is ignored."
function solve_plain_gp(y_star, z_star, hp::HyperParams)
    Σ_AA = build_Sigma_AA(y_star, hp)
    return (C = cholesky(Symmetric(Σ_AA)), a = mean_residual(y_star, z_star))
end

"""
    predict_energy(Q_test, V_test, y_star, C, a_vec, hp)

Mean and variance of the energy functional H(q,v) applied to the posterior
process defined by the Cholesky factor `C` and residual `a_vec`.
"""
function predict_energy(Q_test, V_test, y_star, C, a_vec, hp::HyperParams)
    nq, nv = length(Q_test), length(V_test)
    n = length(y_star)
    ops = [EL_op(y...) for y in y_star]
    m_H = zeros(nq, nv)
    var_H = zeros(nq, nv)
    w = C \ a_vec
    c_H = Vector{Float64}(undef, n)
    for (i, q) in enumerate(Q_test), (j, v) in enumerate(V_test)
        H_F = H_op(q, v)
        y = (q, v)
        for k in 1:n
            c_H[k] = apply_cov(H_F, ops[k], y, y_star[k], hp)
        end
        m_H[i, j] = mean_H(q, v) - dot(c_H, w)
        var_H[i, j] = apply_cov(H_F, H_F, y, y, hp) - dot(c_H, C \ c_H)
    end
    return m_H, max.(0.0, var_H)
end

# -----------------------------------------------------------------------------
# 5. MCMC for the exact posterior Zring (marginalising the input noise)
# -----------------------------------------------------------------------------
"""
    run_mcmc_chain(rng, y_star, z_star, hp; n_draws, burn_in, step_size, max_stored)

Random-walk Metropolis on the latent input errors eps.  One RNG per chain; the
chain is a pure function of (rng seed, data, settings) and therefore
independent of threading.
"""
function run_mcmc_chain(rng::AbstractRNG, y_star, z_star, hp::HyperParams;
                        n_draws::Int, burn_in::Int, step_size::Float64, max_stored::Int)
    n = length(y_star)
    nz = n - N_EXACT
    thin = max(1, div(n_draws, max_stored))
    n_stored = div(n_draws, thin)

    x_cand = Vector{Vector{Float64}}(undef, n)
    for i in 1:N_EXACT
        x_cand[i] = copy(y_star[i])
    end
    for i in (N_EXACT + 1):n
        x_cand[i] = copy(y_star[i])
    end
    K_cand = zeros(n, n)
    a_cand = zeros(n)

    function log_target!(eps_latent)
        log_prior = 0.0
        @inbounds for e in eps_latent
            log_prior -= 0.5 * (e / hp.σ_ε)^2
        end
        log_prior -= length(eps_latent) * log(hp.σ_ε * sqrt(2π))

        @inbounds for i in (N_EXACT + 1):n
            xi = x_cand[i]
            yi = y_star[i]
            xi[1] = yi[1] - eps_latent[1, i - N_EXACT]
            xi[2] = yi[2] - eps_latent[2, i - N_EXACT]
            xi[3] = yi[3] - eps_latent[3, i - N_EXACT]
            xi[4] = yi[4]
        end

        ops = [EL_op(x...) for x in x_cand]
        @inbounds for i in 1:n, j in 1:n
            K_cand[i, j] = apply_cov(ops[i], ops[j], x_cand[i], x_cand[j], hp)
            i == j && (K_cand[i, j] += hp.jitter)
        end

        C = try
            cholesky(Symmetric(K_cand))
        catch
            return -Inf
        end
        @inbounds for i in 1:n
            a_cand[i] = mean_EL(x_cand[i]...) - z_star[i]
        end
        return log_prior - 0.5 * (2.0 * sum(log, diag(C.U)) + dot(a_cand, C \ a_cand))
    end

    eps_curr = zeros(3, nz)
    eps_prop = similar(eps_curr)
    log_p_curr = log_target!(eps_curr)
    samples = zeros(3, nz, n_stored)
    accepts = 0
    saved = 0

    for iter in 1:(n_draws + burn_in)
        randn!(rng, eps_prop)
        @. eps_prop = eps_curr + step_size * eps_prop
        log_p_prop = log_target!(eps_prop)
        if log(rand(rng)) < log_p_prop - log_p_curr
            eps_curr, eps_prop = eps_prop, eps_curr
            log_p_curr = log_p_prop
            iter > burn_in && (accepts += 1)
        end
        if iter > burn_in
            post = iter - burn_in
            if post % thin == 0 && saved < n_stored
                saved += 1
                @views samples[:, :, saved] .= eps_curr
            end
        end
    end
    return samples, accepts / n_draws
end

"""
    run_mcmc(seeds, ...) -> (pooled_samples, per_chain_samples, acceptance_rates)

`N_CHAINS` independent chains run in parallel, each with its own RNG.  Chains
are pooled in a fixed order, so the pooled array is identical for any number of
threads.
"""
function run_mcmc(seeds::Vector{UInt64}, y_star, z_star, hp::HyperParams;
                  total_draws::Int, step_size::Float64, max_stored_total::Int)
    nchains = length(seeds)
    draws_per_chain = div(total_draws, nchains)
    burn_in = max(1000, div(draws_per_chain, 10))
    stored_per_chain = div(max_stored_total, nchains)

    chain_samples = Vector{Array{Float64,3}}(undef, nchains)
    acc = zeros(nchains)

    Threads.@threads for c in 1:nchains
        rng = Xoshiro(seeds[c])
        s, a = run_mcmc_chain(rng, y_star, z_star, hp;
                              n_draws = draws_per_chain, burn_in = burn_in,
                              step_size = step_size, max_stored = stored_per_chain)
        chain_samples[c] = s
        acc[c] = a
    end

    pooled = cat(chain_samples...; dims = 3)   # fixed chain order
    return pooled, chain_samples, acc, draws_per_chain, burn_in
end

"""
    predict_energy_mcmc(Q_test, V_test, y_star, z_star, eps_samples, hp)

Mixture moments of H(q,v)(Zring): E[m_s] and E[var_s] + Var[m_s] over the
posterior draws of the input errors.  The reduction uses a fixed number of
chunks (`N_REDUCE_CHUNKS`) summed in index order, hence it is bitwise
reproducible independently of `Threads.nthreads()`.
"""
function predict_energy_mcmc(Q_test, V_test, y_star, z_star, eps_samples, hp::HyperParams)
    nq, nv = length(Q_test), length(V_test)
    n = length(y_star)
    ns = size(eps_samples, 3)
    nchunks = min(N_REDUCE_CHUNKS, ns)
    bounds = [1 + div((c - 1) * ns, nchunks) for c in 1:(nchunks + 1)]
    bounds[end] = ns + 1

    sum_m = [zeros(nq, nv) for _ in 1:nchunks]
    sum_m2 = [zeros(nq, nv) for _ in 1:nchunks]
    sum_var = [zeros(nq, nv) for _ in 1:nchunks]

    Threads.@threads for c in 1:nchunks
        x_cand = [copy(y) for y in y_star]
        K_s = zeros(n, n)
        c_H = Vector{Float64}(undef, n)
        a_cand = Vector{Float64}(undef, n)
        Sm, Sm2, Sv = sum_m[c], sum_m2[c], sum_var[c]

        for s in bounds[c]:(bounds[c + 1] - 1)
            eps_s = @view eps_samples[:, :, s]
            @inbounds for i in (N_EXACT + 1):n
                x_cand[i][1] = y_star[i][1] - eps_s[1, i - N_EXACT]
                x_cand[i][2] = y_star[i][2] - eps_s[2, i - N_EXACT]
                x_cand[i][3] = y_star[i][3] - eps_s[3, i - N_EXACT]
                x_cand[i][4] = y_star[i][4]
            end
            ops = [EL_op(x...) for x in x_cand]
            @inbounds for i in 1:n, j in 1:n
                K_s[i, j] = apply_cov(ops[i], ops[j], x_cand[i], x_cand[j], hp)
                i == j && (K_s[i, j] += hp.jitter)
            end
            C_s = cholesky(Symmetric(K_s))
            @inbounds for i in 1:n
                a_cand[i] = mean_EL(x_cand[i]...) - z_star[i]
            end
            w = C_s \ a_cand

            for (i, q) in enumerate(Q_test), (j, v) in enumerate(V_test)
                H_F = H_op(q, v)
                y = (q, v)
                @inbounds for k in 1:n
                    c_H[k] = apply_cov(H_F, ops[k], y, x_cand[k], hp)
                end
                m_val = mean_H(q, v) - dot(c_H, w)
                var_val = apply_cov(H_F, H_F, y, y, hp) - dot(c_H, C_s \ c_H)
                Sm[i, j] += m_val
                Sm2[i, j] += m_val^2
                Sv[i, j] += var_val
            end
        end
    end

    tot_m = zeros(nq, nv); tot_m2 = zeros(nq, nv); tot_var = zeros(nq, nv)
    for c in 1:nchunks                      # deterministic accumulation order
        tot_m .+= sum_m[c]
        tot_m2 .+= sum_m2[c]
        tot_var .+= sum_var[c]
    end

    m_mcmc = tot_m ./ ns
    var_mcmc = tot_var ./ ns .+ (tot_m2 ./ ns .- m_mcmc .^ 2)
    return m_mcmc, max.(0.0, var_mcmc)
end

# -----------------------------------------------------------------------------
# 6. MCMC diagnostics: split-Rhat and effective sample size
# -----------------------------------------------------------------------------
"x: params x draws x chains"
function split_rhat(x::Array{Float64,3})
    p, n, m = size(x)
    nh = div(n, 2)
    nh < 2 && return fill(NaN, p)
    y = Array{Float64,3}(undef, p, nh, 2m)
    @views y[:, :, 1:m] .= x[:, 1:nh, :]
    @views y[:, :, (m + 1):(2m)] .= x[:, (nh + 1):(2nh), :]
    rhat = Vector{Float64}(undef, p)
    for k in 1:p
        cm = [mean(@view y[k, :, c]) for c in axes(y, 3)]
        cv = [var(@view y[k, :, c]; corrected = true) for c in axes(y, 3)]
        W = mean(cv)
        B = nh * var(cm; corrected = true)
        varplus = ((nh - 1) / nh) * W + B / nh
        rhat[k] = W > 0 ? sqrt(varplus / W) : NaN
    end
    return rhat
end

"Geyer initial-positive-sequence ESS; x: params x draws x chains"
function ess_bulk(x::Array{Float64,3})
    p, n, m = size(x)
    maxlag = min(n - 1, 500)
    ess = Vector{Float64}(undef, p)
    for k in 1:p
        chains = [collect(@view x[k, :, c]) for c in 1:m]
        cm = mean.(chains)
        cv = [var(ch; corrected = true) for ch in chains]
        W = mean(cv)
        B = m > 1 ? n * var(cm; corrected = true) : 0.0
        varplus = ((n - 1) / n) * W + B / n
        if !(W > 0) || !(varplus > 0)
            ess[k] = NaN
            continue
        end
        ρ = Vector{Float64}(undef, maxlag + 1)
        ρ[1] = 1.0
        for t in 1:maxlag
            acov = 0.0
            for c in 1:m
                ch = chains[c]; μ = cm[c]; s = 0.0
                @inbounds for i in 1:(n - t)
                    s += (ch[i] - μ) * (ch[i + t] - μ)
                end
                acov += s / n
            end
            acov /= m
            ρ[t + 1] = 1.0 - (W - acov) / varplus
        end
        τ = 1.0
        t = 1
        while t + 1 <= maxlag
            pair = ρ[t + 1] + ρ[t + 2]
            pair <= 0 && break
            τ += 2 * pair
            t += 2
        end
        ess[k] = τ > 0 ? m * n / τ : NaN
    end
    return ess
end

# -----------------------------------------------------------------------------
# 7. Statistics table
# -----------------------------------------------------------------------------
rmse(a, b) = sqrt(mean(abs2, a .- b))

"KL( N(mu0,s0) || N(mu1,s1) ), eq. (GaussianKL) of Applications.tex"
kl_gauss(μ0, σ0, μ1, σ1) = log(σ1 / σ0) + 0.5 * ((σ0^2 + (μ0 - μ1)^2) / σ1^2 - 1.0)

function mean_kl(μ_ref, σ_ref, μ_q, σ_q; floor_σ = 1e-12)
    vals = similar(μ_ref)
    @inbounds for i in eachindex(μ_ref)
        vals[i] = kl_gauss(μ_ref[i], max(σ_ref[i], floor_σ), μ_q[i], max(σ_q[i], floor_σ))
    end
    return mean(vals)
end

coverage2σ(μ_ref, μ, σ) = mean(abs.(μ_ref .- μ) .<= 2 .* σ)

function fmt_sci(x::Real; digits::Int = 3)
    (x == 0 || abs(x) < 1e-15) && return "0"
    e = floor(Int, log10(abs(x)))
    mant = x / 10.0^e
    return string(Printf.format(Printf.Format("%.$(digits)f"), mant), raw" \times 10^{", e, "}")
end

fmt_plain(x::Real; digits::Int = 3) = Printf.format(Printf.Format("%.$(digits)f"), x)

struct Row
    name::String
    rmse_mc::Float64
    max_dσ::Float64
    kl::Float64
    cov::Float64
end

function build_rows(m_mcmc, σ_mcmc, m_nigp, σ_nigp, m_gp, σ_gp)
    return [
        Row("\$\\mathring{Z}\$", 0.0, 0.0, 0.0, coverage2σ(m_mcmc, m_mcmc, σ_mcmc)),
        Row("NIGP \$S\$", rmse(m_nigp, m_mcmc), maximum(abs.(σ_nigp .- σ_mcmc)),
            mean_kl(m_mcmc, σ_mcmc, m_nigp, σ_nigp), coverage2σ(m_mcmc, m_nigp, σ_nigp)),
        Row("GP", rmse(m_gp, m_mcmc), maximum(abs.(σ_gp .- σ_mcmc)),
            mean_kl(m_mcmc, σ_mcmc, m_gp, σ_gp), coverage2σ(m_mcmc, m_gp, σ_gp)),
    ]
end

function latex_table(rows::Vector{Row}; label = "tab:StatsTest4", ngrid = 35,
                     mcmc_samples = MCMC_SAMPLES)
    io = IOBuffer()
    println(io, "\\begin{table}")
    println(io, "\t\\centering")
    println(io, "\t\\begin{tabular}{lcccc}")
    println(io, "\t\t\\toprule")
    println(io, "\t\tMethod & \\makecell{RMSE \\\\ mean--MC} & \$\\max |\\Delta\\sigma|\$ & " *
                "\$\\overline{\\KL}(\\mathring{Z}|| \\cdot)\$ & \\makecell{\$2\\sigma\$ coverage \\\\ of \$\\mu_{\\mathring{Z}}\$} \\\\")
    println(io, "\t\t\\midrule")
    for r in rows
        @printf(io, "\t\t%s & \$%s\$ & \$%s\$ & \$%s\$ & \$%s\$ \\\\\n",
                r.name, fmt_sci(r.rmse_mc), fmt_sci(r.max_dσ), fmt_sci(r.kl), fmt_plain(r.cov))
    end
    println(io, "\t\t\\bottomrule")
    println(io, "\t\\end{tabular}\\caption{Experiment of \\cref{fig:test4}. Energy \$H(q,\\dot q)\$ " *
                "compared on a \$$(ngrid)\\times $(ngrid)\$ grid on \$[-3,3]\\times[-3,3]\$ " *
                "(reference: MCMC \$\\mathring{Z}\$, $(mcmc_samples) samples). RMSE of means, max.\\ difference " *
                "in standard deviation, mean KL divergence bound \\eqref{eq:KLReportAv}, and fraction of grid " *
                "points with \$|\\mu_{\\mathring{Z}}-\\mu| \\le 2\\sigma\$. (No canonical true Lagrangian exists " *
                "due to non-identifiability, hence no RMSE against a ground truth is reported.)}" *
                "\\label{$(label)}")
    println(io, "\\end{table}")
    return String(take!(io))
end

function print_table(rows::Vector{Row})
    @printf("\n%-10s %16s %16s %16s %14s\n", "Method", "RMSE mean-MC", "max|Dsigma|", "mean KL", "2s coverage")
    println(repeat("-", 76))
    for r in rows
        @printf("%-10s %16.6e %16.6e %16.6e %14.3f\n",
                replace(r.name, "\$" => "", "\\mathring{Z}" => "Zring"),
                r.rmse_mc, r.max_dσ, r.kl, r.cov)
    end
    println()
end

# -----------------------------------------------------------------------------
# 8. Main
# -----------------------------------------------------------------------------
function main()
    t0 = time()
    mkpath(OUTDIR)

    if VERSION != EXPECTED_JULIA
        @warn "Julia $(VERSION) differs from the pinned version $(EXPECTED_JULIA); \
               RNG streams are only guaranteed to be identical for the pinned version."
    end

    # --- seeds ---------------------------------------------------------------
    Random.seed!(MASTER_SEED)                     # defensive: third-party code
    seeds = spawn_seeds(MASTER_SEED, 1 + N_CHAINS)
    seed_data = seeds[1]
    seeds_chains = seeds[2:end]

    # --- settings ------------------------------------------------------------
    hp = HyperParams(2.0, 2.0, 3.0, 0.1, 1e-6)
    n_obs = 40
    step_size = 0.01
    ngrid = 35
    Q_test = collect(range(-3.0, 3.0; length = ngrid))
    V_test = collect(range(-3.0, 3.0; length = ngrid))

    println("="^78)
    println("test4_v2  |  Lagrangian NIGP  |  ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
    println("Julia $(VERSION), threads = $(Threads.nthreads()), BLAS threads = $(BLAS.get_num_threads())")
    println("master seed = $(MASTER_SEED), chains = $(N_CHAINS), total MCMC draws = $(MCMC_SAMPLES)")
    println("="^78)

    # --- data ----------------------------------------------------------------
    y_star, z_star = generate_lagrangian_data(Xoshiro(seed_data), n_obs, hp.σ_ε)

    # --- posterior S (NIGP) and plain GP ------------------------------------
    nigp = solve_nigp(y_star, z_star, hp)
    @printf("NIGP fixed point: %d iterations, converged = %s, |db| = %.3e\n",
            nigp.iters, nigp.converged, nigp.residual)
    m_nigp, var_nigp = predict_energy(Q_test, V_test, y_star, nigp.C, nigp.a, hp)

    gp = solve_plain_gp(y_star, z_star, hp)
    m_gp, var_gp = predict_energy(Q_test, V_test, y_star, gp.C, gp.a, hp)

    # --- MCMC posterior Zring ------------------------------------------------
    t_mcmc = time()
    eps_pooled, chain_samples, acc, draws_per_chain, burn_in =
        run_mcmc(seeds_chains, y_star, z_star, hp;
                 total_draws = MCMC_SAMPLES, step_size = step_size,
                 max_stored_total = MAX_STORED_TOTAL)
    @printf("MCMC: %d chains x %d draws (burn-in %d each), stored %d pooled draws, %.1f s\n",
            N_CHAINS, draws_per_chain, burn_in, size(eps_pooled, 3), time() - t_mcmc)
    @printf("MCMC acceptance rates: %s\n", join([@sprintf("%.1f%%", 100a) for a in acc], ", "))

    # diagnostics on the thinned draws (params x draws x chains)
    p, nz = size(chain_samples[1], 1), size(chain_samples[1], 2)
    nd = size(chain_samples[1], 3)
    diag_arr = Array{Float64,3}(undef, p * nz, nd, N_CHAINS)
    for c in 1:N_CHAINS, d in 1:nd
        diag_arr[:, d, c] = vec(@view chain_samples[c][:, :, d])
    end
    rhats = split_rhat(diag_arr)
    esss = ess_bulk(diag_arr)
    @printf("Diagnostics on thinned draws: max split-Rhat = %.3f, min ESS = %.1f (of %d stored)\n",
            maximum(filter(!isnan, rhats)), minimum(filter(!isnan, esss)), N_CHAINS * nd)

    m_mcmc, var_mcmc = predict_energy_mcmc(Q_test, V_test, y_star, z_star, eps_pooled, hp)

    σ_nigp = sqrt.(var_nigp); σ_mcmc = sqrt.(var_mcmc); σ_gp = sqrt.(var_gp)
    rsdd = (σ_nigp .- σ_mcmc) ./ max.(σ_mcmc, 1e-12)

    # --- statistics table ----------------------------------------------------
    rows = build_rows(m_mcmc, σ_mcmc, m_nigp, σ_nigp, m_gp, σ_gp)
    print_table(rows)
    tex = latex_table(rows; ngrid = ngrid, mcmc_samples = MCMC_SAMPLES)
    write(joinpath(OUTDIR, "test4_v2_stats.tex"), tex)
    open(joinpath(OUTDIR, "test4_v2_stats.csv"), "w") do io
        println(io, "method,rmse_mean_mc,max_abs_dsigma,mean_kl,coverage_2sigma")
        for r in rows
            @printf(io, "%s,%.10e,%.10e,%.10e,%.10e\n",
                    replace(r.name, "\$" => "", "\\mathring{Z}" => "Zring"),
                    r.rmse_mc, r.max_dσ, r.kl, r.cov)
        end
    end

    # --- plots ---------------------------------------------------------------
    gr(fmt = :png)
    H_true = [0.5 * v^2 + (1.0 - cos(q)) for q in Q_test, v in V_test]
    pt_q = [y[1] for y in y_star[(N_EXACT + 1):end]]
    pt_v = [y[2] for y in y_star[(N_EXACT + 1):end]]
    common = (aspect_ratio = :equal, xlabel = L"$q$", ylabel = L"$\dot{q}$",
              xlims = (-3, 3), ylims = (-3, 3), color = :viridis)
    m_clims = (0.0, maximum(H_true))
    s_clims = (0.0, maximum(max.(σ_nigp, max.(σ_mcmc, σ_gp))))
    dots!(p) = scatter!(p, pt_q, pt_v; color = :red, ms = 3, label = false)

    p1 = contourf(Q_test, V_test, H_true'; title = "Pendulum energy level sets", clims = m_clims, common...); dots!(p1)
    p2 = contourf(Q_test, V_test, m_nigp'; title = L"NIGP expected energy ($\mu_{H(S)}$)", clims = m_clims, common...); dots!(p2)
    p3 = contourf(Q_test, V_test, m_mcmc'; title = L"MCMC expected energy ($\mu_{H(\mathring{Z})}$)", common...); dots!(p3)
    p4 = contourf(Q_test, V_test, m_gp'; title = L"GP expected energy ($\mu_{H(\mathrm{GP})}$)", clims = m_clims, common...); dots!(p4)
    p5 = contourf(Q_test, V_test, σ_nigp'; title = L"NIGP std dev ($\sigma_{H(S)}$)", clims = s_clims, common...); dots!(p5)
    p6 = contourf(Q_test, V_test, σ_mcmc'; title = L"MCMC std dev ($\sigma_{H(\mathring{Z})}$)", clims = s_clims, common...); dots!(p6)
    p7 = contourf(Q_test, V_test, σ_gp'; title = L"GP std dev ($\sigma_{H(\mathrm{GP})}$)", clims = s_clims, common...); dots!(p7)
    p8 = contourf(Q_test, V_test, rsdd'; title = "relative standard deviation difference", common...); dots!(p8)

    p_all = plot(p1, p2, p3, p4, p5, p6, p7, p8; layout = (2, 4), size = (1600, 750), dpi = 300,
                 plot_title = "Lagrangian learning via NIGP with EL constraints and input noise")
    plotfile = joinpath(OUTDIR, "test4_v2_plot_all_MCMC$(MCMC_SAMPLES)_seed$(MASTER_SEED).pdf")
    savefig(p_all, plotfile)

    # --- persistence ---------------------------------------------------------
    jldsave(joinpath(OUTDIR, "test4_v2_data_MCMC$(MCMC_SAMPLES)_seed$(MASTER_SEED).jld2");
        master_seed = MASTER_SEED, seed_data = seed_data, seeds_chains = seeds_chains,
        julia_version = string(VERSION), nthreads = Threads.nthreads(),
        n_chains = N_CHAINS, draws_per_chain = draws_per_chain, burn_in = burn_in,
        step_size = step_size, acceptance = acc, rhat = rhats, ess = esss,
        hyperparams = (ℓ_q = hp.ℓ_q, ℓ_v = hp.ℓ_v, σ_f = hp.σ_f, σ_ε = hp.σ_ε, jitter = hp.jitter),
        y_star, z_star, Q_test, V_test, pt_q, pt_v, H_true,
        m_nigp, var_nigp, m_gp, var_gp, m_mcmc, var_mcmc, rsdd,
        eps_samples_thinned = eps_pooled, mcmc_samples = MCMC_SAMPLES,
        stats = [(r.name, r.rmse_mc, r.max_dσ, r.kl, r.cov) for r in rows])

    open(joinpath(OUTDIR, "test4_v2_run_metadata.toml"), "w") do io
        println(io, "timestamp = \"", Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"), "\"")
        println(io, "julia_version = \"", VERSION, "\"")
        println(io, "script = \"test4_v2.jl\"")
        println(io, "project = \"", Base.active_project(), "\"")
        println(io, "nthreads = ", Threads.nthreads())
        println(io, "blas_threads = ", BLAS.get_num_threads())
        println(io, "master_seed = ", MASTER_SEED)
        println(io, "seed_data = ", seed_data)
        println(io, "seeds_chains = [", join(string.(seeds_chains), ", "), "]")
        println(io, "n_chains = ", N_CHAINS)
        println(io, "mcmc_total_draws = ", MCMC_SAMPLES)
        println(io, "draws_per_chain = ", draws_per_chain)
        println(io, "burn_in_per_chain = ", burn_in)
        println(io, "step_size = ", step_size)
        println(io, "stored_draws = ", size(eps_pooled, 3))
        println(io, "reduction_chunks = ", N_REDUCE_CHUNKS)
        println(io, "n_observations = ", n_obs)
        println(io, "grid = ", ngrid)
        println(io, "z_a = ", Z_A, "\nz_b = ", Z_B, "\nz_c = ", Z_C)
        println(io, "acceptance_rates = [", join([@sprintf("%.6f", a) for a in acc], ", "), "]")
        println(io, "max_split_rhat = ", maximum(filter(!isnan, rhats)))
        println(io, "min_ess = ", minimum(filter(!isnan, esss)))
        println(io, "runtime_seconds = ", round(time() - t0; digits = 1))
        try
            commit = readchomp(`git rev-parse HEAD`)
            dirty = !isempty(readchomp(`git status --porcelain`))
            println(io, "git_commit = \"", commit, "\"")
            println(io, "git_dirty = ", dirty)
        catch
            println(io, "git_commit = \"unavailable\"")
        end
        println(io, "\n[packages]")
        for (_, p) in Pkg.dependencies()
            p.is_direct_dep || continue
            println(io, p.name, " = \"", p.version === nothing ? "stdlib" : string(p.version), "\"")
        end
    end

    @printf("Done in %.1f s. Output written to %s\n", time() - t0, abspath(OUTDIR))
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    main()
end
