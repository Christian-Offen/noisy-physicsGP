# test8_setup_v2.jl
# NIGP S (Thm. MAIN), standard GP (b ≡ 0, input noise ignored), MCMC reference Z̊,
# and the evaluation metrics of Table "StatsTest1".
#
# Assumption used throughout: prior mean m ≡ 0, hence a = f(y*)(m) - z* = -z* and f'(m) = 0.

using LinearAlgebra, Random, Statistics, Printf
using Distributions, ForwardDiff, Turing, MCMCChains, Plots

# =====================================================================
# 1. Problem setup & operators
# =====================================================================
const ℓ = 1.0
k(x, y; l=ℓ) = exp(-sum(abs2, x .- y) / (2 * l^2))
m(x) = 0.0

κ(x)  = 1.0 + 0.1 * x[1]
∇κ(x) = ForwardDiff.gradient(κ, x)

# Generic (AD-based) operators, as in the original setup.
# L: T ↦ κ ΔT + ∇κ⋅∇T
function L_pde_x(k_func, x, y)
    ∇k = ForwardDiff.gradient(x_ -> k_func(x_, y), x)
    Δk = tr(ForwardDiff.hessian(x_ -> k_func(x_, y), x))
    return κ(x) * Δk + dot(∇κ(x), ∇k)
end

function L_pde_y(k_func, x, y)
    ∇k = ForwardDiff.gradient(y_ -> k_func(x, y_), y)
    Δk = tr(ForwardDiff.hessian(y_ -> k_func(x, y_), y))
    return κ(y) * Δk + dot(∇κ(y), ∇k)
end

L_pde_xy(k_func, x, y) = L_pde_x((x_, y_) -> L_pde_y(k_func, x_, y_), x, y)

# Closed form of L_pde_y(k, x, y) for the RBF kernel. Avoids nested AD inside NUTS
# (big speed-up); verified against the AD version in `run_self_tests`.
#   ∇_y k = (x - y)/ℓ² k,   Δ_y k = (|x - y|²/ℓ⁴ - d/ℓ²) k
function L_pde_y_rbf(x, y; l=ℓ)
    δ  = x .- y
    r2 = sum(abs2, δ)
    kv = exp(-r2 / (2 * l^2))
    return kv * (κ(y) * (r2 / l^4 - length(y) / l^2) + dot(∇κ(y), δ) / l^2)
end

# c_j(y) = f(y_j)_[1] k(·, y). By symmetry of k: L_pde_x(k, y_j, y) = L_pde_y(k, y, y_j).
c_entry(Y_all, n1, j, y) = j <= n1 ? k(Y_all[j], y) : L_pde_y_rbf(y, Y_all[j])

# Constant collocation–collocation block (independent of input noise) – compute once.
function colloc_block(Y_colloc)
    n2 = length(Y_colloc)
    C = zeros(n2, n2)
    for j in 1:n2, i in 1:n2
        C[i, j] = L_pde_xy(k, Y_colloc[i], Y_colloc[j])
    end
    return (C + C') / 2
end

# Σ_WW(x) of Assumption 1 (incl. Σ_η and a small nugget). Works with Dual numbers.
function observable_cov(Y_noisy, Y_colloc, Σ_η, CC; nugget=1e-8)
    n1, n2 = length(Y_noisy), length(Y_colloc)
    n = n1 + n2
    T = promote_type(eltype(eltype(Y_noisy)), Float64)
    Σ = zeros(T, n, n)
    for j in 1:n1, i in 1:n1
        Σ[i, j] = k(Y_noisy[i], Y_noisy[j])
    end
    for j in 1:n2, i in 1:n1
        v = L_pde_y_rbf(Y_noisy[i], Y_colloc[j])
        Σ[i, n1 + j] = v
        Σ[n1 + j, i] = v
    end
    Σ[n1+1:n, n1+1:n] .= CC
    Σ[1:n1, 1:n1] .+= Σ_η
    for i in 1:n
        Σ[i, i] += nugget
    end
    return Σ
end

# =====================================================================
# 2. Main theorem: NIGP S  (ignore_input_noise=true ⇒ standard GP, j = -1)
# =====================================================================
struct GPPosterior
    Y_all::Vector{Vector{Float64}}
    n1::Int
    α::Vector{Float64}                       # Σ⁻¹ z  (= -Σ⁻¹ a)
    F::Cholesky{Float64, Matrix{Float64}}    # Σ_AA + B Σ_ϵ Bᵀ
    b::Vector{Float64}                       # b^[∞]  (zero for the standard GP)
    iters::Int
    converged::Bool
end

function nigp_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η, CC;
                        ignore_input_noise=false, max_iter=200, tol=1e-10)
    n1, n2 = length(Y_noisy), length(Y_colloc)
    n, d = n1 + n2, length(Y_noisy[1])
    Y_all = vcat(Y_noisy, Y_colloc)
    Σ_AA  = observable_cov(Y_noisy, Y_colloc, Σ_η, CC)
    z     = vcat(Z_noisy, zeros(n2))
    a     = -z                                   # m ≡ 0

    # K' (only rows of noisy points matter: collocation points carry no input noise)
    Kp = zeros(n1 * d, n)
    for j in 1:n, i in 1:n1
        Kp[(i-1)*d+1:i*d, j] = ForwardDiff.gradient(x -> c_entry(Y_all, n1, j, x), Y_noisy[i])
    end
    fpm   = zeros(n1 * d)                        # ∇f(y_i)(m) = ∇m(y_i) = 0
    Σ_ϵb  = kron(Matrix(1.0I, n1, n1), Σ_ϵ)

    function total_cov(b)
        B = zeros(n, n1 * d)
        for i in 1:n1
            B[i, (i-1)*d+1:i*d] = b[(i-1)*d+1:i*d]
        end
        return Symmetric(Σ_AA + B * Σ_ϵb * B')
    end

    b, iters, converged = zeros(n1 * d), 0, true   # b^[-1] = 0
    if !ignore_input_noise
        converged = false
        for it in 1:max_iter
            b_new = fpm - Kp * (cholesky(total_cov(b)) \ a)
            iters = it
            if norm(b_new - b) <= tol * (1 + norm(b))
                b, converged = b_new, true
                break
            end
            b = b_new
        end
        converged || @warn "b-sequence did not converge in $max_iter iterations"
    end
    F = cholesky(total_cov(b))
    return GPPosterior(Y_all, n1, F \ z, F, b, iters, converged)
end

posterior_mean(post::GPPosterior, y) =
    m(y) + sum(c_entry(post.Y_all, post.n1, j, y) * post.α[j] for j in eachindex(post.α))

# Fixed-point check: b^[∞] must equal ∇E[S](y_i*). Returns relative error.
function fixed_point_error(post::GPPosterior)
    g = reduce(vcat, [ForwardDiff.gradient(y -> posterior_mean(post, y), post.Y_all[i])
                      for i in 1:post.n1])
    return norm(g - post.b) / max(norm(g), eps())
end

# Mean and std on a set of test points (threaded; each thread writes its own index).
function predict(post::GPPosterior, pts)
    n = length(post.Y_all)
    μ, σ = zeros(length(pts)), zeros(length(pts))
    Threads.@threads for g in eachindex(pts)
        y = pts[g]
        c = [c_entry(post.Y_all, post.n1, j, y) for j in 1:n]
        μ[g] = m(y) + dot(c, post.α)
        v = post.F.L \ c
        σ[g] = sqrt(max(k(y, y) - dot(v, v), 0.0))
    end
    return μ, σ
end

# =====================================================================
# 3. MCMC for the exact posterior Z̊
# =====================================================================
# NOTE: z_all must be a model *argument*; otherwise Turing treats `z_all ~ …`
# as a latent variable and nothing is conditioned on the data.
@model function exact_posterior_model(z_all, Y_noisy, Y_colloc, Σ_ϵ, Σ_η, CC)
    n1, d = length(Y_noisy), length(Y_noisy[1])
    ϵ ~ MvNormal(zeros(n1 * d), kron(Matrix(1.0I, n1, n1), Σ_ϵ))
    Y_true = [Y_noisy[i] .- ϵ[(i-1)*d+1:i*d] for i in 1:n1]
    Σ = observable_cov(Y_true, Y_colloc, Σ_η, CC)
    z_all ~ MvNormal(zeros(length(z_all)), Symmetric(Σ))
end

# ε-samples as (N_total × n1*d) matrix, chains stacked in order.
function epsilon_samples(chain, n1, d)
    syms = [Symbol("ϵ[$i]") for i in 1:n1*d]
    cn = names(chain)
    @assert all(in(cn), syms) "unexpected parameter names in chain: $(cn)"
    @assert !any(s -> startswith(string(s), "z_all"), cn) "data were sampled, not conditioned"
    return reduce(hcat, [vec(Array(chain[s])) for s in syms])
end

# Mean/std of Z̊ on test points via law of total variance over ε-samples.
# Threaded over fixed-size chunks; chunk results are merged in a fixed order (Chan et al.),
# so the result does not depend on the number of threads.
function reference_moments(eps_s, Y_noisy, Z_noisy, Y_colloc, Σ_η, CC, pts; chunk=64)
    N = size(eps_s, 1)
    n1, d = length(Y_noisy), length(Y_noisy[1])
    n  = n1 + length(Y_colloc)
    z  = vcat(Z_noisy, zeros(length(Y_colloc)))
    G  = length(pts)
    prior_var = [k(p, p) for p in pts]
    chunks = collect(Iterators.partition(1:N, chunk))
    nc = length(chunks)
    cnt, Mμ, M2, Sv = zeros(Int, nc), zeros(G, nc), zeros(G, nc), zeros(G, nc)

    Threads.@threads for ci in 1:nc
        μ_acc, m2_acc, v_acc, c = zeros(G), zeros(G), zeros(G), 0
        C = zeros(G, n)
        for s in chunks[ci]
            ϵ = eps_s[s, :]
            Y_true = [Y_noisy[i] .- ϵ[(i-1)*d+1:i*d] for i in 1:n1]
            Y_all  = vcat(Y_true, Y_colloc)
            F = cholesky(Symmetric(observable_cov(Y_true, Y_colloc, Σ_η, CC)))
            α = F \ z
            for j in 1:n, g in 1:G
                C[g, j] = c_entry(Y_all, n1, j, pts[g])
            end
            μs = C * α
            vs = prior_var .- vec(sum(abs2, F.L \ C'; dims=1))
            c += 1                                  # Welford update
            δ = μs .- μ_acc
            μ_acc  .+= δ ./ c
            m2_acc .+= δ .* (μs .- μ_acc)
            v_acc  .+= vs
        end
        cnt[ci] = c; Mμ[:, ci] = μ_acc; M2[:, ci] = m2_acc; Sv[:, ci] = v_acc
    end

    nt, μt, M2t, Vt = 0, zeros(G), zeros(G), zeros(G)
    for ci in 1:nc                                   # ordered merge
        nb = cnt[ci]; nn = nt + nb
        δ = Mμ[:, ci] .- μt
        μt  .+= δ .* (nb / nn)
        M2t .+= M2[:, ci] .+ δ .^ 2 .* (nt * nb / nn)
        Vt  .+= Sv[:, ci]
        nt = nn
    end
    var_tot = Vt ./ nt .+ M2t ./ nt                  # E[Var] + Var[E]
    return μt, sqrt.(max.(var_tot, 0.0))
end

# =====================================================================
# 4. Metrics (analogues of Table StatsTest1)
# =====================================================================
gaussian_kl(μp, σp, μq, σq) = log(σq / σp) + 0.5 * ((σp^2 + (μp - μq)^2) / σq^2 - 1)

"""
Metrics of Q = N(μq, σq²) against reference Z̊ (μr, σr) on the test points.
`truth` (optional): values of a known true field at the test points.
"""
function compare_metrics(μr, σr, μq, σq; truth=nothing)
    @assert all(>(0), σr) && all(>(0), σq) "KL requires positive std"
    res = (rmse_mean   = sqrt(mean(abs2, μq .- μr)),
           max_dσ      = maximum(abs.(σq .- σr)),
           kl_bar      = mean(gaussian_kl.(μr, σr, μq, σq)),
           cov_refmean = mean(abs.(μr .- μq) .<= 2 .* σq))   # coverage of E[Z̊] by Q's 2σ band
    truth === nothing && return res
    return merge(res, (rmse_truth = sqrt(mean(abs2, μq .- truth)),
                       cov_truth  = mean(abs.(truth .- μq) .<= 2 .* σq)))
end

function sci(x)
    x == 0 && return "\$0\$"
    e = floor(Int, log10(abs(x)))
    mant = x / 10.0^e
    if round(abs(mant), digits=3) >= 10
        mant /= 10; e += 1
    end
    return e == 0 ? @sprintf("\$%.3f\$", mant) : @sprintf("\$%.3f \\times 10^{%d}\$", mant, e)
end

function latex_table(rows::Vector{<:Pair}; label="tab:StatsTest8", caption="")
    has_truth = haskey(last(first(rows)), :rmse_truth)
    io = IOBuffer()
    println(io, "\\begin{table}\n\t\\centering")
    println(io, "\t\\begin{tabular}{l", has_truth ? "cccccc" : "cccc", "}\n\t\t\\toprule")
    print(io, "\t\tMethod & \\makecell{RMSE \\\\ mean--MC} & \$\\max |\\Delta\\sigma|\$ & ",
              "\$\\overline{\\KL}(\\mathring{Z}|| \\cdot)\$ & \\makecell{\$2\\sigma\$ coverage \\\\ of \$\\mu_{\\mathring{Z}}\$}")
    has_truth && print(io, " & RMSE vs truth & \\makecell{\$2\\sigma\$ \\\\ Coverage}")
    println(io, " \\\\\n\t\t\\midrule")
    for (name, r) in rows
        print(io, "\t\t", name, " & ", sci(r.rmse_mean), " & ", sci(r.max_dσ), " & ",
              sci(r.kl_bar), " & ", @sprintf("\$%.3f\$", r.cov_refmean))
        has_truth && print(io, " & ", sci(r.rmse_truth), " & ", @sprintf("\$%.3f\$", r.cov_truth))
        println(io, " \\\\")
    end
    println(io, "\t\t\\bottomrule\n\t\\end{tabular}\\caption{", caption, "}\\label{", label, "}\n\\end{table}")
    return String(take!(io))
end

# =====================================================================
# 5. Self-tests & plotting
# =====================================================================
function run_self_tests(rng; ntest=20)
    for _ in 1:ntest
        x, y = 2 .* randn(rng, 2), 2 .* randn(rng, 2)
        @assert isapprox(L_pde_y_rbf(x, y), L_pde_y(k, x, y); rtol=1e-8, atol=1e-12)
        @assert isapprox(L_pde_x(k, y, x), L_pde_y(k, x, y); rtol=1e-8, atol=1e-12)
    end
    return true
end

function overlay_points!(p, Y_noisy, Y_colloc)
    scatter!(p, first.(Y_noisy), last.(Y_noisy), label="Measurements", color=:red,
             markersize=6, markerstrokecolor=:black)
    scatter!(p, first.(Y_colloc), last.(Y_colloc), label="Collocation", color=:white,
             markersize=5, shape=:xcross, markerstrokewidth=2)
end

# v is ordered as vec([.. for yi in ys, xi in xs]) ⇒ reshape gives rows = y (heatmap convention)
function heat(xs, ys, v, ttl, Y_noisy, Y_colloc; cmap=:viridis, clims=:auto)
    p = heatmap(xs, ys, reshape(v, length(ys), length(xs)); title=ttl, color=cmap,
                aspect_ratio=:equal, clims=clims)
    overlay_points!(p, Y_noisy, Y_colloc)
    return p
end
