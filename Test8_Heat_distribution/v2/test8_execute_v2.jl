# test8_execute_v2.jl
# Run with:   julia --project=. -t auto "Test8_Heat_distribution\v2\test8_execute_v2.jl"
# (commit Project.toml + Manifest.toml for exact package versions)

using LinearAlgebra, Random, Statistics, Printf, Serialization, Pkg
using Distributions, ForwardDiff, Turing, MCMCChains, Plots

const SEED       = 20261109
const N_CHAINS   = 4        # fixed: must NOT depend on the number of threads
const N_SAMPLES  = 2000     # per chain, after adaptation
const N_ADAPT    = 1000
const RES        = 50
const BOUNDS     = (-2.0, 2.0)
const OUTDIR     = "Test8_Heat_distribution\v2"

BLAS.set_num_threads(1)     # avoid oversubscription with Julia threads
Random.seed!(SEED)          # global RNG (only a fallback; explicit RNGs are used below)

include("Test8_Heat_distribution\v2\test8_setup_v2.jl")
mkpath(OUTDIR)
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # headless plotting

open(joinpath(OUTDIR, "run_info.txt"), "w") do io
    println(io, "Julia $(VERSION), threads = $(Threads.nthreads()), SEED = $SEED")
    println(io, "chains = $N_CHAINS, samples/chain = $N_SAMPLES, adapt = $N_ADAPT")
    Pkg.status(; io=io)
end
@info "Julia $(VERSION) with $(Threads.nthreads()) threads"

# --- 1. Data --------------------------------------------------------------
Y_noisy  = [[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [0.0, 0.0]]
Z_noisy  = [0.2, 0.1, 0.3, 0.2, 1.5]
Y_colloc = [[x, y] for x in -1.5:1.5:1.5 for y in -1.5:1.5:1.5]
Σ_ϵ = [0.01 0.0; 0.0 0.01]                    # σ_ϵ = 0.1
n1, d = length(Y_noisy), length(Y_noisy[1])
Σ_η = Matrix(0.0025 * I, n1, n1)              # σ_η = 0.05
z_all = vcat(Z_noisy, zeros(length(Y_colloc)))

# Optional ground truth T(x) (none is known for this data set). If set, two extra columns
# (RMSE vs truth, 2σ coverage of truth) are added to the table.
TRUTH = nothing

# --- 2. Precomputation & self-tests ---------------------------------------
run_self_tests(Xoshiro(SEED + 1))
CC = colloc_block(Y_colloc)

xs = range(BOUNDS..., length=RES)
ys = range(BOUNDS..., length=RES)
pts = vec([[xi, yi] for yi in ys, xi in xs])

# --- 3. NIGP S and standard GP (input noise ignored) ----------------------
post_S  = nigp_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η, CC)
post_GP = nigp_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η, CC; ignore_input_noise=true)
@info "S: b-sequence converged=$(post_S.converged) after $(post_S.iters) iterations; " *
      "fixed-point error |b - ∇E[S](y*)|/|∇E[S]| = $(fixed_point_error(post_S))"

μS, σS = predict(post_S, pts)
μG, σG = predict(post_GP, pts)

# --- 4. MCMC reference Z̊ ---------------------------------------------------
model   = exact_posterior_model(z_all, Y_noisy, Y_colloc, Σ_ϵ, Σ_η, CC)
sampler = NUTS(N_ADAPT, 0.8; adtype=AutoForwardDiff())
t_mcmc = @elapsed chain = sample(Xoshiro(SEED), model, sampler, MCMCThreads(), N_SAMPLES, N_CHAINS;
                                 chain_type=MCMCChains.Chains, progress=false)
serialize(joinpath(OUTDIR, "chain_test8.jls"), chain)

ss = summarystats(chain)
display(ss)
ess_col = haskey(ss.nt, :ess_bulk) ? ss.nt.ess_bulk : ss.nt.ess
@info @sprintf("MCMC: %.1f s, max R̂ = %.4f, min ESS = %.0f", t_mcmc, maximum(ss.nt.rhat), minimum(ess_col))

eps_s = epsilon_samples(chain, n1, d)
μZ, σZ = reference_moments(eps_s, Y_noisy, Z_noisy, Y_colloc, Σ_η, CC, pts)

# --- 5. Metrics -----------------------------------------------------------
truth_vals = TRUTH === nothing ? nothing : TRUTH.(pts)
rows = ["\$\\mathring{Z}\$" => compare_metrics(μZ, σZ, μZ, σZ; truth=truth_vals),
        "NIGP \$S\$"        => compare_metrics(μZ, σZ, μS, σS; truth=truth_vals),
        "GP"                => compare_metrics(μZ, σZ, μG, σG; truth=truth_vals)]

println("\nMethod      RMSE mean-MC   max|Δσ|        KL̄            2σ-cov(μ_Z̊)")
for (name, r) in rows
    @printf("%-10s  %.4e     %.4e     %.4e     %.3f\n",
            replace(name, r"[\$\\{}]" => ""), r.rmse_mean, r.max_dσ, r.kl_bar, r.cov_refmean)
end

tex = latex_table(rows; caption = "Experiment Test 8 (heat equation, $(RES)\\times$(RES) grid on " *
    "\$[$(BOUNDS[1]), $(BOUNDS[2])]^2\$; reference: MCMC \$\\mathring{Z}\$). RMSE of means, " *
    "max.\\ difference in standard deviation, mean KL divergence bound, and fraction of test " *
    "points with \$|\\mu_{\\mathring{Z}}-\\mu|\\le 2\\sigma\$.")
write(joinpath(OUTDIR, "stats_test8.tex"), tex)
println("\n", tex)

# --- 6. Plots -------------------------------------------------------------
clμ = extrema(vcat(μZ, μS, μG))
clσ = extrema(vcat(σZ, σS, σG))
H(v, t; kw...) = heat(xs, ys, v, t, Y_noisy, Y_colloc; kw...)

fig = plot(H(μZ, "Mean Z̊"; clims=clμ), H(σZ, "Std Z̊"; cmap=:magma, clims=clσ),
           H(μS, "Mean S"; clims=clμ), H(σS, "Std S"; cmap=:magma, clims=clσ),
           H(μG, "Mean GP"; clims=clμ), H(σG, "Std GP"; cmap=:magma, clims=clσ),
           layout=(3, 2), size=(950, 1200))
savefig(fig, joinpath(OUTDIR, "heat_distribution_comparison.pdf"))

cld = (0.0, maximum(abs.(vcat(σS .- σZ, σG .- σZ))))
fig_d = plot(H(abs.(σS .- σZ), "|σ_S − σ_Z̊|"; cmap=:inferno, clims=cld),
             H(abs.(σG .- σZ), "|σ_GP − σ_Z̊|"; cmap=:inferno, clims=cld),
             layout=(1, 2), size=(950, 400))
savefig(fig_d, joinpath(OUTDIR, "heat_distribution_std_error.pdf"))

savefig(plot(H(μS, "Mean S"), H(σS, "Std Dev S"; cmap=:magma), layout=(1, 2), size=(950, 400)),
        joinpath(OUTDIR, "heat_distribution.pdf"))
savefig(plot(H(μZ, "Mean Z̊"), H(σZ, "Std Dev Z̊"; cmap=:magma), layout=(1, 2), size=(950, 400)),
        joinpath(OUTDIR, "heat_distribution_MCMC.pdf"))
