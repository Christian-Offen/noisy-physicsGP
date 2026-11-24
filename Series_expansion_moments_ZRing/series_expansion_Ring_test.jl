using LinearAlgebra
using ForwardDiff
using HCubature
using LaTeXStrings
using Plots


# --- Problem Setup & Constants ---
const y_star = [0.2, 1.2]      # [y1* (eval), y2* (derivative)]
const z_star = [0.5, 0.8]      # Observation values
const σ_η    = [0.2, 0.3]      # Output noise standard deviations
const y_eval = 0.6             # Target evaluation location

# Prior GP & observable definitions
m(y) = y
dm(y) = 1.0
k(y1, y2) = exp(-0.5 * (y1 - y2)^2)

function Σ_WW(x)
    c11 = 1.0 + σ_η[1]^2
    c22 = 1.0 + σ_η[2]^2
    c12 = (x[1] - x[2]) * k(x[1], x[2])
    return [c11 c12; c12 c22]
end

k_x(y, x) = [k(y, x[1]), (y - x[2]) * k(y, x[2])]
f_m(x) = [m(x[1]), dm(x[2])]

# Conditional GP statistics given fixed inputs x
function μ_ring(y, x)
    S = Σ_WW(x)
    return m(y) + dot(k_x(y, x), S \ (z_star - f_m(x)))
end

function Σ_ring(y, x)
    S = Σ_WW(x)
    kx = k_x(y, x)
    return k(y, y) - dot(kx, S \ kx)
end

h_func(y, x) = μ_ring(y, x)^2 + Σ_ring(y, x)

function p_W_given_X(x)
    S = Σ_WW(x)
    res = z_star - f_m(x)
    quad = dot(res, S \ res)
    return exp(-0.5 * quad) / (2π * sqrt(det(S)))
end

log_p_W_given_X(x) = log(p_W_given_X(x))

# --- Automatic Differentiation for Series Expansion ---
# Compute gradients and Laplacians (tr(Hessian)) via ForwardDiff
grad_μ(x) = ForwardDiff.gradient(x_ -> μ_ring(y_eval, x_), x)
lap_μ(x)  = tr(ForwardDiff.hessian(x_ -> μ_ring(y_eval, x_), x))

grad_h(x) = ForwardDiff.gradient(x_ -> h_func(y_eval, x_), x)
lap_h(x)  = tr(ForwardDiff.hessian(x_ -> h_func(y_eval, x_), x))

grad_log_p(x) = ForwardDiff.gradient(log_p_W_given_X, x)

# Precompute expansion terms at y*
const μ_0 = μ_ring(y_eval, y_star)
const h_0 = h_func(y_eval, y_star)

const prop_coeff_μ = 0.5 * (lap_μ(y_star) + 2.0 * dot(grad_μ(y_star), grad_log_p(y_star)))
const prop_coeff_h = 0.5 * (lap_h(y_star) + 2.0 * dot(grad_h(y_star), grad_log_p(y_star)))

prop_E_Z(σ_ε)  = μ_0 + σ_ε^2 * prop_coeff_μ
prop_E_Z2(σ_ε) = h_0 + σ_ε^2 * prop_coeff_h

# --- Numerical Integration (Exact Moments) ---
function exact_moments(σ_ε)
    p_X(x) = exp(-0.5 * norm((x .- y_star) ./ σ_ε)^2) / (2π * σ_ε^2)
    
    xmin = y_star .- 6.0 * σ_ε
    xmax = y_star .+ 6.0 * σ_ε
    
    num_μ, _ = hcubature(x -> μ_ring(y_eval, x) * p_W_given_X(x) * p_X(x), xmin, xmax)
    num_h, _ = hcubature(x -> h_func(y_eval, x) * p_W_given_X(x) * p_X(x), xmin, xmax)
    den, _   = hcubature(x -> p_W_given_X(x) * p_X(x), xmin, xmax)
    
    return num_μ / den, num_h / den
end

# --- Experiment Execution ---
σ_ε_range = [0.1, 0.05, 0.025, 0.0125, 0.00625]
errors_μ  = Float64[]
errors_h  = Float64[]

for σ_ε in σ_ε_range
    exact_μ, exact_h = exact_moments(σ_ε)
    push!(errors_μ, abs(exact_μ - prop_E_Z(σ_ε)))
    push!(errors_h, abs(exact_h - prop_E_Z2(σ_ε)))
end

# Reference O(σ_ε^4) line for visual scaling
ref_scaling = (σ_ε_range .^ 4) .* (errors_μ[1] / σ_ε_range[1]^4)

# --- Plotting Results ---
plot(σ_ε_range, errors_μ, 
     xscale=:log10, yscale=:log10, 
     marker=:circle, markersize=5, linewidth=2, 
     label=L"\textrm{error\, } \mathbb{E}[Z]", 
     xlabel=L"\textrm{input\, noise\, }\sigma_\epsilon", 
     ylabel="error",
     title="Truncation Error",
     legend=:topleft)

plot!(σ_ε_range, errors_h, 
      marker=:square, markersize=5, linewidth=2, 
      label=L"\textrm{error\, }\mathbb{E}[Z^2]")

plot!(σ_ε_range, ref_scaling, 
      linestyle=:dash, color=:black, linewidth=1.5,
      label=L"\mathcal{O}(\sigma_\epsilon^4)")

savefig("./Test_series_expansion/plot_loglog.pdf")