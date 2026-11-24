# --- 1. Problem Setup & Operators ---
# RBF Kernel and its exact/AD derivatives
k(x, y; l=1.0) = exp(-sum(abs2, x .- y) / (2 * l^2))
m(x) = 0.0

# Conductivity field
κ(x) = 1.0 + 0.1 * x[1]
∇κ(x) = ForwardDiff.gradient(κ, x)

# Linear operators on the GP
# L_eval: T -> T(x)
# L_pde: T -> κ(x)ΔT(x) + ∇κ(x)⋅∇T(x)
function L_pde_x(k_func, x, y)
    # Applying the heat equation operator to the first argument of the kernel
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

# --- 2. Main Theorem Implementation ---
function compute_approximate_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η; max_iter=50, tol=1e-6)
    n1 = length(Y_noisy)
    n2 = length(Y_colloc)
    n = n1 + n2
    d = length(Y_noisy[1])
    
    Y_all = vcat(Y_noisy, Y_colloc)
    
    # Construct Σ_WW (Covariance of observables)
    Σ_WW = zeros(n, n)
    for i in 1:n, j in 1:n
        if i <= n1 && j <= n1
            Σ_WW[i, j] = k(Y_all[i], Y_all[j])
        elseif i <= n1 && j > n1
            Σ_WW[i, j] = L_pde_y(k, Y_all[i], Y_all[j])
        elseif i > n1 && j <= n1
            Σ_WW[i, j] = L_pde_x(k, Y_all[i], Y_all[j])
        else
            Σ_WW[i, j] = L_pde_xy(k, Y_all[i], Y_all[j])
        end
    end
    Σ_WW[1:n1, 1:n1] += Σ_η # Add observation noise
    # Add a small nugget to the PDE collocation block for numerical stability if needed
    Σ_WW += 1e-8 * I 
    
    # Prior mean of observables
    a = zeros(n) # Assuming m(x) = 0
    
    # Construct K' (Gradient of observables w.r.t inputs)
    K_prime = zeros(n*d, n)
    for i in 1:n, j in 1:n
        if i <= n1
            # ∇ f_i is the spatial gradient of the evaluation functional
            grad_func = ForwardDiff.gradient(x_ -> (j <= n1 ? k(x_, Y_all[j]) : L_pde_y(k, x_, Y_all[j])), Y_all[i])
            K_prime[(i-1)*d+1 : i*d, j] = grad_func
        else
            # For collocation points, input noise is 0, so these gradients don't affect the sequence
            K_prime[(i-1)*d+1 : i*d, j] .= 0.0 
        end
    end
    
    # Block diagonal constructor for sequence
    function B_mat(b_vec)
        B = zeros(n, n*d)
        for i in 1:n
            B[i, (i-1)*d+1 : i*d] = b_vec[(i-1)*d+1 : i*d]
        end
        return B
    end
    
    # Expanded input noise matrix
    Σ_ϵ_full = kron(Diagonal([i <= n1 ? 1.0 : 0.0 for i in 1:n]), Σ_ϵ)
    
    # Iterate b sequence (Eq 6)
    f_prime_m = zeros(n*d) # Since m(x)=0, gradients are 0
    b_curr = f_prime_m - K_prime * (Σ_WW \ (0 .- vcat(Z_noisy, zeros(n2))))
    
    for iter in 1:max_iter
        B_curr = B_mat(b_curr)
        Σ_inv = inv(Σ_WW + B_curr * Σ_ϵ_full * transpose(B_curr))
        b_next = f_prime_m - K_prime * Σ_inv * (0 .- vcat(Z_noisy, zeros(n2)))
        
        if norm(b_next - b_curr) < tol
            b_curr = b_next
            break
        end
        b_curr = b_next
    end
    
    # Construct predictive functions for mean and cov (Eq 7)
    B_inf = B_mat(b_curr)
    Σ_inv_final = inv(Σ_WW + B_inf * Σ_ϵ_full * transpose(B_inf))
    Z_residual = vcat(Z_noisy, zeros(n2)) - a
    
    function c_vec(y_star)
        cv = zeros(n)
        for i in 1:n
            cv[i] = i <= n1 ? k(Y_all[i], y_star) : L_pde_x(k, Y_all[i], y_star)
        end
        return cv
    end
    
    m_inf(y_star) = m(y_star) - dot(c_vec(y_star), Σ_inv_final * (0 .- Z_residual))
    k_inf(y1, y2) = k(y1, y2) - dot(c_vec(y1), Σ_inv_final * c_vec(y2))
    
    return m_inf, k_inf
end


# --- 3. MCMC for exact Mathring Z ---
@model function exact_gp_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η)
    n1 = length(Y_noisy)
    d = length(Y_noisy[1])
    
    # Sample true locations for the noisy inputs
    ϵ_mat ~ filldist(MvNormal(zeros(d), Σ_ϵ), n1)
    
    # Extract the element type (will be Float64 during sampling, Dual during AD)
    T = eltype(ϵ_mat)
    
    Y_true = [Y_noisy[i] - ϵ_mat[:, i] for i in 1:n1]
    
    # Construct exact kernel matrix for this specific realization of Y_true
    n = n1 + length(Y_colloc)
    Y_all = vcat(Y_true, Y_colloc)
    
    # Pass T to zeros() so it can hold Dual numbers when needed
    Σ_WW_exact = zeros(T, n, n)
    
    for i in 1:n, j in 1:n
        if i <= n1 && j <= n1
            Σ_WW_exact[i, j] = k(Y_all[i], Y_all[j])
        elseif i <= n1 && j > n1
            Σ_WW_exact[i, j] = L_pde_y(k, Y_all[i], Y_all[j])
        elseif i > n1 && j <= n1
            Σ_WW_exact[i, j] = L_pde_x(k, Y_all[i], Y_all[j])
        else
            Σ_WW_exact[i, j] = L_pde_xy(k, Y_all[i], Y_all[j])
        end
    end
    
    Σ_WW_exact[1:n1, 1:n1] += Σ_η
    Σ_WW_exact += 1e-8 * I
    
    # Condition GP observations
    Z_all = vcat(Z_noisy, zeros(length(Y_colloc)))
    
    # Ensure symmetry for the MvNormal constructor
    Z_all ~ MvNormal(zeros(n), Symmetric(Σ_WW_exact))
end

# To execute:
# chain = sample(exact_gp_posterior(Y_noisy, Z_noisy, Y_colloc, Σ_ϵ, Σ_η), NUTS(), 1000)
# (Average conditional GP predictions over posterior ϵ samples to get exact mean/var)


# ------- Plotting ----------

# Helper function to overlay point locations on a plot
function overlay_points!(p, Y_noisy, Y_colloc)
    x_meas = [pt[1] for pt in Y_noisy]
    y_meas = [pt[2] for pt in Y_noisy]
    x_coll = [pt[1] for pt in Y_colloc]
    y_coll = [pt[2] for pt in Y_colloc]

    scatter!(p, x_meas, y_meas, label="Measurements", color=:red, markersize=6, shape=:circle, markerstrokecolor=:black)
    scatter!(p, x_coll, y_coll, label="Collocation", color=:white, markersize=5, shape=:xcross, markerstrokewidth=2)
end

# 1. Updated Plotting Function for Approximate Posterior (S)
function plot_results(m_inf, k_inf, Y_noisy, Y_colloc; bounds=(-2.0, 2.0), res=50)
    x = range(bounds[1], bounds[2], length=res)
    y = range(bounds[1], bounds[2], length=res)
    
    mean_grid = [m_inf([xi, yi]) for yi in y, xi in x]
    std_grid  = [sqrt(max(0.0, k_inf([xi, yi], [xi, yi]))) for yi in y, xi in x]
    
    p1 = heatmap(x, y, mean_grid, title="Mean S", color=:viridis, aspect_ratio=:equal)
    overlay_points!(p1, Y_noisy, Y_colloc)
    
    p2 = heatmap(x, y, std_grid, title="Std Dev S", color=:magma, aspect_ratio=:equal)
    overlay_points!(p2, Y_noisy, Y_colloc)
    
    return plot(p1, p2, layout=(1,2), size=(950, 400))
end

# 2. Updated Plotting Function for Exact Posterior (Mathring Z)
function plot_exact_posterior_fast(chain, Y_noisy, Z_noisy, Y_colloc, Σ_η; bounds=(-2.0, 2.0), res=50)
    x = range(bounds[1], bounds[2], length=res)
    y = range(bounds[1], bounds[2], length=res)
    
    grid_pts = [[xi, yi] for yi in y for xi in x]
    n_grid = length(grid_pts)
    
    n1 = length(Y_noisy)
    n2 = length(Y_colloc)
    n = n1 + n2
    d = length(Y_noisy[1])
    Z_residual = vcat(Z_noisy, zeros(n2))
    
    ϵ_param_names = namesingroup(chain, :ϵ_mat)
    ϵ_samples = Array(chain[ϵ_param_names])
    num_samples = size(ϵ_samples, 1)
    
    sample_means = zeros(n_grid, num_samples)
    sample_vars  = zeros(n_grid, num_samples)
    prior_vars   = [k(pt, pt) for pt in grid_pts]
    
    println("Evaluating exact posterior across $res x $res grid using matrix vectorization...")
    
    for i in 1:num_samples
        ϵ_sample = reshape(ϵ_samples[i, :], d, n1)
        
        Y_true_sample = [Y_noisy[j] - ϵ_sample[:, j] for j in 1:n1]
        Y_all_sample = vcat(Y_true_sample, Y_colloc)
        
        Σ_WW_sample = zeros(n, n)
        for row in 1:n, col in 1:n
            if row <= n1 && col <= n1
                Σ_WW_sample[row, col] = k(Y_all_sample[row], Y_all_sample[col])
            elseif row <= n1 && col > n1
                Σ_WW_sample[row, col] = L_pde_y(k, Y_all_sample[row], Y_all_sample[col])
            elseif row > n1 && col <= n1
                Σ_WW_sample[row, col] = L_pde_x(k, Y_all_sample[row], Y_all_sample[col])
            else
                Σ_WW_sample[row, col] = L_pde_xy(k, Y_all_sample[row], Y_all_sample[col])
            end
        end
        Σ_WW_sample[1:n1, 1:n1] += Σ_η
        Σ_WW_sample += 1e-8 * I
        
        Σ_inv = inv(Σ_WW_sample)
        
        C_mat = zeros(n_grid, n)
        for j in 1:n
            if j <= n1
                for g in 1:n_grid
                    C_mat[g, j] = k(Y_all_sample[j], grid_pts[g])
                end
            else
                for g in 1:n_grid
                    C_mat[g, j] = L_pde_x(k, Y_all_sample[j], grid_pts[g])
                end
            end
        end
        
        sample_means[:, i] = C_mat * (Σ_inv * Z_residual)
        C_Σ_inv = C_mat * Σ_inv
        sample_vars[:, i] = prior_vars - sum(C_Σ_inv .* C_mat, dims=2)[:]
    end
    
    tot_means = vec(mean(sample_means, dims=2))
    tot_vars  = vec(mean(sample_vars, dims=2) + var(sample_means, dims=2))
    
    mean_grid = reshape(tot_means, res, res)
    std_grid  = reshape(sqrt.(max.(0.0, tot_vars)), res, res)
    
    p1 = heatmap(x, y, mean_grid, title="Mean Z̊", color=:viridis, aspect_ratio=:equal)
    overlay_points!(p1, Y_noisy, Y_colloc)
    
    p2 = heatmap(x, y, std_grid, title="Std Dev Z̊", color=:magma, aspect_ratio=:equal)
    overlay_points!(p2, Y_noisy, Y_colloc)
    
    return plot(p1, p2, layout=(1,2), size=(950, 400))
end

