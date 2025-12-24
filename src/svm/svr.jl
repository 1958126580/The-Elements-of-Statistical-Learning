# ==============================================================================
# Support Vector Regression (ESL Section 12.3.6)
# ==============================================================================
#
# Support Vector Machine for regression using ε-insensitive loss.
#
# Reference: ESL Section 12.3.6 - SVR
# ==============================================================================

"""
    SVR <: RegressionModel{Float64}

Support Vector Regression.

From ESL Section 12.3.6: SVR uses ε-insensitive loss function:
    L_ε(y, f) = max(0, |y - f| - ε)

This creates an "ε-tube" around the prediction where errors are ignored.

# Optimization Problem
    minimize    ½||w||² + C ∑ᵢ (ξᵢ + ξᵢ*)
    subject to  yᵢ - f(xᵢ) ≤ ε + ξᵢ
                f(xᵢ) - yᵢ ≤ ε + ξᵢ*
                ξᵢ, ξᵢ* ≥ 0

# Dual Solution
    f(x) = ∑ᵢ (αᵢ - αᵢ*) K(xᵢ, x) + b

# Fields
- `C`: Regularization parameter
- `ε`: Epsilon in ε-insensitive loss
- `kernel`: Kernel function
"""
mutable struct SVR <: RegressionModel{Float64}
    C::Float64
    ε::Float64
    kernel::AbstractSVMKernel
    tol::Float64
    max_iter::Int

    # Fitted parameters
    support_vectors::Matrix{Float64}
    support_vector_indices::Vector{Int}
    dual_coef::Vector{Float64}  # (αᵢ - αᵢ*) for support vectors
    intercept::Float64
    n_support::Int

    X_train::Matrix{Float64}
    y_train::Vector{Float64}
    fitted::Bool

    function SVR(; C::Float64=1.0, ε::Float64=0.1,
                kernel::AbstractSVMKernel=RBFKernel(),
                tol::Float64=1e-3, max_iter::Int=10000)
        C > 0 || throw(ArgumentError("C must be positive"))
        ε >= 0 || throw(ArgumentError("ε must be non-negative"))
        new(C, ε, kernel, tol, max_iter,
            zeros(0, 0), Int[], Float64[], 0.0, 0,
            zeros(0, 0), Float64[], false)
    end
end

"""
    fit!(model::SVR, X::AbstractMatrix, y::AbstractVector)

Fit SVR using modified SMO algorithm.
"""
function fit!(model::SVR, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    model.X_train = Float64.(X)
    model.y_train = Float64.(y)

    # Compute kernel matrix
    K = compute_kernel_matrix(model.kernel, model.X_train)

    # SMO for SVR
    α, α_star, b = _smo_svr_solver(K, model.y_train, model.C, model.ε,
                                    model.tol, model.max_iter)

    # Extract support vectors (where α - α* ≠ 0)
    dual_coef = α .- α_star
    sv_idx = findall(abs.(dual_coef) .> 1e-8)

    model.support_vector_indices = sv_idx
    model.support_vectors = model.X_train[sv_idx, :]
    model.dual_coef = dual_coef[sv_idx]
    model.intercept = b
    model.n_support = length(sv_idx)

    model.fitted = true
    return model
end

"""
    _smo_svr_solver(K, y, C, ε, tol, max_iter)

SMO solver for SVR.

Optimizes pairs (αᵢ, αᵢ*) or pairs from different samples.
"""
function _smo_svr_solver(K::Matrix{Float64}, y::Vector{Float64},
                        C::Float64, ε::Float64, tol::Float64, max_iter::Int)
    n = length(y)
    α = zeros(n)
    α_star = zeros(n)
    b = 0.0

    # Initialize gradients
    G = fill(-ε, n)  # Gradient for α
    G_star = fill(-ε, n)  # Gradient for α*

    for iter in 1:max_iter
        num_changed = 0

        for i in 1:n
            # Compute prediction and error
            f_i = sum((α[k] - α_star[k]) * K[k, i] for k in 1:n) + b
            r_i = y[i] - f_i

            # Check KKT for αᵢ
            if (r_i > ε && α[i] > 0) || (r_i < ε && α[i] < C)
                # Optimize α[i]
                j = rand(setdiff(1:n, [i]))

                α_i_old = α[i]
                α_j_old = α[j]

                # Compute bounds and optimal value
                η = K[i, i] + K[j, j] - 2 * K[i, j]
                if η < 1e-10
                    continue
                end

                f_j = sum((α[k] - α_star[k]) * K[k, j] for k in 1:n) + b
                r_j = y[j] - f_j

                # Update
                δ = (r_i - r_j) / η
                α[i] = clamp(α[i] + δ, 0, C)
                α[j] = clamp(α[j] - δ, 0, C)

                if abs(α[i] - α_i_old) + abs(α[j] - α_j_old) > 1e-5
                    num_changed += 1
                end
            end

            # Check KKT for αᵢ*
            if (-r_i > ε && α_star[i] > 0) || (-r_i < ε && α_star[i] < C)
                j = rand(setdiff(1:n, [i]))

                α_star_i_old = α_star[i]
                α_star_j_old = α_star[j]

                η = K[i, i] + K[j, j] - 2 * K[i, j]
                if η < 1e-10
                    continue
                end

                f_j = sum((α[k] - α_star[k]) * K[k, j] for k in 1:n) + b
                r_j = y[j] - f_j

                δ = (-r_i + r_j) / η
                α_star[i] = clamp(α_star[i] + δ, 0, C)
                α_star[j] = clamp(α_star[j] - δ, 0, C)

                if abs(α_star[i] - α_star_i_old) + abs(α_star[j] - α_star_j_old) > 1e-5
                    num_changed += 1
                end
            end
        end

        # Update b
        b = _compute_svr_intercept(K, y, α, α_star, ε, C)

        if num_changed == 0
            break
        end
    end

    return α, α_star, b
end

function _compute_svr_intercept(K::Matrix{Float64}, y::Vector{Float64},
                               α::Vector{Float64}, α_star::Vector{Float64},
                               ε::Float64, C::Float64)
    n = length(y)
    b_values = Float64[]

    for i in 1:n
        f_i = sum((α[k] - α_star[k]) * K[k, i] for k in 1:n)

        if 0 < α[i] < C
            push!(b_values, y[i] - ε - f_i)
        end
        if 0 < α_star[i] < C
            push!(b_values, y[i] + ε - f_i)
        end
    end

    if isempty(b_values)
        return 0.0
    end
    return mean(b_values)
end

function predict(model::SVR, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    predictions = fill(model.intercept, m)

    for i in 1:m
        for j in 1:model.n_support
            k_val = model.kernel(X_f[i, :], model.support_vectors[j, :])
            predictions[i] += model.dual_coef[j] * k_val
        end
    end

    return predictions
end

"""
    NuSVR <: RegressionModel{Float64}

ν-SVR: Alternative parameterization of SVR.

Uses ν ∈ (0, 1] to control the fraction of support vectors and
automatically determine ε.

ν is an upper bound on the fraction of margin errors and
a lower bound on the fraction of support vectors.
"""
mutable struct NuSVR <: RegressionModel{Float64}
    ν::Float64
    C::Float64
    kernel::AbstractSVMKernel
    tol::Float64
    max_iter::Int

    support_vectors::Matrix{Float64}
    dual_coef::Vector{Float64}
    intercept::Float64
    n_support::Int
    ε_fitted::Float64

    X_train::Matrix{Float64}
    fitted::Bool

    function NuSVR(; ν::Float64=0.5, C::Float64=1.0,
                  kernel::AbstractSVMKernel=RBFKernel(),
                  tol::Float64=1e-3, max_iter::Int=10000)
        0 < ν <= 1 || throw(ArgumentError("ν must be in (0, 1]"))
        new(ν, C, kernel, tol, max_iter,
            zeros(0, 0), Float64[], 0.0, 0, 0.0,
            zeros(0, 0), false)
    end
end

function fit!(model::NuSVR, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    model.X_train = Float64.(X)
    y_f = Float64.(y)

    # Compute kernel matrix
    K = compute_kernel_matrix(model.kernel, model.X_train)

    # Solve ν-SVR (simplified: iterate ε to match ν)
    # Start with a guess for ε
    ε = std(y_f) * 0.1

    for outer_iter in 1:10
        # Solve SVR with current ε
        α, α_star, b = _smo_svr_solver(K, y_f, model.C, ε, model.tol, model.max_iter)

        # Count support vectors
        n_sv = sum(abs.(α .- α_star) .> 1e-8)
        fraction_sv = n_sv / n

        # Adjust ε to target ν
        if fraction_sv < model.ν * 0.9
            ε *= 0.8  # Decrease ε to get more SVs
        elseif fraction_sv > model.ν * 1.1
            ε *= 1.2  # Increase ε to get fewer SVs
        else
            break
        end
    end

    model.ε_fitted = ε

    # Final fit
    α, α_star, b = _smo_svr_solver(K, y_f, model.C, ε, model.tol, model.max_iter)

    dual_coef = α .- α_star
    sv_idx = findall(abs.(dual_coef) .> 1e-8)

    model.support_vectors = model.X_train[sv_idx, :]
    model.dual_coef = dual_coef[sv_idx]
    model.intercept = b
    model.n_support = length(sv_idx)

    model.fitted = true
    return model
end

function predict(model::NuSVR, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    predictions = fill(model.intercept, m)

    for i in 1:m
        for j in 1:model.n_support
            k_val = model.kernel(X_f[i, :], model.support_vectors[j, :])
            predictions[i] += model.dual_coef[j] * k_val
        end
    end

    return predictions
end

"""
    quantile_svr(X, y, quantile; C=1.0, kernel=RBFKernel())

SVR for quantile regression using asymmetric loss.

Pinball loss: L_τ(y, f) = τ(y - f)₊ + (1-τ)(f - y)₊
"""
function quantile_svr(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real},
                     τ::Float64; C::Float64=1.0,
                     kernel::AbstractSVMKernel=RBFKernel(),
                     max_iter::Int=1000, rng::AbstractRNG=Random.GLOBAL_RNG)
    0 < τ < 1 || throw(ArgumentError("τ must be in (0, 1)"))

    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    K = compute_kernel_matrix(kernel, X_f)

    # Use gradient descent on the dual with asymmetric costs
    α_plus = zeros(n)  # For y > f
    α_minus = zeros(n)  # For y < f

    lr = 0.01 / n

    for iter in 1:max_iter
        # Compute predictions
        coef = α_plus .- α_minus
        f = K * coef

        # Gradient update
        for i in 1:n
            residual = y_f[i] - f[i]

            if residual > 0
                α_plus[i] = min(C * τ, α_plus[i] + lr * residual)
            else
                α_minus[i] = min(C * (1 - τ), α_minus[i] - lr * residual)
            end
        end
    end

    coef = α_plus .- α_minus
    sv_idx = findall(abs.(coef) .> 1e-8)
    b = median(y_f .- K * coef)

    # Prediction function
    function predict_fn(X_new)
        m = size(X_new, 1)
        X_new_f = Float64.(X_new)
        K_new = compute_kernel_matrix(kernel, X_new_f, X_f)
        return K_new * coef .+ b
    end

    return (predict=predict_fn, coefficients=coef, intercept=b,
            support_vectors=sv_idx)
end

is_fitted(model::SVR) = model.fitted
is_fitted(model::NuSVR) = model.fitted

function Base.show(io::IO, model::SVR)
    kernel_name = typeof(model.kernel).name.name
    if model.fitted
        print(io, "SVR($kernel_name, C=$(model.C), ε=$(model.ε), $(model.n_support) SVs)")
    else
        print(io, "SVR($kernel_name, C=$(model.C), ε=$(model.ε))")
    end
end

export SVR, NuSVR, quantile_svr
