# ==============================================================================
# Projection Pursuit Regression (ESL Section 11.2)
# ==============================================================================
#
# Projection pursuit is a precursor to neural networks that models
# f(X) as a sum of ridge functions.
#
# Reference: ESL Section 11.2 - Projection Pursuit Regression
# ==============================================================================

"""
    ProjectionPursuitRegression <: RegressionModel{Float64}

Projection Pursuit Regression (PPR).

From ESL Section 11.2: PPR has the form:
    f(X) = ∑ₘ gₘ(ωₘ'X)

where ωₘ are unit vectors (projection directions) and gₘ are smooth
univariate functions (ridge functions).

The model is additive in unknown directions, making it more general
than additive models (which are additive in coordinate directions).

# Algorithm
1. For m = 1, ..., M:
   a. Find direction ωₘ that maximizes correlation with residual
   b. Fit smooth function gₘ to projected data
   c. Update residuals

# Fields
- `M`: Number of terms
- `ω`: Projection directions (p × M)
- `g`: Ridge functions
- `μ`: Mean of training y
"""
mutable struct ProjectionPursuitRegression <: RegressionModel{Float64}
    M::Int
    ω::Matrix{Float64}
    g::Vector{Any}  # Smoothers
    μ::Float64
    fitted::Bool
    n_features::Int

    function ProjectionPursuitRegression(M::Int=5)
        new(M, zeros(0, 0), Any[], 0.0, false, 0)
    end
end

"""
    fit!(model::ProjectionPursuitRegression, X::AbstractMatrix, y::AbstractVector;
        max_iter=20, smoother=:smoothing_spline)

Fit PPR model using alternating optimization.

# Algorithm
For each term m:
1. Initialize ω randomly
2. Alternate until convergence:
   a. Given ω, fit g by smoothing y on ω'X
   b. Given g, optimize ω to minimize residual sum of squares
"""
function fit!(model::ProjectionPursuitRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real};
             max_iter::Int=20, tol::Float64=1e-6,
             smoother::Symbol=:smoothing_spline,
             df_per_term::Float64=4.0,
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    model.n_features = p
    X_f = Float64.(X)
    y_f = Float64.(y)

    model.μ = mean(y_f)
    residual = y_f .- model.μ

    model.ω = zeros(p, model.M)
    model.g = Any[]

    for m in 1:model.M
        # Initialize direction randomly
        ω = randn(rng, p)
        ω ./= norm(ω)

        # Alternating optimization
        prev_rss = Inf

        for iter in 1:max_iter
            # Step 1: Given ω, fit g
            z = X_f * ω
            g_result = _fit_smoother(z, residual; smoother=smoother, df=df_per_term)

            # Step 2: Given g, optimize ω
            # Use gradient descent on RSS
            ω = _optimize_direction(X_f, residual, ω, g_result; rng=rng)
            ω ./= norm(ω)

            # Check convergence
            z = X_f * ω
            fitted = g_result.predict(z)
            rss = sum((residual .- fitted).^2)

            if abs(prev_rss - rss) / max(prev_rss, 1e-10) < tol
                break
            end
            prev_rss = rss
        end

        model.ω[:, m] = ω

        # Final smooth fit for this term
        z = X_f * ω
        g_final = _fit_smoother(z, residual; smoother=smoother, df=df_per_term)
        push!(model.g, g_final)

        # Update residuals
        residual = residual .- g_final.predict(z)
    end

    model.fitted = true
    return model
end

function _fit_smoother(z::Vector{Float64}, y::Vector{Float64};
                      smoother::Symbol=:smoothing_spline, df::Float64=4.0)
    n = length(z)

    # Sort by z for smoothing
    perm = sortperm(z)
    z_sorted = z[perm]
    y_sorted = y[perm]

    if smoother == :smoothing_spline
        # Simple cubic smoothing spline via regularized regression
        fitted, predict_fn = _cubic_smooth(z_sorted, y_sorted, df)

        # Unsort fitted values
        fitted_unsorted = zeros(n)
        fitted_unsorted[perm] = fitted

        return (fitted=fitted_unsorted, predict=predict_fn)

    elseif smoother == :supersmoother
        # Friedman's SuperSmoother (simplified)
        fitted, predict_fn = _super_smooth(z_sorted, y_sorted)

        fitted_unsorted = zeros(n)
        fitted_unsorted[perm] = fitted

        return (fitted=fitted_unsorted, predict=predict_fn)
    else
        throw(ArgumentError("Unknown smoother: $smoother"))
    end
end

function _cubic_smooth(z::Vector{Float64}, y::Vector{Float64}, df::Float64)
    n = length(z)

    # Natural cubic spline basis
    n_knots = min(floor(Int, df + 1), n ÷ 4)
    knots = quantile(z, range(0, 1, length=n_knots+2)[2:end-1])

    # Design matrix
    B = zeros(n, n_knots + 2)  # Linear + spline basis
    B[:, 1] .= 1.0
    B[:, 2] = z

    for (k, κ) in enumerate(knots)
        B[:, k+2] = max.(z .- κ, 0).^3
    end

    # Ridge regularization for smoothness
    λ = 0.01
    β = (B' * B + λ * I(size(B, 2))) \ (B' * y)

    fitted = B * β

    # Prediction function
    function predict_fn(z_new)
        m = length(z_new)
        B_new = zeros(m, n_knots + 2)
        B_new[:, 1] .= 1.0
        B_new[:, 2] = z_new
        for (k, κ) in enumerate(knots)
            B_new[:, k+2] = max.(z_new .- κ, 0).^3
        end
        return B_new * β
    end

    return fitted, predict_fn
end

function _super_smooth(z::Vector{Float64}, y::Vector{Float64})
    n = length(z)

    # Local linear regression with variable bandwidth
    spans = [0.05, 0.2, 0.5]  # Different smoothness levels

    # Compute smooths at different spans
    smooths = zeros(n, length(spans))
    for (i, span) in enumerate(spans)
        smooths[:, i] = _local_linear_smooth(z, y, span)
    end

    # Cross-validation to select span at each point
    fitted = zeros(n)
    for i in 1:n
        # Use leave-one-out CV (simplified: just use smallest residual)
        resids = [abs(y[i] - smooths[i, j]) for j in 1:length(spans)]
        best_j = argmin(resids)
        fitted[i] = smooths[i, best_j]
    end

    # For prediction, use the middle span
    function predict_fn(z_new)
        return _local_linear_smooth_predict(z, y, z_new, 0.2)
    end

    return fitted, predict_fn
end

function _local_linear_smooth(z::Vector{Float64}, y::Vector{Float64}, span::Float64)
    n = length(z)
    fitted = zeros(n)
    k = max(floor(Int, span * n), 3)

    for i in 1:n
        # Find k nearest neighbors
        dists = abs.(z .- z[i])
        idx = sortperm(dists)[1:k]
        h = maximum(dists[idx])

        # Tricube weights
        w = zeros(k)
        for (j, ii) in enumerate(idx)
            u = dists[ii] / (h + 1e-10)
            if u < 1
                w[j] = (1 - u^3)^3
            end
        end

        # Weighted least squares
        Z = hcat(ones(k), z[idx] .- z[i])
        W = Diagonal(w)
        β = (Z' * W * Z + 1e-6 * I(2)) \ (Z' * W * y[idx])
        fitted[i] = β[1]
    end

    return fitted
end

function _local_linear_smooth_predict(z_train::Vector{Float64}, y_train::Vector{Float64},
                                     z_new::AbstractVector, span::Float64)
    n_train = length(z_train)
    m = length(z_new)
    k = max(floor(Int, span * n_train), 3)

    predictions = zeros(m)

    for i in 1:m
        dists = abs.(z_train .- z_new[i])
        idx = sortperm(dists)[1:k]
        h = maximum(dists[idx])

        w = zeros(k)
        for (j, ii) in enumerate(idx)
            u = dists[ii] / (h + 1e-10)
            if u < 1
                w[j] = (1 - u^3)^3
            end
        end

        Z = hcat(ones(k), z_train[idx] .- z_new[i])
        W = Diagonal(w)
        β = (Z' * W * Z + 1e-6 * I(2)) \ (Z' * W * y_train[idx])
        predictions[i] = β[1]
    end

    return predictions
end

function _optimize_direction(X::Matrix{Float64}, y::Vector{Float64},
                            ω_init::Vector{Float64}, g_result;
                            max_iter::Int=10, lr::Float64=0.1,
                            rng::AbstractRNG=Random.GLOBAL_RNG)
    p = length(ω_init)
    ω = copy(ω_init)

    for iter in 1:max_iter
        z = X * ω
        fitted = g_result.predict(z)
        residual = y .- fitted

        # Numerical gradient
        grad = zeros(p)
        ε = 1e-5

        for j in 1:p
            ω_plus = copy(ω)
            ω_plus[j] += ε
            z_plus = X * ω_plus
            rss_plus = sum((y .- g_result.predict(z_plus)).^2)

            ω_minus = copy(ω)
            ω_minus[j] -= ε
            z_minus = X * ω_minus
            rss_minus = sum((y .- g_result.predict(z_minus)).^2)

            grad[j] = (rss_plus - rss_minus) / (2 * ε)
        end

        ω .-= lr .* grad
        ω ./= norm(ω)
    end

    return ω
end

function predict(model::ProjectionPursuitRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    X_f = Float64.(X_new)

    predictions = fill(model.μ, n)

    for m in 1:model.M
        z = X_f * model.ω[:, m]
        predictions .+= model.g[m].predict(z)
    end

    return predictions
end

"""
    ppr_term_importance(model::ProjectionPursuitRegression, X::AbstractMatrix)

Compute importance of each PPR term based on variance explained.
"""
function ppr_term_importance(model::ProjectionPursuitRegression,
                            X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    X_f = Float64.(X)

    term_contributions = zeros(n, model.M)
    for m in 1:model.M
        z = X_f * model.ω[:, m]
        term_contributions[:, m] = model.g[m].predict(z)
    end

    # Variance of each term
    variances = [var(term_contributions[:, m]) for m in 1:model.M]
    total_var = sum(variances)

    if total_var > 0
        importance = variances ./ total_var
    else
        importance = fill(1.0 / model.M, model.M)
    end

    return (importance=importance, variances=variances)
end

"""
    ppr_partial_dependence(model::ProjectionPursuitRegression, X::AbstractMatrix,
                          term::Int; grid_resolution=50)

Partial dependence plot for a specific PPR term.
"""
function ppr_partial_dependence(model::ProjectionPursuitRegression,
                               X::AbstractMatrix{<:Real}, term::Int;
                               grid_resolution::Int=50)
    model.fitted || throw(ErrorException("Model must be fitted first"))
    1 <= term <= model.M || throw(ArgumentError("Invalid term index"))

    X_f = Float64.(X)
    z = X_f * model.ω[:, term]

    grid = range(minimum(z), maximum(z), length=grid_resolution)
    pd_values = model.g[term].predict(collect(grid))

    return (grid=collect(grid), values=pd_values, direction=model.ω[:, term])
end

is_fitted(model::ProjectionPursuitRegression) = model.fitted

function Base.show(io::IO, model::ProjectionPursuitRegression)
    if model.fitted
        print(io, "ProjectionPursuitRegression($(model.M) terms, fitted)")
    else
        print(io, "ProjectionPursuitRegression($(model.M) terms)")
    end
end

export ProjectionPursuitRegression
export ppr_term_importance, ppr_partial_dependence
