# ==============================================================================
# High-Dimensional Methods (ESL Chapter 18)
# ==============================================================================
#
# Methods for high-dimensional data where p >> n.
#
# Reference: ESL Chapter 18 - High-Dimensional Problems
# ==============================================================================

"""
    SureIndependenceScreening

Sure Independence Screening (Fan & Lv, 2008).

From ESL Section 18.4: When p >> n, first screen variables by
their marginal correlation with response, then apply regularized
regression on the screened set.

# Algorithm
1. Compute marginal correlations |corr(xⱼ, y)|
2. Select top d variables (typically d = n/log(n))
3. Apply LASSO or other method to selected variables
"""
mutable struct SureIndependenceScreening
    d::Union{Int, Nothing}
    method::Symbol  # :lasso, :ridge, :scad

    selected_features::Vector{Int}
    marginal_correlations::Vector{Float64}
    final_model::Any
    fitted::Bool

    function SureIndependenceScreening(; d::Union{Int, Nothing}=nothing,
                                        method::Symbol=:lasso)
        new(d, method, Int[], Float64[], nothing, false)
    end
end

function fit!(model::SureIndependenceScreening, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Compute marginal correlations
    model.marginal_correlations = zeros(p)
    y_centered = y_f .- mean(y_f)
    y_sd = std(y_f)

    for j in 1:p
        x_centered = X_f[:, j] .- mean(X_f[:, j])
        x_sd = std(X_f[:, j])
        if x_sd > 0 && y_sd > 0
            model.marginal_correlations[j] = abs(dot(x_centered, y_centered) / (n * x_sd * y_sd))
        end
    end

    # Select top d features
    if model.d === nothing
        d = floor(Int, n / log(n))
    else
        d = model.d
    end
    d = min(d, p)

    sorted_idx = sortperm(model.marginal_correlations, rev=true)
    model.selected_features = sorted_idx[1:d]

    # Fit model on selected features
    X_selected = X_f[:, model.selected_features]

    if model.method == :lasso
        # Coordinate descent LASSO
        β, λ = _lasso_cv(X_selected, y_f; rng=rng)
        model.final_model = (β=β, λ=λ, type=:lasso)
    elseif model.method == :ridge
        β = _ridge_fit(X_selected, y_f)
        model.final_model = (β=β, type=:ridge)
    else
        throw(ArgumentError("Unknown method: $(model.method)"))
    end

    model.fitted = true
    return model
end

function _lasso_cv(X::Matrix{Float64}, y::Vector{Float64};
                  rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)

    # Standardize
    X_mean = mean(X, dims=1)
    X_std = std(X, dims=1) .+ 1e-8
    X_scaled = (X .- X_mean) ./ X_std
    y_mean = mean(y)
    y_centered = y .- y_mean

    # Lambda path
    λ_max = maximum(abs.(X_scaled' * y_centered)) / n
    lambdas = λ_max .* (0.01 .^ range(0, 1, length=50))

    # CV
    cv_errors = zeros(length(lambdas))
    folds = partition_indices(n, 5; rng=rng)

    for (i, λ) in enumerate(lambdas)
        fold_errors = Float64[]
        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:5 if j != fold]...)
            β = _lasso_fit(X_scaled[train_idx, :], y_centered[train_idx], λ)
            ŷ = X_scaled[test_idx, :] * β
            push!(fold_errors, mean((y_centered[test_idx] .- ŷ).^2))
        end
        cv_errors[i] = mean(fold_errors)
    end

    best_λ = lambdas[argmin(cv_errors)]
    β_scaled = _lasso_fit(X_scaled, y_centered, best_λ)

    # Unscale
    β = β_scaled ./ vec(X_std)
    intercept = y_mean - dot(vec(X_mean), β)

    return vcat([intercept], β), best_λ
end

function _lasso_fit(X::Matrix{Float64}, y::Vector{Float64}, λ::Float64;
                   max_iter::Int=1000, tol::Float64=1e-6)
    n, p = size(X)
    β = zeros(p)

    for iter in 1:max_iter
        β_old = copy(β)

        for j in 1:p
            r = y .- X * β .+ X[:, j] * β[j]
            ρ = dot(X[:, j], r) / n
            z = sum(X[:, j].^2) / n

            # Soft threshold
            if ρ > λ
                β[j] = (ρ - λ) / z
            elseif ρ < -λ
                β[j] = (ρ + λ) / z
            else
                β[j] = 0.0
            end
        end

        if maximum(abs.(β .- β_old)) < tol
            break
        end
    end

    return β
end

function _ridge_fit(X::Matrix{Float64}, y::Vector{Float64}; λ::Float64=1.0)
    n, p = size(X)
    X_aug = hcat(ones(n), X)
    return (X_aug' * X_aug + λ * I(p + 1)) \ (X_aug' * y)
end

function predict(model::SureIndependenceScreening, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    X_selected = X_f[:, model.selected_features]
    n = size(X_f, 1)

    β = model.final_model.β
    X_aug = hcat(ones(n), X_selected)
    return X_aug * β
end

"""
    IterativeSIS

Iterative Sure Independence Screening.

Repeats SIS after removing effects of selected variables to
pick up additional important predictors.
"""
mutable struct IterativeSIS
    d_per_iter::Int
    max_iter::Int
    final_method::Symbol

    selected_features::Vector{Int}
    iteration_selections::Vector{Vector{Int}}
    final_model::Any
    fitted::Bool

    function IterativeSIS(; d_per_iter::Int=10, max_iter::Int=10,
                          final_method::Symbol=:lasso)
        new(d_per_iter, max_iter, final_method, Int[], Vector{Int}[], nothing, false)
    end
end

function fit!(model::IterativeSIS, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    model.iteration_selections = Vector{Int}[]
    remaining_features = collect(1:p)
    model.selected_features = Int[]
    current_residual = y_f .- mean(y_f)

    for iter in 1:model.max_iter
        if isempty(remaining_features)
            break
        end

        # Compute correlations with residual
        correlations = zeros(length(remaining_features))
        for (i, j) in enumerate(remaining_features)
            x_centered = X_f[:, j] .- mean(X_f[:, j])
            x_sd = std(X_f[:, j])
            if x_sd > 0
                correlations[i] = abs(dot(x_centered, current_residual) / (n * x_sd))
            end
        end

        # Select top features
        d = min(model.d_per_iter, length(remaining_features))
        sorted_idx = sortperm(correlations, rev=true)[1:d]
        selected = remaining_features[sorted_idx]

        push!(model.iteration_selections, selected)
        append!(model.selected_features, selected)
        remaining_features = setdiff(remaining_features, selected)

        # Update residual by regressing on selected features
        X_selected = X_f[:, model.selected_features]
        β = X_selected \ y_f
        current_residual = y_f .- X_selected * β

        # Stop if residual is small
        if std(current_residual) < std(y_f) * 0.01
            break
        end
    end

    # Final model on all selected features
    X_final = X_f[:, model.selected_features]
    if model.final_method == :lasso
        β, λ = _lasso_cv(X_final, y_f; rng=rng)
        model.final_model = (β=β, λ=λ)
    else
        β = _ridge_fit(X_final, y_f)
        model.final_model = (β=β,)
    end

    model.fitted = true
    return model
end

function predict(model::IterativeSIS, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    X_selected = X_f[:, model.selected_features]
    n = size(X_f, 1)

    β = model.final_model.β
    X_aug = hcat(ones(n), X_selected)
    return X_aug * β
end

"""
    SCAD

Smoothly Clipped Absolute Deviation penalty (Fan & Li, 2001).

SCAD has nearly unbiased estimates for large coefficients while
maintaining sparsity for small ones.

Penalty: p'_λ(|β|) = λ for |β| ≤ λ
                   = (aλ - |β|)/(a-1) for λ < |β| ≤ aλ
                   = 0 for |β| > aλ

where a = 3.7 (typically).
"""
mutable struct SCADRegression <: RegressionModel{Float64}
    λ::Float64
    a::Float64
    max_iter::Int
    tol::Float64

    β::Vector{Float64}
    intercept::Float64
    fitted::Bool

    function SCADRegression(; λ::Float64=0.1, a::Float64=3.7,
                           max_iter::Int=1000, tol::Float64=1e-6)
        a > 2 || throw(ArgumentError("a must be > 2"))
        new(λ, a, max_iter, tol, Float64[], 0.0, false)
    end
end

function fit!(model::SCADRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Standardize
    X_mean = mean(X_f, dims=1)
    X_std = std(X_f, dims=1) .+ 1e-8
    X_scaled = (X_f .- X_mean) ./ X_std
    y_mean = mean(y_f)
    y_centered = y_f .- y_mean

    # Local quadratic approximation (LQA)
    β = zeros(p)

    for iter in 1:model.max_iter
        β_old = copy(β)

        # Compute penalty derivatives
        w = zeros(p)
        for j in 1:p
            abs_β = abs(β[j])
            if abs_β <= model.λ
                w[j] = model.λ
            elseif abs_β <= model.a * model.λ
                w[j] = (model.a * model.λ - abs_β) / (model.a - 1)
            else
                w[j] = 0.0
            end
        end

        # Weighted LASSO update
        for j in 1:p
            r = y_centered .- X_scaled * β .+ X_scaled[:, j] * β[j]
            ρ = dot(X_scaled[:, j], r) / n
            z = sum(X_scaled[:, j].^2) / n

            λ_j = w[j] / max(abs(β[j]), 1e-10)
            λ_eff = min(model.λ, λ_j)

            if ρ > λ_eff
                β[j] = (ρ - λ_eff) / z
            elseif ρ < -λ_eff
                β[j] = (ρ + λ_eff) / z
            else
                β[j] = 0.0
            end
        end

        if maximum(abs.(β .- β_old)) < model.tol
            break
        end
    end

    # Unscale
    model.β = β ./ vec(X_std)
    model.intercept = y_mean - dot(vec(X_mean), model.β)

    model.fitted = true
    return model
end

function predict(model::SCADRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return X_new * model.β .+ model.intercept
end

"""
    MCPRegression

Minimax Concave Penalty (Zhang, 2010).

Another nearly unbiased penalty for high-dimensional regression.
"""
mutable struct MCPRegression <: RegressionModel{Float64}
    λ::Float64
    γ::Float64  # Concavity parameter
    max_iter::Int
    tol::Float64

    β::Vector{Float64}
    intercept::Float64
    fitted::Bool

    function MCPRegression(; λ::Float64=0.1, γ::Float64=3.0,
                          max_iter::Int=1000, tol::Float64=1e-6)
        γ > 1 || throw(ArgumentError("γ must be > 1"))
        new(λ, γ, max_iter, tol, Float64[], 0.0, false)
    end
end

function fit!(model::MCPRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Standardize
    X_mean = mean(X_f, dims=1)
    X_std = std(X_f, dims=1) .+ 1e-8
    X_scaled = (X_f .- X_mean) ./ X_std
    y_mean = mean(y_f)
    y_centered = y_f .- y_mean

    β = zeros(p)

    for iter in 1:model.max_iter
        β_old = copy(β)

        for j in 1:p
            r = y_centered .- X_scaled * β .+ X_scaled[:, j] * β[j]
            ρ = dot(X_scaled[:, j], r) / n
            z = sum(X_scaled[:, j].^2) / n

            # MCP thresholding
            if abs(ρ) <= model.γ * model.λ * z
                # Soft threshold region
                if ρ > model.λ
                    β[j] = model.γ * (ρ - model.λ) / (model.γ * z - 1)
                elseif ρ < -model.λ
                    β[j] = model.γ * (ρ + model.λ) / (model.γ * z - 1)
                else
                    β[j] = 0.0
                end
            else
                # Unpenalized region
                β[j] = ρ / z
            end
        end

        if maximum(abs.(β .- β_old)) < model.tol
            break
        end
    end

    model.β = β ./ vec(X_std)
    model.intercept = y_mean - dot(vec(X_mean), model.β)

    model.fitted = true
    return model
end

function predict(model::MCPRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return X_new * model.β .+ model.intercept
end

"""
    DantzigSelector

Dantzig Selector (Candes & Tao, 2007).

Alternative to LASSO that constrains correlation rather than L1.

minimize ||β||₁
subject to ||X'(y - Xβ)||_∞ ≤ λ
"""
mutable struct DantzigSelector <: RegressionModel{Float64}
    λ::Float64
    max_iter::Int
    tol::Float64

    β::Vector{Float64}
    intercept::Float64
    fitted::Bool

    function DantzigSelector(; λ::Float64=0.1, max_iter::Int=1000,
                             tol::Float64=1e-6)
        new(λ, max_iter, tol, Float64[], 0.0, false)
    end
end

function fit!(model::DantzigSelector, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Standardize
    X_mean = mean(X_f, dims=1)
    X_std = std(X_f, dims=1) .+ 1e-8
    X_scaled = (X_f .- X_mean) ./ X_std
    y_mean = mean(y_f)
    y_centered = y_f .- y_mean

    # Solve via iterative method (simplified)
    β = zeros(p)
    step = 0.1 / n

    for iter in 1:model.max_iter
        β_old = copy(β)
        residual = y_centered .- X_scaled * β
        gradient = -X_scaled' * residual

        # Subgradient step
        for j in 1:p
            if abs(gradient[j]) > model.λ
                β[j] -= step * sign(gradient[j])
            end
        end

        # Soft threshold to enforce L1 constraint implicitly
        for j in 1:p
            if abs(β[j]) < step
                β[j] = 0.0
            end
        end

        if maximum(abs.(β .- β_old)) < model.tol
            break
        end
    end

    model.β = β ./ vec(X_std)
    model.intercept = y_mean - dot(vec(X_mean), model.β)

    model.fitted = true
    return model
end

function predict(model::DantzigSelector, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return X_new * model.β .+ model.intercept
end

is_fitted(model::SureIndependenceScreening) = model.fitted
is_fitted(model::IterativeSIS) = model.fitted
is_fitted(model::SCADRegression) = model.fitted
is_fitted(model::MCPRegression) = model.fitted
is_fitted(model::DantzigSelector) = model.fitted

export SureIndependenceScreening, IterativeSIS
export SCADRegression, MCPRegression, DantzigSelector
