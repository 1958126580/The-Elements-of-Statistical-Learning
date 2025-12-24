# ==============================================================================
# Subset Selection Methods (ESL Section 3.3)
# ==============================================================================
#
# This file implements subset selection methods for choosing which predictors
# to include in a linear model.
#
# Reference: ESL Section 3.3 - Subset Selection
# ==============================================================================

"""
    BestSubsetSelection <: RegressionModel{Float64}

Best subset selection exhaustively searches all possible subsets.

From ESL Section 3.3.1: For each subset size k, find the subset that
gives smallest RSS. Then select among these using CV, AIC, BIC, etc.

Computationally feasible only for small p (≤ 20-30) due to 2^p subsets.

# Fields
- `max_size::Int`: Maximum subset size to consider
- `criterion::Symbol`: Selection criterion (:cv, :aic, :bic, :cp)
- `best_subset::Vector{Int}`: Indices of selected features
- `β::Vector{Float64}`: Coefficients for selected features
- `β₀::Float64`: Intercept
"""
mutable struct BestSubsetSelection <: RegressionModel{Float64}
    max_size::Union{Int, Nothing}
    criterion::Symbol
    best_subset::Vector{Int}
    β::Vector{Float64}
    β_full::Vector{Float64}
    β₀::Float64
    fitted::Bool

    # Path of best models at each size
    subsets_by_size::Dict{Int, Vector{Int}}
    rss_by_size::Dict{Int, Float64}

    n_samples::Int
    n_features::Int

    function BestSubsetSelection(; max_size::Union{Int, Nothing}=nothing,
                                criterion::Symbol=:bic)
        criterion in (:cv, :aic, :bic, :cp) ||
            throw(ArgumentError("Unknown criterion: $criterion"))
        new(max_size, criterion, Int[], Float64[], Float64[], 0.0, false,
            Dict{Int, Vector{Int}}(), Dict{Int, Float64}(), 0, 0)
    end
end

"""
    fit!(model::BestSubsetSelection, X::AbstractMatrix, y::AbstractVector)

Find best subset using exhaustive search.

Warning: Exponential in p. Only use for p ≤ 20.
"""
function fit!(model::BestSubsetSelection, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_f = Float64.(y)

    max_k = model.max_size === nothing ? p : min(model.max_size, p)

    if p > 20
        @warn "Best subset with p=$p is computationally expensive"
    end

    # Find best subset at each size k
    model.subsets_by_size = Dict{Int, Vector{Int}}()
    model.rss_by_size = Dict{Int, Float64}()

    # Size 0: just intercept
    model.subsets_by_size[0] = Int[]
    model.rss_by_size[0] = sum((y_f .- mean(y_f)).^2)

    for k in 1:max_k
        best_rss = Inf
        best_subset = Int[]

        # Iterate over all subsets of size k
        for subset in combinations(1:p, k)
            X_sub = hcat(ones(n), X_f[:, subset])
            Q, R = qr(X_sub)
            β_sub = R \ (Matrix(Q)' * y_f)
            ŷ = X_sub * β_sub
            rss = sum((y_f .- ŷ).^2)

            if rss < best_rss
                best_rss = rss
                best_subset = collect(subset)
            end
        end

        model.subsets_by_size[k] = best_subset
        model.rss_by_size[k] = best_rss
    end

    # Select optimal size using criterion
    σ̂² = model.rss_by_size[max_k] / (n - max_k - 1)

    criterion_values = Dict{Int, Float64}()
    for k in 0:max_k
        rss = model.rss_by_size[k]
        if model.criterion == :aic
            criterion_values[k] = n * log(rss / n) + 2 * (k + 1)
        elseif model.criterion == :bic
            criterion_values[k] = n * log(rss / n) + log(n) * (k + 1)
        elseif model.criterion == :cp
            # Mallow's Cp
            criterion_values[k] = rss / σ̂² + 2 * (k + 1) - n
        else  # CV - approximate using GCV
            criterion_values[k] = rss / (n * (1 - (k + 1) / n)^2)
        end
    end

    best_k = argmin(k -> criterion_values[k], 0:max_k)
    model.best_subset = model.subsets_by_size[best_k]

    # Fit final model on best subset
    if isempty(model.best_subset)
        model.β = Float64[]
        model.β₀ = mean(y_f)
    else
        X_best = hcat(ones(n), X_f[:, model.best_subset])
        Q, R = qr(X_best)
        β_all = R \ (Matrix(Q)' * y_f)
        model.β₀ = β_all[1]
        model.β = β_all[2:end]
    end

    # Full coefficient vector (zeros for unselected)
    model.β_full = zeros(p)
    for (i, j) in enumerate(model.best_subset)
        model.β_full[j] = model.β[i]
    end

    model.fitted = true
    return model
end

function predict(model::BestSubsetSelection, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    if isempty(model.best_subset)
        return fill(model.β₀, size(X, 1))
    else
        return X[:, model.best_subset] * model.β .+ model.β₀
    end
end

"""
    ForwardStepwise <: RegressionModel{Float64}

Forward stepwise selection - greedy algorithm adding one variable at a time.

From ESL Section 3.3.2: Start with intercept only. At each step, add
the variable that most improves the fit. Much more computationally
efficient than best subset (O(p²) vs O(2^p)).

# Algorithm
1. Start with M₀ = intercept only
2. For k = 0, ..., p-1:
   - Add variable that gives largest reduction in RSS
3. Select among M₀, ..., Mₚ using CV or information criterion
"""
mutable struct ForwardStepwise <: RegressionModel{Float64}
    criterion::Symbol
    best_subset::Vector{Int}
    β::Vector{Float64}
    β_full::Vector{Float64}
    β₀::Float64
    fitted::Bool
    entry_order::Vector{Int}

    n_samples::Int
    n_features::Int

    function ForwardStepwise(; criterion::Symbol=:bic)
        new(criterion, Int[], Float64[], Float64[], 0.0, false, Int[], 0, 0)
    end
end

function fit!(model::ForwardStepwise, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_f = Float64.(y)

    selected = Int[]
    remaining = Set(1:p)
    model.entry_order = Int[]

    rss_by_size = Dict{Int, Float64}()
    subsets_by_size = Dict{Int, Vector{Int}}()

    # Size 0
    rss_by_size[0] = sum((y_f .- mean(y_f)).^2)
    subsets_by_size[0] = Int[]

    for k in 1:p
        best_rss = Inf
        best_var = 0

        for j in remaining
            candidate = vcat(selected, j)
            X_sub = hcat(ones(n), X_f[:, candidate])
            Q, R = qr(X_sub)
            β_sub = R \ (Matrix(Q)' * y_f)
            ŷ = X_sub * β_sub
            rss = sum((y_f .- ŷ).^2)

            if rss < best_rss
                best_rss = rss
                best_var = j
            end
        end

        push!(selected, best_var)
        delete!(remaining, best_var)
        push!(model.entry_order, best_var)

        rss_by_size[k] = best_rss
        subsets_by_size[k] = copy(selected)
    end

    # Select optimal size
    σ̂² = rss_by_size[p] / (n - p - 1)
    criterion_values = Dict{Int, Float64}()

    for k in 0:p
        rss = rss_by_size[k]
        if model.criterion == :aic
            criterion_values[k] = n * log(rss / n) + 2 * (k + 1)
        elseif model.criterion == :bic
            criterion_values[k] = n * log(rss / n) + log(n) * (k + 1)
        else
            criterion_values[k] = rss / (n * (1 - (k + 1) / n)^2)
        end
    end

    best_k = argmin(k -> criterion_values[k], 0:p)
    model.best_subset = subsets_by_size[best_k]

    # Fit final model
    if isempty(model.best_subset)
        model.β = Float64[]
        model.β₀ = mean(y_f)
    else
        X_best = hcat(ones(n), X_f[:, model.best_subset])
        Q, R = qr(X_best)
        β_all = R \ (Matrix(Q)' * y_f)
        model.β₀ = β_all[1]
        model.β = β_all[2:end]
    end

    model.β_full = zeros(p)
    for (i, j) in enumerate(model.best_subset)
        model.β_full[j] = model.β[i]
    end

    model.fitted = true
    return model
end

function predict(model::ForwardStepwise, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    if isempty(model.best_subset)
        return fill(model.β₀, size(X, 1))
    end
    return X[:, model.best_subset] * model.β .+ model.β₀
end

"""
    BackwardStepwise <: RegressionModel{Float64}

Backward stepwise selection - start with full model and remove variables.

From ESL Section 3.3.2: Start with all variables. At each step, remove
the variable that least degrades the fit.

Requires n > p (can fit full model first).
"""
mutable struct BackwardStepwise <: RegressionModel{Float64}
    criterion::Symbol
    best_subset::Vector{Int}
    β::Vector{Float64}
    β_full::Vector{Float64}
    β₀::Float64
    fitted::Bool
    removal_order::Vector{Int}

    n_samples::Int
    n_features::Int

    function BackwardStepwise(; criterion::Symbol=:bic)
        new(criterion, Int[], Float64[], Float64[], 0.0, false, Int[], 0, 0)
    end
end

function fit!(model::BackwardStepwise, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    n > p || throw(ArgumentError("BackwardStepwise requires n > p"))

    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_f = Float64.(y)

    selected = collect(1:p)
    model.removal_order = Int[]

    rss_by_size = Dict{Int, Float64}()
    subsets_by_size = Dict{Int, Vector{Int}}()

    # Full model
    X_full = hcat(ones(n), X_f)
    Q, R = qr(X_full)
    β_full = R \ (Matrix(Q)' * y_f)
    rss_by_size[p] = sum((y_f .- X_full * β_full).^2)
    subsets_by_size[p] = copy(selected)

    for k in (p-1):-1:0
        best_rss = Inf
        best_remove = 0

        for (idx, j) in enumerate(selected)
            candidate = [selected[i] for i in 1:length(selected) if i != idx]

            if isempty(candidate)
                rss = sum((y_f .- mean(y_f)).^2)
            else
                X_sub = hcat(ones(n), X_f[:, candidate])
                Q, R = qr(X_sub)
                β_sub = R \ (Matrix(Q)' * y_f)
                rss = sum((y_f .- X_sub * β_sub).^2)
            end

            if rss < best_rss
                best_rss = rss
                best_remove = j
            end
        end

        filter!(x -> x != best_remove, selected)
        push!(model.removal_order, best_remove)

        rss_by_size[k] = best_rss
        subsets_by_size[k] = copy(selected)
    end

    # Select optimal size
    σ̂² = rss_by_size[p] / (n - p - 1)
    criterion_values = Dict{Int, Float64}()

    for k in 0:p
        rss = rss_by_size[k]
        if model.criterion == :bic
            criterion_values[k] = n * log(rss / n) + log(n) * (k + 1)
        else
            criterion_values[k] = n * log(rss / n) + 2 * (k + 1)
        end
    end

    best_k = argmin(k -> criterion_values[k], 0:p)
    model.best_subset = subsets_by_size[best_k]

    # Fit final model
    if isempty(model.best_subset)
        model.β = Float64[]
        model.β₀ = mean(y_f)
    else
        X_best = hcat(ones(n), X_f[:, model.best_subset])
        Q, R = qr(X_best)
        β_all = R \ (Matrix(Q)' * y_f)
        model.β₀ = β_all[1]
        model.β = β_all[2:end]
    end

    model.β_full = zeros(p)
    for (i, j) in enumerate(model.best_subset)
        model.β_full[j] = model.β[i]
    end

    model.fitted = true
    return model
end

function predict(model::BackwardStepwise, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    if isempty(model.best_subset)
        return fill(model.β₀, size(X, 1))
    end
    return X[:, model.best_subset] * model.β .+ model.β₀
end

# Accessor functions for all subset selection methods
coef(model::BestSubsetSelection) = model.β_full
coef(model::ForwardStepwise) = model.β_full
coef(model::BackwardStepwise) = model.β_full

intercept(model::BestSubsetSelection) = model.β₀
intercept(model::ForwardStepwise) = model.β₀
intercept(model::BackwardStepwise) = model.β₀

is_fitted(model::BestSubsetSelection) = model.fitted
is_fitted(model::ForwardStepwise) = model.fitted
is_fitted(model::BackwardStepwise) = model.fitted
