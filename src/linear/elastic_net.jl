# ==============================================================================
# Elastic Net Regression (ESL Section 3.4.3)
# ==============================================================================
#
# Elastic Net combines L1 and L2 penalties, providing a compromise between
# ridge regression and LASSO that handles correlated predictors better.
#
# Reference: ESL Section 3.4.3 - Discussion: Subset Selection, Ridge, and Lasso
# ==============================================================================

"""
    ElasticNet <: RegressionModel{Float64}

Elastic Net regression with combined L1 and L2 regularization.

From Zou & Hastie (2005): The elastic net criterion is:

    L(β) = 1/(2n)∑(yᵢ - β₀ - ∑xᵢⱼβⱼ)² + λ[α∑|βⱼ| + (1-α)/2∑βⱼ²]

where:
- λ controls overall regularization strength
- α ∈ [0, 1] controls the mix between L1 (α=1, LASSO) and L2 (α=0, ridge)

# Properties
- α = 1: Equivalent to LASSO
- α = 0: Equivalent to ridge regression (scaled by 2)
- 0 < α < 1: Compromise with desirable properties
  - Performs variable selection like LASSO
  - Groups correlated variables (doesn't arbitrarily select one)
  - More stable than LASSO when p > n

# Fields
- `λ::Float64`: Total regularization strength
- `α::Float64`: L1 ratio (1 = LASSO, 0 = Ridge)
- `β::Vector{Float64}`: Coefficients
- `β₀::Float64`: Intercept

# Example
```julia
model = ElasticNet(λ=1.0, α=0.5)
fit!(model, X, y)
```
"""
mutable struct ElasticNet <: RegressionModel{Float64}
    λ::Float64
    α::Float64
    β::Vector{Float64}
    β₀::Float64
    fitted::Bool
    standardize::Bool
    fit_intercept::Bool

    # Algorithm parameters
    max_iter::Int
    tol::Float64

    # Stored for prediction
    X_mean::Vector{Float64}
    X_std::Vector{Float64}
    y_mean::Float64

    # Diagnostics
    active_set::Vector{Int}
    n_iter::Int
    converged::Bool

    n_samples::Int
    n_features::Int

    function ElasticNet(; λ::Real=1.0, α::Real=0.5, standardize::Bool=true,
                       fit_intercept::Bool=true, max_iter::Int=1000,
                       tol::Float64=1e-6)
        λ ≥ 0 || throw(ArgumentError("λ must be non-negative"))
        0 ≤ α ≤ 1 || throw(ArgumentError("α must be in [0, 1]"))

        new(Float64(λ), Float64(α), Float64[], 0.0, false, standardize,
            fit_intercept, max_iter, tol, Float64[], Float64[], 0.0,
            Int[], 0, false, 0, 0)
    end
end

"""
    fit!(model::ElasticNet, X::AbstractMatrix, y::AbstractVector)

Fit Elastic Net using coordinate descent.

# Algorithm
The coordinate update for elastic net is:

    β̃ⱼ = ∑ᵢxᵢⱼ(yᵢ - ỹᵢ^(j)) / (∑ᵢxᵢⱼ² + λ(1-α))
    β̂ⱼ = soft_threshold(β̃ⱼ, λα/(∑ᵢxᵢⱼ² + λ(1-α)))

The L2 part adds λ(1-α) to the denominator (shrinkage), and the
L1 part provides the soft-thresholding (sparsity).
"""
function fit!(model::ElasticNet, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_f = Float64.(y)

    # Center and standardize
    model.y_mean = mean(y_f)
    y_centered = y_f .- model.y_mean

    model.X_mean = vec(mean(X_f, dims=1))

    if model.standardize
        model.X_std = vec(std(X_f, dims=1))
        model.X_std[model.X_std .== 0] .= 1.0
        X_scaled = (X_f .- model.X_mean') ./ model.X_std'
    else
        model.X_std = ones(p)
        X_scaled = X_f .- model.X_mean'
    end

    # Initialize
    β = zeros(p)

    # Precompute quantities
    X_col_sq = vec(sum(X_scaled.^2, dims=1))

    # L2 penalty addition to denominator
    l2_factor = model.λ * (1 - model.α) * n

    # L1 threshold
    l1_threshold = model.λ * model.α * n

    # Residual
    r = y_centered .- X_scaled * β

    # Coordinate descent
    model.converged = false
    for iter in 1:model.max_iter
        β_old = copy(β)
        max_update = 0.0

        for j in 1:p
            if X_col_sq[j] == 0
                continue
            end

            # Add back contribution of βⱼ
            r .+= X_scaled[:, j] .* β[j]

            # Compute update
            ρ = dot(X_scaled[:, j], r)

            # Elastic net update with soft thresholding
            denominator = X_col_sq[j] + l2_factor
            β[j] = soft_threshold(ρ, l1_threshold) / denominator

            # Update residual
            r .-= X_scaled[:, j] .* β[j]

            max_update = max(max_update, abs(β[j] - β_old[j]))
        end

        if max_update < model.tol
            model.converged = true
            model.n_iter = iter
            break
        end

        model.n_iter = iter
    end

    # Unscale coefficients
    if model.standardize
        model.β = β ./ model.X_std
    else
        model.β = β
    end

    # Compute intercept
    if model.fit_intercept
        model.β₀ = model.y_mean - dot(model.X_mean, model.β)
    else
        model.β₀ = 0.0
    end

    model.active_set = findall(!=(0), model.β)
    model.fitted = true
    return model
end

function predict(model::ElasticNet, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))
    return X * model.β .+ model.β₀
end

"""
    cv_elastic_net(X::AbstractMatrix, y::AbstractVector;
                  alphas=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                  n_lambdas=50, k=10, rng=Random.GLOBAL_RNG)

Cross-validate over both λ and α for elastic net.

# Returns
- Optimal (λ, α) pair and CV errors
"""
function cv_elastic_net(X::AbstractMatrix, y::AbstractVector;
                       alphas=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                       n_lambdas::Int=50, k::Int=10,
                       rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    best_α = 0.5
    best_λ = 1.0
    best_error = Inf

    results = Dict{Tuple{Float64, Float64}, Float64}()

    for α in alphas
        # Compute λ_max for this α
        X_c = X .- mean(X, dims=1)
        y_c = y .- mean(y)
        X_s = X_c ./ std(X_c, dims=1)
        λ_max = maximum(abs.(X_s' * y_c)) / (n * max(α, 0.001))

        lambdas = exp.(range(log(λ_max), log(λ_max * 1e-4), length=n_lambdas))

        for λ in lambdas
            cv_error = 0.0

            for (fold, test_idx) in enumerate(folds)
                train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

                model = ElasticNet(λ=λ, α=α)
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ = predict(model, X[test_idx, :])
                cv_error += mean((y[test_idx] .- ŷ).^2)
            end

            cv_error /= k
            results[(α, λ)] = cv_error

            if cv_error < best_error
                best_error = cv_error
                best_α = α
                best_λ = λ
            end
        end
    end

    return (α=best_α, λ=best_λ, cv_error=best_error, all_results=results)
end

"""
    elastic_net_path(X::AbstractMatrix, y::AbstractVector;
                    α=0.5, n_lambdas=100)

Compute the elastic net coefficient path for fixed α.
"""
function elastic_net_path(X::AbstractMatrix, y::AbstractVector;
                         α::Float64=0.5, n_lambdas::Int=100)
    n, p = size(X)

    # λ_max
    X_c = X .- mean(X, dims=1)
    y_c = y .- mean(y)
    X_s = X_c ./ std(X_c, dims=1)
    λ_max = maximum(abs.(X_s' * y_c)) / (n * max(α, 0.001))

    lambdas = exp.(range(log(λ_max), log(λ_max * 1e-4), length=n_lambdas))

    coefficients = zeros(n_lambdas, p)
    n_nonzero = zeros(Int, n_lambdas)

    for (i, λ) in enumerate(lambdas)
        model = ElasticNet(λ=λ, α=α)
        fit!(model, X, y)
        coefficients[i, :] = model.β
        n_nonzero[i] = length(model.active_set)
    end

    return (lambdas=lambdas, coefficients=coefficients, n_nonzero=n_nonzero, α=α)
end

# Accessor functions
coef(model::ElasticNet) = model.β
intercept(model::ElasticNet) = model.β₀
is_fitted(model::ElasticNet) = model.fitted
n_features(model::ElasticNet) = model.n_features

function Base.show(io::IO, model::ElasticNet)
    if model.fitted
        nz = length(model.active_set)
        print(io, "ElasticNet(λ=$(model.λ), α=$(model.α), nonzero=$nz)")
    else
        print(io, "ElasticNet(λ=$(model.λ), α=$(model.α), not fitted)")
    end
end
