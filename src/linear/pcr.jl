# ==============================================================================
# Principal Components Regression (ESL Section 3.5.1)
# ==============================================================================
#
# PCR uses derived input directions (principal components) rather than the
# original features, providing shrinkage in a data-adaptive way.
#
# Reference: ESL Section 3.5.1 - Principal Components Regression
# ==============================================================================

"""
    PCR <: RegressionModel{Float64}

Principal Components Regression.

From ESL Section 3.5.1: PCR forms the M principal components Zₘ = Xvₘ
and then regresses y on these components:

    ŷ = ∑ₘ θ̂ₘZₘ

where θ̂ₘ is the OLS coefficient of y on Zₘ.

Since the Zₘ are orthogonal, θ̂ₘ = ⟨Zₘ, y⟩ / ⟨Zₘ, Zₘ⟩.

# Properties
- Shrinkage: Components with small variance (small dₘ²) are discarded
- Unsupervised feature extraction: Components chosen without using y
- M = p gives OLS; M < p gives shrinkage
- Often select M by cross-validation

# Fields
- `n_components::Int`: Number of principal components to use
- `β::Vector{Float64}`: Coefficients in original space
- `β₀::Float64`: Intercept
- `components::Matrix{Float64}`: Principal component loadings
- `explained_variance::Vector{Float64}`: Variance explained by each PC
"""
mutable struct PCR <: RegressionModel{Float64}
    n_components::Int
    β::Vector{Float64}
    β₀::Float64
    fitted::Bool

    # PCA results
    components::Matrix{Float64}  # p × M
    singular_values::Vector{Float64}
    explained_variance::Vector{Float64}
    explained_variance_ratio::Vector{Float64}

    # For transformation
    X_mean::Vector{Float64}
    y_mean::Float64

    n_samples::Int
    n_features::Int

    function PCR(; n_components::Int=1)
        n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1"))
        new(n_components, Float64[], 0.0, false,
            Matrix{Float64}(undef, 0, 0), Float64[], Float64[], Float64[],
            Float64[], 0.0, 0, 0)
    end
end

"""
    fit!(model::PCR, X::AbstractMatrix, y::AbstractVector)

Fit PCR model.

# Algorithm
1. Center X and y
2. Compute SVD of X: X = UDV'
3. Take first M columns of V (principal component loadings)
4. Project X onto these components: Z = XV
5. Regress y on Z (since Z columns are orthogonal, this is simple)
6. Convert coefficients back to original space: β = Vθ
"""
function fit!(model::PCR, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    M = min(model.n_components, p, n - 1)

    X_f = Float64.(X)
    y_f = Float64.(y)

    # Center data
    model.X_mean = vec(mean(X_f, dims=1))
    model.y_mean = mean(y_f)
    X_centered = X_f .- model.X_mean'
    y_centered = y_f .- model.y_mean

    # SVD of centered X
    U, S, V = svd(X_centered)

    # Store PCA results
    model.singular_values = S
    model.explained_variance = S.^2 ./ (n - 1)
    total_var = sum(model.explained_variance)
    model.explained_variance_ratio = model.explained_variance ./ total_var

    # Principal components (first M columns of V)
    model.components = V[:, 1:M]

    # Project onto principal components
    Z = X_centered * model.components  # n × M

    # Regress y on Z (orthogonal, so simple)
    # θₘ = ⟨Zₘ, y⟩ / ⟨Zₘ, Zₘ⟩ = (uₘ'y) × dₘ / dₘ²
    θ = zeros(M)
    for m in 1:M
        θ[m] = dot(Z[:, m], y_centered) / dot(Z[:, m], Z[:, m])
    end

    # Convert back to original space
    model.β = model.components * θ

    # Intercept
    model.β₀ = model.y_mean - dot(model.X_mean, model.β)

    model.fitted = true
    return model
end

function predict(model::PCR, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))
    return X * model.β .+ model.β₀
end

"""
    cv_pcr(X::AbstractMatrix, y::AbstractVector;
          max_components=nothing, k=10, rng=Random.GLOBAL_RNG)

Cross-validate to select number of principal components.
"""
function cv_pcr(X::AbstractMatrix, y::AbstractVector;
               max_components::Union{Int, Nothing}=nothing,
               k::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    M_max = max_components === nothing ? min(p, n - 1) : min(max_components, p, n - 1)

    folds = partition_indices(n, k; rng=rng)
    cv_errors = zeros(M_max)

    for M in 1:M_max
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = PCR(n_components=M)
            fit!(model, X[train_idx, :], y[train_idx])
            ŷ = predict(model, X[test_idx, :])
            push!(fold_errors, mean((y[test_idx] .- ŷ).^2))
        end

        cv_errors[M] = mean(fold_errors)
    end

    opt_M = argmin(cv_errors)
    return (n_components=opt_M, cv_errors=cv_errors)
end

# Accessor functions
coef(model::PCR) = model.β
intercept(model::PCR) = model.β₀
is_fitted(model::PCR) = model.fitted

function Base.show(io::IO, model::PCR)
    if model.fitted
        var_explained = sum(model.explained_variance_ratio[1:model.n_components])
        print(io, "PCR(M=$(model.n_components), var_explained=$(round(var_explained*100, digits=1))%)")
    else
        print(io, "PCR(M=$(model.n_components), not fitted)")
    end
end
