# ==============================================================================
# Partial Least Squares (ESL Section 3.5.2)
# ==============================================================================
#
# PLS finds directions that have high variance and high correlation with y,
# combining the goals of PCA and regression.
#
# Reference: ESL Section 3.5.2 - Partial Least Squares
# ==============================================================================

"""
    PLS <: RegressionModel{Float64}

Partial Least Squares regression.

From ESL Section 3.5.2: Like PCR, PLS uses derived directions instead
of the original features. However, PLS uses y in addition to X to
find the directions:

    φ̂ⱼ = ⟨xⱼ, y⟩

The first PLS direction z₁ = ∑ⱼ φ̂ⱼxⱼ has largest covariance with y
(among normalized linear combinations).

# Algorithm (NIPALS)
1. Standardize X, center y
2. For m = 1, ..., M:
   a. φₘ = X'y / ||X'y||
   b. zₘ = Xφₘ
   c. θₘ = ⟨zₘ, y⟩ / ⟨zₘ, zₘ⟩
   d. Orthogonalize X with respect to zₘ

# Properties
- Supervised dimension reduction (uses y)
- More aggressive than PCR in using few components
- Often slightly outperforms PCR
- Number of components M selected by cross-validation
"""
mutable struct PLS <: RegressionModel{Float64}
    n_components::Int
    β::Vector{Float64}
    β₀::Float64
    fitted::Bool

    # PLS components
    loadings::Matrix{Float64}      # W: p × M
    scores::Matrix{Float64}        # T: n × M
    weights::Vector{Float64}       # Regression weights θ

    # For transformation
    X_mean::Vector{Float64}
    X_std::Vector{Float64}
    y_mean::Float64

    n_samples::Int
    n_features::Int

    function PLS(; n_components::Int=2)
        n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1"))
        new(n_components, Float64[], 0.0, false,
            Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0),
            Float64[], Float64[], Float64[], 0.0, 0, 0)
    end
end

"""
    fit!(model::PLS, X::AbstractMatrix, y::AbstractVector)

Fit PLS using the NIPALS algorithm.
"""
function fit!(model::PLS, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    M = min(model.n_components, p, n)

    X_f = Float64.(X)
    y_f = Float64.(y)

    # Standardize X, center y
    model.X_mean = vec(mean(X_f, dims=1))
    model.X_std = vec(std(X_f, dims=1))
    model.X_std[model.X_std .== 0] .= 1.0
    model.y_mean = mean(y_f)

    X_scaled = (X_f .- model.X_mean') ./ model.X_std'
    y_centered = y_f .- model.y_mean

    # Initialize storage
    W = zeros(p, M)  # Loadings
    T = zeros(n, M)  # Scores
    P = zeros(p, M)  # X loadings for deflation
    θ = zeros(M)     # y regression coefficients

    X_current = copy(X_scaled)
    y_current = copy(y_centered)

    for m in 1:M
        # Direction weights: w = X'y (normalized)
        w = X_current' * y_current
        w_norm = norm(w)
        if w_norm < 1e-10
            # No more variance to explain
            M = m - 1
            break
        end
        w = w / w_norm
        W[:, m] = w

        # Scores: t = Xw
        t = X_current * w
        T[:, m] = t

        # Regression coefficient: θ = t'y / t't
        t_norm_sq = dot(t, t)
        θ[m] = dot(t, y_current) / t_norm_sq

        # X loadings for deflation: p = X't / t't
        p = X_current' * t / t_norm_sq
        P[:, m] = p

        # Deflate X (orthogonalize)
        X_current = X_current - t * p'

        # Deflate y
        y_current = y_current - θ[m] * t
    end

    # Trim to actual components used
    if M < model.n_components
        W = W[:, 1:M]
        T = T[:, 1:M]
        P = P[:, 1:M]
        θ = θ[1:M]
    end

    model.loadings = W
    model.scores = T
    model.weights = θ

    # Compute regression coefficients in original (standardized) space
    # β_scaled = W(P'W)⁻¹θ
    PtW = P' * W
    if M == 1
        β_scaled = W[:, 1] * θ[1] / PtW[1, 1]
    else
        β_scaled = W * (PtW \ θ)
    end

    # Unscale coefficients
    model.β = β_scaled ./ model.X_std

    # Intercept
    model.β₀ = model.y_mean - dot(model.X_mean, model.β)

    model.fitted = true
    return model
end

function predict(model::PLS, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))
    return X * model.β .+ model.β₀
end

"""
    transform(model::PLS, X::AbstractMatrix)

Project X onto the PLS components.
"""
function transform(model::PLS, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    X_scaled = (Float64.(X) .- model.X_mean') ./ model.X_std'
    return X_scaled * model.loadings
end

"""
    cv_pls(X::AbstractMatrix, y::AbstractVector;
          max_components=10, k=10, rng=Random.GLOBAL_RNG)

Cross-validate to select number of PLS components.
"""
function cv_pls(X::AbstractMatrix, y::AbstractVector;
               max_components::Int=10, k::Int=10,
               rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    M_max = min(max_components, p, n - 1)

    folds = partition_indices(n, k; rng=rng)
    cv_errors = zeros(M_max)

    for M in 1:M_max
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = PLS(n_components=M)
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
coef(model::PLS) = model.β
intercept(model::PLS) = model.β₀
is_fitted(model::PLS) = model.fitted

function Base.show(io::IO, model::PLS)
    if model.fitted
        print(io, "PLS(M=$(model.n_components))")
    else
        print(io, "PLS(M=$(model.n_components), not fitted)")
    end
end
