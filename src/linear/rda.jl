# ==============================================================================
# Regularized Discriminant Analysis (ESL Section 4.3.1)
# ==============================================================================
#
# RDA bridges between LDA and QDA by shrinking the separate class covariances
# towards a common covariance, providing a compromise for limited sample sizes.
#
# Reference: ESL Section 4.3.1 - Regularized Discriminant Analysis
# ==============================================================================

"""
    RegularizedDA <: ClassificationModel{Int}

Regularized Discriminant Analysis interpolating between LDA and QDA.

From ESL Section 4.3.1: RDA shrinks class covariances toward the pooled covariance:

    Σ̂ₖ(α) = αΣ̂ₖ + (1-α)Σ̂

where:
- α = 0 gives LDA (common covariance)
- α = 1 gives QDA (class-specific covariances)
- 0 < α < 1 provides a regularized compromise

An additional shrinkage toward a spherical covariance can be applied:

    Σ̂ₖ(α,γ) = (1-γ)Σ̂ₖ(α) + γσ²I

# Properties
- Combines benefits of LDA and QDA
- More robust than QDA when sample sizes are small
- Parameters α and γ can be selected via cross-validation

# Fields
- `α::Float64`: Shrinkage toward pooled covariance (0=LDA, 1=QDA)
- `γ::Float64`: Shrinkage toward spherical covariance
- `class_means::Matrix{Float64}`: Class centroids (p × K)
- `class_covariances::Vector{Matrix{Float64}}`: Regularized class covariances
- `pooled_cov::Matrix{Float64}`: Pooled covariance matrix
- `priors::Vector{Float64}`: Class prior probabilities
- `classes::Vector{Int}`: Unique class labels
"""
mutable struct RegularizedDA <: ClassificationModel{Int}
    α::Float64              # Shrinkage toward pooled (0=LDA, 1=QDA)
    γ::Float64              # Shrinkage toward spherical
    class_means::Matrix{Float64}
    class_covariances::Vector{Matrix{Float64}}
    pooled_cov::Matrix{Float64}
    priors::Vector{Float64}
    classes::Vector{Int}
    fitted::Bool
    n_samples::Int
    n_features::Int

    function RegularizedDA(; α::Real=0.5, γ::Real=0.0)
        0 ≤ α ≤ 1 || throw(ArgumentError("α must be in [0, 1]"))
        0 ≤ γ ≤ 1 || throw(ArgumentError("γ must be in [0, 1]"))
        new(Float64(α), Float64(γ), Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}[], Matrix{Float64}(undef, 0, 0),
            Float64[], Int[], false, 0, 0)
    end
end

"""
    fit!(model::RegularizedDA, X::AbstractMatrix, y::AbstractVector)

Fit Regularized Discriminant Analysis.

# Algorithm
1. Estimate class means μₖ and covariances Σₖ for each class
2. Compute pooled covariance Σ̂
3. Apply first regularization: Σ̂ₖ(α) = αΣ̂ₖ + (1-α)Σ̂
4. Apply second regularization: Σ̂ₖ(α,γ) = (1-γ)Σ̂ₖ(α) + γσ²I

The shrinkage targets provide numerical stability and can improve
classification accuracy when training samples per class are limited.
"""
function fit!(model::RegularizedDA, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    model.classes = sort(unique(y))
    K = length(model.classes)

    # Compute class statistics
    model.class_means = zeros(p, K)
    class_covs_raw = Vector{Matrix{Float64}}(undef, K)
    n_k = zeros(Int, K)

    for (k, c) in enumerate(model.classes)
        mask = y .== c
        n_k[k] = sum(mask)
        X_k = X_f[mask, :]
        model.class_means[:, k] = vec(mean(X_k, dims=1))

        if n_k[k] > 1
            X_centered = X_k .- model.class_means[:, k]'
            class_covs_raw[k] = (X_centered' * X_centered) / (n_k[k] - 1)
        else
            class_covs_raw[k] = zeros(p, p)
        end
    end

    # Pooled covariance (within-class)
    model.pooled_cov = zeros(p, p)
    for k in 1:K
        model.pooled_cov .+= (n_k[k] - 1) .* class_covs_raw[k]
    end
    model.pooled_cov ./= (n - K)

    # Apply regularization
    # First: interpolate between class-specific and pooled
    model.class_covariances = Vector{Matrix{Float64}}(undef, K)

    # Average variance for spherical target
    avg_variance = tr(model.pooled_cov) / p

    for k in 1:K
        # α-shrinkage: toward pooled covariance
        Σ_α = model.α .* class_covs_raw[k] .+ (1 - model.α) .* model.pooled_cov

        # γ-shrinkage: toward spherical
        model.class_covariances[k] = (1 - model.γ) .* Σ_α .+ model.γ .* avg_variance .* I(p)
    end

    # Prior probabilities
    model.priors = n_k ./ n

    model.fitted = true
    return model
end

"""
    predict_proba(model::RegularizedDA, X::AbstractMatrix)

Compute posterior class probabilities using regularized covariances.

Uses the discriminant function:
    δₖ(x) = -½log|Σₖ| - ½(x-μₖ)'Σₖ⁻¹(x-μₖ) + log πₖ
"""
function predict_proba(model::RegularizedDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    n = size(X, 1)
    K = length(model.classes)
    log_probs = zeros(n, K)

    for k in 1:K
        μ_k = model.class_means[:, k]
        Σ_k = model.class_covariances[k]

        # Add small regularization for numerical stability
        Σ_reg = Σ_k + 1e-10 * I(model.n_features)

        try
            Σ_chol = cholesky(Hermitian(Σ_reg))
            log_det = 2 * sum(log.(diag(Σ_chol.L)))

            for i in 1:n
                diff = X[i, :] .- μ_k
                mahal = dot(diff, Σ_chol \ diff)
                log_probs[i, k] = -0.5 * log_det - 0.5 * mahal + log(model.priors[k])
            end
        catch
            # Fallback to pseudoinverse
            log_det = log(max(det(Σ_reg), 1e-300))
            Σ_inv = pinv(Σ_reg)
            for i in 1:n
                diff = X[i, :] .- μ_k
                mahal = dot(diff, Σ_inv * diff)
                log_probs[i, k] = -0.5 * log_det - 0.5 * mahal + log(model.priors[k])
            end
        end
    end

    # Convert to probabilities via softmax
    probs = zeros(n, K)
    for i in 1:n
        max_log = maximum(log_probs[i, :])
        exp_probs = exp.(log_probs[i, :] .- max_log)
        probs[i, :] = exp_probs ./ sum(exp_probs)
    end

    return probs
end

function predict(model::RegularizedDA, X::AbstractMatrix{<:Real})
    probs = predict_proba(model, X)
    return [model.classes[argmax(probs[i, :])] for i in 1:size(X, 1)]
end

"""
    cv_rda(X::AbstractMatrix, y::AbstractVector;
          alphas=0.0:0.1:1.0, gammas=0.0:0.1:1.0, k=10)

Cross-validate over α and γ to select optimal regularization parameters.

From ESL: Cross-validation is the standard approach for selecting these
tuning parameters, with error rate as the typical criterion.

# Returns
Named tuple with optimal α, γ, and CV error matrix
"""
function cv_rda(X::AbstractMatrix, y::AbstractVector;
               alphas=0.0:0.1:1.0, gammas=0.0:0.1:1.0,
               k::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    cv_errors = zeros(length(alphas), length(gammas))

    for (i, α) in enumerate(alphas)
        for (j, γ) in enumerate(gammas)
            fold_errors = Float64[]

            for (fold, test_idx) in enumerate(folds)
                train_idx = vcat([folds[l] for l in 1:k if l != fold]...)

                model = RegularizedDA(α=α, γ=γ)
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ = predict(model, X[test_idx, :])
                push!(fold_errors, mean(ŷ .!= y[test_idx]))
            end

            cv_errors[i, j] = mean(fold_errors)
        end
    end

    # Find optimal parameters
    opt_idx = argmin(cv_errors)
    opt_α = collect(alphas)[opt_idx[1]]
    opt_γ = collect(gammas)[opt_idx[2]]

    return (α=opt_α, γ=opt_γ, cv_error=cv_errors[opt_idx],
            cv_errors=cv_errors, alphas=collect(alphas), gammas=collect(gammas))
end

# Accessor functions
coef(model::RegularizedDA) = model.class_means
is_fitted(model::RegularizedDA) = model.fitted
n_features(model::RegularizedDA) = model.n_features

function Base.show(io::IO, model::RegularizedDA)
    if model.fitted
        K = length(model.classes)
        print(io, "RegularizedDA(α=$(model.α), γ=$(model.γ), classes=$K)")
    else
        print(io, "RegularizedDA(α=$(model.α), γ=$(model.γ), not fitted)")
    end
end

# Alias for export
const RDA = RegularizedDA

export RegularizedDA, RDA, cv_rda
