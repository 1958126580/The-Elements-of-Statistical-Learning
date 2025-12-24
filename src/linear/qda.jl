# ==============================================================================
# Quadratic Discriminant Analysis (ESL Section 4.3)
# ==============================================================================
#
# QDA allows each class to have its own covariance matrix, leading to
# quadratic decision boundaries.
#
# Reference: ESL Section 4.3 - Linear Discriminant Analysis (QDA discussion)
# ==============================================================================

"""
    QDA <: ClassificationModel{Int}

Quadratic Discriminant Analysis.

From ESL Section 4.3: QDA assumes Gaussian class-conditional densities
with separate covariance matrices for each class:

    fₖ(x) = (2π)^(-p/2)|Σₖ|^(-1/2) exp(-1/2(x-μₖ)'Σₖ⁻¹(x-μₖ))

The quadratic discriminant function is:

    δₖ(x) = -1/2 log|Σₖ| - 1/2(x-μₖ)'Σₖ⁻¹(x-μₖ) + log(πₖ)

# Properties
- Decision boundaries are quadratic (curved)
- More flexible than LDA but requires more parameters
- Estimates K covariance matrices instead of 1
- Can overfit when n is small relative to p

# Fields
- `class_means::Matrix{Float64}`: Mean vectors (K × p)
- `class_covs::Vector{Matrix{Float64}}`: Covariance matrices per class
- `priors::Vector{Float64}`: Class priors
- `classes::Vector{Int}`: Class labels
"""
mutable struct QDA <: ClassificationModel{Int}
    class_means::Matrix{Float64}
    class_covs::Vector{Matrix{Float64}}
    class_covs_inv::Vector{Matrix{Float64}}
    class_log_dets::Vector{Float64}
    priors::Vector{Float64}
    classes::Vector{Int}
    fitted::Bool

    n_samples::Int
    n_features::Int
    n_classes::Int

    function QDA(; priors::Union{Vector{Float64}, Nothing}=nothing)
        new(Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}[], Matrix{Float64}[], Float64[],
            priors === nothing ? Float64[] : priors,
            Int[], false, 0, 0, 0)
    end
end

function fit!(model::QDA, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer})
    n, p = size(X)
    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_int = Int.(y)

    model.classes = sort(unique(y_int))
    K = length(model.classes)
    model.n_classes = K

    class_to_idx = Dict(c => i for (i, c) in enumerate(model.classes))

    # Count samples per class
    n_k = zeros(Int, K)
    for yi in y_int
        n_k[class_to_idx[yi]] += 1
    end

    # Check sufficient samples per class
    for k in 1:K
        n_k[k] > p || @warn "Class $(model.classes[k]) has n_k=$( n_k[k]) ≤ p=$p"
    end

    # Estimate class means
    model.class_means = zeros(K, p)
    for (i, yi) in enumerate(y_int)
        k = class_to_idx[yi]
        model.class_means[k, :] .+= X_f[i, :]
    end
    for k in 1:K
        model.class_means[k, :] ./= n_k[k]
    end

    # Estimate class-specific covariances
    model.class_covs = [zeros(p, p) for _ in 1:K]
    for (i, yi) in enumerate(y_int)
        k = class_to_idx[yi]
        diff = X_f[i, :] - model.class_means[k, :]
        model.class_covs[k] .+= diff * diff'
    end
    for k in 1:K
        model.class_covs[k] ./= max(n_k[k] - 1, 1)
    end

    # Compute inverses and log determinants
    model.class_covs_inv = Matrix{Float64}[]
    model.class_log_dets = Float64[]
    for k in 1:K
        Σ_k = model.class_covs[k]
        # Add small regularization if needed
        Σ_k_reg = Σ_k + 1e-6 * I
        push!(model.class_covs_inv, safe_inverse(Σ_k_reg))
        push!(model.class_log_dets, logdet(Σ_k_reg))
    end

    # Set priors
    if isempty(model.priors)
        model.priors = n_k ./ n
    end

    model.fitted = true
    return model
end

function predict(model::QDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    scores = predict_discriminant(model, X)
    return [model.classes[argmax(scores[i, :])] for i in 1:size(X, 1)]
end

function predict_proba(model::QDA, X::AbstractMatrix{<:Real})
    scores = predict_discriminant(model, X)
    # Use softmax to convert scores to probabilities
    return softmax(scores, dims=2)
end

function predict_discriminant(model::QDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    n = size(X, 1)
    K = model.n_classes
    X_f = Float64.(X)

    scores = zeros(n, K)
    for k in 1:K
        for i in 1:n
            diff = X_f[i, :] - model.class_means[k, :]
            mahal = dot(diff, model.class_covs_inv[k] * diff)
            scores[i, k] = -0.5 * model.class_log_dets[k] -
                          0.5 * mahal + log(model.priors[k])
        end
    end

    return scores
end

is_fitted(model::QDA) = model.fitted
n_classes(model::QDA) = model.n_classes

"""
    RDA <: ClassificationModel{Int}

Regularized Discriminant Analysis.

From ESL Section 4.3.1: RDA provides a compromise between LDA and QDA:

    Σ̂ₖ(α) = αΣ̂ₖ + (1-α)Σ̂

where Σ̂ is the pooled covariance and Σ̂ₖ is the class-specific covariance.

Additionally, we can shrink toward a scalar covariance:

    Σ̂ₖ(α, γ) = (1-γ)Σ̂ₖ(α) + γ(trace(Σ̂ₖ(α))/p)I

# Fields
- `α::Float64`: Shrinkage toward pooled covariance (0=LDA, 1=QDA)
- `γ::Float64`: Shrinkage toward diagonal (0=no shrinkage, 1=diagonal)
"""
mutable struct RDA <: ClassificationModel{Int}
    α::Float64
    γ::Float64
    class_means::Matrix{Float64}
    class_covs::Vector{Matrix{Float64}}
    class_covs_inv::Vector{Matrix{Float64}}
    class_log_dets::Vector{Float64}
    pooled_cov::Matrix{Float64}
    priors::Vector{Float64}
    classes::Vector{Int}
    fitted::Bool

    n_samples::Int
    n_features::Int
    n_classes::Int

    function RDA(; α::Real=0.5, γ::Real=0.0)
        0 ≤ α ≤ 1 || throw(ArgumentError("α must be in [0, 1]"))
        0 ≤ γ ≤ 1 || throw(ArgumentError("γ must be in [0, 1]"))
        new(Float64(α), Float64(γ),
            Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}[], Matrix{Float64}[], Float64[],
            Matrix{Float64}(undef, 0, 0), Float64[], Int[], false, 0, 0, 0)
    end
end

function fit!(model::RDA, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer})
    n, p = size(X)
    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_int = Int.(y)

    model.classes = sort(unique(y_int))
    K = length(model.classes)
    model.n_classes = K

    class_to_idx = Dict(c => i for (i, c) in enumerate(model.classes))

    n_k = zeros(Int, K)
    for yi in y_int
        n_k[class_to_idx[yi]] += 1
    end

    # Class means
    model.class_means = zeros(K, p)
    for (i, yi) in enumerate(y_int)
        k = class_to_idx[yi]
        model.class_means[k, :] .+= X_f[i, :]
    end
    for k in 1:K
        model.class_means[k, :] ./= n_k[k]
    end

    # Class-specific covariances
    class_covs_raw = [zeros(p, p) for _ in 1:K]
    for (i, yi) in enumerate(y_int)
        k = class_to_idx[yi]
        diff = X_f[i, :] - model.class_means[k, :]
        class_covs_raw[k] .+= diff * diff'
    end
    for k in 1:K
        class_covs_raw[k] ./= max(n_k[k] - 1, 1)
    end

    # Pooled covariance
    model.pooled_cov = zeros(p, p)
    for (i, yi) in enumerate(y_int)
        k = class_to_idx[yi]
        diff = X_f[i, :] - model.class_means[k, :]
        model.pooled_cov .+= diff * diff'
    end
    model.pooled_cov ./= (n - K)

    # Apply regularization
    model.class_covs = Matrix{Float64}[]
    model.class_covs_inv = Matrix{Float64}[]
    model.class_log_dets = Float64[]

    for k in 1:K
        # Shrink toward pooled
        Σ_α = model.α * class_covs_raw[k] + (1 - model.α) * model.pooled_cov

        # Shrink toward diagonal
        if model.γ > 0
            trace_val = tr(Σ_α) / p
            Σ_αγ = (1 - model.γ) * Σ_α + model.γ * trace_val * I
        else
            Σ_αγ = Σ_α
        end

        push!(model.class_covs, Σ_αγ)
        Σ_inv = safe_inverse(Σ_αγ)
        push!(model.class_covs_inv, Σ_inv)
        push!(model.class_log_dets, logdet(Σ_αγ))
    end

    model.priors = n_k ./ n
    model.fitted = true
    return model
end

function predict(model::RDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    n = size(X, 1)
    K = model.n_classes
    X_f = Float64.(X)

    scores = zeros(n, K)
    for k in 1:K
        for i in 1:n
            diff = X_f[i, :] - model.class_means[k, :]
            mahal = dot(diff, model.class_covs_inv[k] * diff)
            scores[i, k] = -0.5 * model.class_log_dets[k] -
                          0.5 * mahal + log(model.priors[k])
        end
    end

    return [model.classes[argmax(scores[i, :])] for i in 1:n]
end

function predict_proba(model::RDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    n = size(X, 1)
    K = model.n_classes
    X_f = Float64.(X)

    scores = zeros(n, K)
    for k in 1:K
        for i in 1:n
            diff = X_f[i, :] - model.class_means[k, :]
            mahal = dot(diff, model.class_covs_inv[k] * diff)
            scores[i, k] = -0.5 * model.class_log_dets[k] -
                          0.5 * mahal + log(model.priors[k])
        end
    end

    return softmax(scores, dims=2)
end

"""
    cv_rda(X, y; alphas=0:0.1:1, gammas=0:0.1:1, k=10)

Cross-validate to select optimal (α, γ) for RDA.
"""
function cv_rda(X::AbstractMatrix, y::AbstractVector;
               alphas=0:0.1:1, gammas=0:0.1:1, k::Int=10,
               rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    best_α, best_γ = 0.5, 0.0
    best_error = 1.0

    for α in alphas, γ in gammas
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = RDA(α=α, γ=γ)
            fit!(model, X[train_idx, :], y[train_idx])
            ŷ = predict(model, X[test_idx, :])
            push!(fold_errors, mean(ŷ .!= y[test_idx]))
        end

        cv_error = mean(fold_errors)
        if cv_error < best_error
            best_error = cv_error
            best_α = α
            best_γ = γ
        end
    end

    return (α=best_α, γ=best_γ, cv_error=best_error)
end

is_fitted(model::RDA) = model.fitted
n_classes(model::RDA) = model.n_classes
