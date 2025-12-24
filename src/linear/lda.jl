# ==============================================================================
# Linear Discriminant Analysis (ESL Section 4.3)
# ==============================================================================
#
# LDA finds linear combinations of features that best separate classes,
# assuming Gaussian class-conditional densities with equal covariance.
#
# Reference: ESL Section 4.3 - Linear Discriminant Analysis
# ==============================================================================

"""
    LDA <: ClassificationModel{Int}

Linear Discriminant Analysis.

From ESL Section 4.3: LDA assumes each class has a multivariate Gaussian
density with a common covariance matrix:

    fₖ(x) = (2π)^(-p/2)|Σ|^(-1/2) exp(-1/2(x-μₖ)'Σ⁻¹(x-μₖ))

The log-posterior odds between class k and l is linear in x:

    log(P(G=k|X=x)/P(G=l|X=x)) = log(πₖ/πₗ) - 1/2(μₖ+μₗ)'Σ⁻¹(μₖ-μₗ)
                                  + x'Σ⁻¹(μₖ-μₗ)

The linear discriminant function for class k is:

    δₖ(x) = x'Σ⁻¹μₖ - 1/2μₖ'Σ⁻¹μₖ + log(πₖ)

# Properties
- Decision boundaries are linear (hyperplanes)
- Equivalent to fitting regression with indicator responses (approximately)
- Works well when Gaussian assumptions roughly hold
- Can be used for dimensionality reduction (Fisher's LDA)

# Fields
- `class_means::Matrix{Float64}`: Mean vector for each class (K × p)
- `pooled_cov::Matrix{Float64}`: Pooled covariance matrix (p × p)
- `priors::Vector{Float64}`: Class prior probabilities
- `classes::Vector{Int}`: Unique class labels
"""
mutable struct LDA <: ClassificationModel{Int}
    class_means::Matrix{Float64}
    pooled_cov::Matrix{Float64}
    pooled_cov_inv::Matrix{Float64}
    priors::Vector{Float64}
    classes::Vector{Int}
    fitted::Bool

    # Precomputed for efficiency
    linear_coef::Matrix{Float64}  # K × p
    linear_const::Vector{Float64} # K

    n_samples::Int
    n_features::Int
    n_classes::Int

    function LDA(; priors::Union{Vector{Float64}, Nothing}=nothing)
        new(Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}(undef, 0, 0),
            priors === nothing ? Float64[] : priors,
            Int[], false,
            Matrix{Float64}(undef, 0, 0), Float64[], 0, 0, 0)
    end
end

"""
    fit!(model::LDA, X::AbstractMatrix, y::AbstractVector)

Fit LDA by estimating class means and pooled covariance.

# Algorithm
1. Estimate class means: μ̂ₖ = (1/nₖ)∑_{i:yᵢ=k} xᵢ
2. Estimate pooled covariance: Σ̂ = (1/(n-K))∑ₖ∑_{i:yᵢ=k}(xᵢ-μ̂ₖ)(xᵢ-μ̂ₖ)'
3. Estimate priors: π̂ₖ = nₖ/n (or use provided priors)
4. Precompute discriminant function coefficients
"""
function fit!(model::LDA, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_int = Int.(y)

    model.classes = sort(unique(y_int))
    K = length(model.classes)
    model.n_classes = K

    # Class mapping
    class_to_idx = Dict(c => i for (i, c) in enumerate(model.classes))

    # Count samples per class
    n_k = zeros(Int, K)
    for yi in y_int
        n_k[class_to_idx[yi]] += 1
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

    # Estimate pooled covariance
    model.pooled_cov = zeros(p, p)
    for (i, yi) in enumerate(y_int)
        k = class_to_idx[yi]
        diff = X_f[i, :] - model.class_means[k, :]
        model.pooled_cov .+= diff * diff'
    end
    model.pooled_cov ./= (n - K)

    # Invert covariance
    model.pooled_cov_inv = safe_inverse(model.pooled_cov)

    # Set priors
    if isempty(model.priors)
        model.priors = n_k ./ n
    else
        length(model.priors) == K || throw(ArgumentError(
            "priors must have length $K"))
    end

    # Precompute discriminant coefficients
    # δₖ(x) = x'Σ⁻¹μₖ - 1/2μₖ'Σ⁻¹μₖ + log(πₖ)
    model.linear_coef = model.class_means * model.pooled_cov_inv  # K × p
    model.linear_const = zeros(K)
    for k in 1:K
        μₖ = model.class_means[k, :]
        model.linear_const[k] = -0.5 * dot(μₖ, model.pooled_cov_inv * μₖ) +
                                log(model.priors[k])
    end

    model.fitted = true
    return model
end

"""
    predict(model::LDA, X::AbstractMatrix)

Predict class labels.
"""
function predict(model::LDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    # Compute discriminant scores
    scores = predict_discriminant(model, X)

    # Return class with highest score
    return [model.classes[argmax(scores[i, :])] for i in 1:size(X, 1)]
end

"""
    predict_proba(model::LDA, X::AbstractMatrix)

Predict class probabilities using softmax of discriminant scores.
"""
function predict_proba(model::LDA, X::AbstractMatrix{<:Real})
    scores = predict_discriminant(model, X)
    return softmax(scores, dims=2)
end

"""
    predict_discriminant(model::LDA, X::AbstractMatrix)

Compute discriminant function values for all classes.
"""
function predict_discriminant(model::LDA, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    n = size(X, 1)
    K = model.n_classes

    # δₖ(x) = x'Σ⁻¹μₖ - 1/2μₖ'Σ⁻¹μₖ + log(πₖ)
    #       = x' * (linear_coef[k,:])' + linear_const[k]
    scores = Float64.(X) * model.linear_coef' .+ model.linear_const'

    return scores
end

"""
    fisher_lda(model::LDA)

Extract Fisher's linear discriminants for dimensionality reduction.

From ESL Section 4.3.3: Fisher's approach finds directions w that maximize
the between-class variance relative to within-class variance:

    max_w (w'Bw) / (w'Ww)

where B is the between-class covariance and W is the within-class covariance.

# Returns
- `directions`: Matrix of discriminant directions (p × K-1)
- `eigenvalues`: Corresponding eigenvalues (discriminant power)
"""
function fisher_lda(model::LDA)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    p = model.n_features
    K = model.n_classes

    # Overall mean
    overall_mean = vec(sum(model.priors' .* model.class_means, dims=1))

    # Between-class covariance
    B = zeros(p, p)
    for k in 1:K
        diff = model.class_means[k, :] - overall_mean
        B .+= model.priors[k] * (diff * diff')
    end

    # Within-class covariance (our pooled covariance)
    W = model.pooled_cov

    # Solve generalized eigenvalue problem: Bw = λWw
    # Equivalent to: W⁻¹Bw = λw
    W_inv_B = model.pooled_cov_inv * B

    eig = eigen(W_inv_B)

    # Sort by eigenvalue (descending)
    idx = sortperm(real.(eig.values), rev=true)

    # Take K-1 directions (maximum for K classes)
    n_dirs = min(K - 1, p)
    eigenvalues = real.(eig.values[idx[1:n_dirs]])
    directions = real.(eig.vectors[:, idx[1:n_dirs]])

    return (directions=directions, eigenvalues=eigenvalues)
end

"""
    transform(model::LDA, X::AbstractMatrix; n_components=nothing)

Project data onto Fisher's linear discriminants.
"""
function transform(model::LDA, X::AbstractMatrix{<:Real};
                  n_components::Union{Int, Nothing}=nothing)
    fisher = fisher_lda(model)
    n_dirs = n_components === nothing ? size(fisher.directions, 2) :
             min(n_components, size(fisher.directions, 2))
    return Float64.(X) * fisher.directions[:, 1:n_dirs]
end

# Accessor functions
is_fitted(model::LDA) = model.fitted
n_classes(model::LDA) = model.n_classes
n_features(model::LDA) = model.n_features

function Base.show(io::IO, model::LDA)
    if model.fitted
        print(io, "LDA(K=$(model.n_classes), p=$(model.n_features))")
    else
        print(io, "LDA(not fitted)")
    end
end
