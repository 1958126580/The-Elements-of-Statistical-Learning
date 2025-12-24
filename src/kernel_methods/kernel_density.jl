# ==============================================================================
# Kernel Density Estimation (ESL Section 6.6.1)
# ==============================================================================
#
# Non-parametric estimation of probability density functions using kernels.
#
# Reference: ESL Section 6.6.1 - Kernel Density Estimation
# ==============================================================================

"""
    KernelDensityEstimator

Kernel density estimation for univariate data.

From ESL Section 6.6.1: The kernel density estimate is:

    f̂(x) = (1/nh) ∑ᵢ K((x - xᵢ)/h)

where K is a kernel function and h is the bandwidth.

# Properties
- Non-parametric: makes no assumptions about the underlying distribution
- Bandwidth h controls smoothness (bias-variance tradeoff)
- Large h → oversmoothed (biased)
- Small h → undersmoothed (high variance)
- With Gaussian kernel, equivalent to placing a Gaussian at each data point

# Bandwidth Selection
- Silverman's rule: h = 0.9 × min(σ, IQR/1.34) × n^(-1/5)
- Scott's rule: h = 1.06σn^(-1/5)
- Cross-validation: minimize integrated squared error

# Fields
- `kernel::AbstractKernel`: Kernel function
- `x::Vector{Float64}`: Data points
- `bandwidth::Float64`: Smoothing parameter
"""
mutable struct KernelDensityEstimator
    kernel_type::Type{<:AbstractKernel}
    x::Vector{Float64}
    bandwidth::Float64
    fitted::Bool

    KernelDensityEstimator(; kernel::Type{<:AbstractKernel}=GaussianKernel,
                          bandwidth::Float64=0.0) =
        new(kernel, Float64[], bandwidth, false)
end

"""
    fit!(kde::KernelDensityEstimator, x::AbstractVector)

Fit kernel density estimator to data.

If bandwidth is not specified (0.0), uses Silverman's rule of thumb.
"""
function fit!(kde::KernelDensityEstimator, x::AbstractVector{<:Real})
    kde.x = Float64.(x)

    # Automatic bandwidth selection if not specified
    if kde.bandwidth ≤ 0
        kde.bandwidth = silverman_bandwidth(kde.x)
    end

    kde.fitted = true
    return kde
end

"""
    pdf(kde::KernelDensityEstimator, x_eval::AbstractVector)

Evaluate the estimated density at given points.
"""
function pdf(kde::KernelDensityEstimator, x_eval::AbstractVector{<:Real})
    kde.fitted || throw(ErrorException("KDE must be fitted first"))

    n = length(kde.x)
    m = length(x_eval)
    h = kde.bandwidth
    kernel = kde.kernel_type(1.0)  # Normalized kernel

    densities = zeros(m)

    for i in 1:m
        for j in 1:n
            u = (x_eval[i] - kde.x[j]) / h
            densities[i] += kernel(u)
        end
        densities[i] /= (n * h)
    end

    return densities
end

"""
    pdf(kde::KernelDensityEstimator, x::Real)

Evaluate density at a single point.
"""
function pdf(kde::KernelDensityEstimator, x::Real)
    return pdf(kde, [x])[1]
end

"""
    logpdf(kde::KernelDensityEstimator, x_eval::AbstractVector)

Evaluate log-density (more numerically stable for small densities).
"""
function logpdf(kde::KernelDensityEstimator, x_eval::AbstractVector{<:Real})
    densities = pdf(kde, x_eval)
    return log.(max.(densities, 1e-300))
end

"""
    sample(kde::KernelDensityEstimator, n::Int; rng=Random.GLOBAL_RNG)

Draw samples from the estimated density.

For each sample:
1. Uniformly select a data point xᵢ
2. Add Gaussian noise with standard deviation h
"""
function sample(kde::KernelDensityEstimator, n_samples::Int;
               rng::AbstractRNG=Random.GLOBAL_RNG)
    kde.fitted || throw(ErrorException("KDE must be fitted first"))

    samples = zeros(n_samples)
    n_data = length(kde.x)

    for i in 1:n_samples
        # Select random data point
        idx = rand(rng, 1:n_data)
        # Add kernel noise (for Gaussian kernel)
        samples[i] = kde.x[idx] + kde.bandwidth * randn(rng)
    end

    return samples
end

"""
    cv_kde(x::AbstractVector; bandwidths=nothing)

Select bandwidth via leave-one-out cross-validation.

Minimizes:
    CV(h) = ∫f̂(x)²dx - (2/n)∑ᵢf̂₋ᵢ(xᵢ)

where f̂₋ᵢ is the density estimate leaving out observation i.
"""
function cv_kde(x::AbstractVector{<:Real};
               bandwidths::Union{Nothing, AbstractVector}=nothing)
    n = length(x)

    if bandwidths === nothing
        h_silverman = silverman_bandwidth(x)
        bandwidths = h_silverman .* 10.0 .^ range(-1, 1, length=30)
    end

    cv_scores = zeros(length(bandwidths))

    for (i, h) in enumerate(bandwidths)
        kde = KernelDensityEstimator(bandwidth=h)
        fit!(kde, x)

        # Leave-one-out score
        loo_sum = 0.0
        for j in 1:n
            # Density at xⱼ without point j
            x_loo = vcat(x[1:j-1], x[j+1:end])
            kde_loo = KernelDensityEstimator(bandwidth=h)
            fit!(kde_loo, x_loo)
            loo_sum += pdf(kde_loo, x[j])
        end

        # Approximate ∫f̂² using a grid
        x_range = maximum(x) - minimum(x)
        x_grid = range(minimum(x) - x_range * 0.2,
                      maximum(x) + x_range * 0.2, length=200)
        f_grid = pdf(kde, collect(x_grid))
        int_f2 = sum(f_grid.^2) * (x_grid[2] - x_grid[1])

        cv_scores[i] = int_f2 - 2 * loo_sum / n
    end

    opt_idx = argmin(cv_scores)
    return (bandwidth=bandwidths[opt_idx], cv_scores=cv_scores, bandwidths=bandwidths)
end

# ==============================================================================
# Multivariate Kernel Density Estimation
# ==============================================================================

"""
    MultivariateKDE

Multivariate kernel density estimation.

From ESL: In p dimensions, the kernel density estimate is:

    f̂(x) = (1/n)|H|^(-1/2) ∑ᵢ K(H^(-1/2)(x - xᵢ))

where H is a p×p bandwidth matrix (often diagonal or proportional to I).

# Curse of Dimensionality
The number of points needed for accurate estimation grows exponentially
with dimension. For dimension p, the MSE rate is O(n^(-4/(4+p))).
"""
mutable struct MultivariateKDE
    X::Matrix{Float64}
    H::Matrix{Float64}
    n_features::Int
    fitted::Bool

    MultivariateKDE() = new(Matrix{Float64}(undef, 0, 0),
                           Matrix{Float64}(undef, 0, 0), 0, false)
end

"""
    fit!(kde::MultivariateKDE, X::AbstractMatrix; bandwidth=nothing)

Fit multivariate KDE. Uses Scott's rule for automatic bandwidth selection.
"""
function fit!(kde::MultivariateKDE, X::AbstractMatrix{<:Real};
             bandwidth::Union{Nothing, Real, AbstractMatrix}=nothing)
    n, p = size(X)
    kde.X = Float64.(X)
    kde.n_features = p

    # Bandwidth selection
    if bandwidth === nothing
        # Scott's rule for multivariate
        σ = vec(std(X, dims=1))
        h = σ .* n^(-1/(p + 4))
        kde.H = diagm(h.^2)
    elseif bandwidth isa Real
        kde.H = bandwidth^2 * I(p)
    else
        kde.H = Matrix(bandwidth)
    end

    kde.fitted = true
    return kde
end

function pdf(kde::MultivariateKDE, X_eval::AbstractMatrix{<:Real})
    kde.fitted || throw(ErrorException("KDE must be fitted first"))
    size(X_eval, 2) == kde.n_features || throw(DimensionMismatch(
        "Expected $(kde.n_features) features"))

    n_data = size(kde.X, 1)
    m = size(X_eval, 1)
    p = kde.n_features

    kernel = MultivariateGaussianKernel(kde.H)
    densities = zeros(m)

    for i in 1:m
        for j in 1:n_data
            diff = X_eval[i, :] .- kde.X[j, :]
            densities[i] += kernel(diff)
        end
        densities[i] /= n_data
    end

    return densities
end

# ==============================================================================
# Naive Bayes Density Classification
# ==============================================================================

"""
    NaiveBayesDensity <: ClassificationModel{Int}

Naive Bayes classifier using kernel density estimation.

From ESL: Combines class-conditional kernel density estimates with
Bayes' rule for classification:
    P(G=k|X=x) ∝ πₖ f̂ₖ(x)

where f̂ₖ is the KDE for class k and πₖ is the prior.
"""
mutable struct NaiveBayesDensity <: ClassificationModel{Int}
    class_kdes::Dict{Int, Vector{KernelDensityEstimator}}
    priors::Dict{Int, Float64}
    classes::Vector{Int}
    fitted::Bool
    n_features::Int

    NaiveBayesDensity() = new(Dict{Int, Vector{KernelDensityEstimator}}(),
                             Dict{Int, Float64}(), Int[], false, 0)
end

function fit!(model::NaiveBayesDensity, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_features = p
    model.classes = sort(unique(y))

    for c in model.classes
        mask = y .== c
        X_c = X[mask, :]
        model.priors[c] = sum(mask) / n

        # Fit KDE for each feature within class
        model.class_kdes[c] = KernelDensityEstimator[]
        for j in 1:p
            kde = KernelDensityEstimator()
            fit!(kde, X_c[:, j])
            push!(model.class_kdes[c], kde)
        end
    end

    model.fitted = true
    return model
end

function predict_proba(model::NaiveBayesDensity, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    n = size(X, 1)
    K = length(model.classes)
    log_probs = zeros(n, K)

    for (k, c) in enumerate(model.classes)
        log_prior = log(model.priors[c])

        for i in 1:n
            log_lik = 0.0
            for j in 1:model.n_features
                kde = model.class_kdes[c][j]
                log_lik += log(max(pdf(kde, X[i, j]), 1e-300))
            end
            log_probs[i, k] = log_prior + log_lik
        end
    end

    # Convert to probabilities
    probs = zeros(n, K)
    for i in 1:n
        max_log = maximum(log_probs[i, :])
        exp_probs = exp.(log_probs[i, :] .- max_log)
        probs[i, :] = exp_probs ./ sum(exp_probs)
    end

    return probs
end

function predict(model::NaiveBayesDensity, X::AbstractMatrix{<:Real})
    probs = predict_proba(model, X)
    return [model.classes[argmax(probs[i, :])] for i in 1:size(X, 1)]
end

# Accessor functions
is_fitted(kde::KernelDensityEstimator) = kde.fitted
is_fitted(kde::MultivariateKDE) = kde.fitted
is_fitted(model::NaiveBayesDensity) = model.fitted

const KDE = KernelDensityEstimator

export KernelDensityEstimator, KDE, MultivariateKDE, NaiveBayesDensity
export pdf, logpdf, sample, cv_kde
