# ==============================================================================
# Mixture Density Estimation (ESL Section 6.8)
# ==============================================================================
#
# Mixture models for density estimation using the EM algorithm.
#
# Reference: ESL Section 6.8 - Mixture Models for Density Estimation
# ==============================================================================

"""
    GaussianMixtureDensity

Gaussian mixture model for density estimation.

From ESL Section 6.8: A Gaussian mixture model represents the density as:

    f(x) = ∑ₖ αₖ φ(x; μₖ, Σₖ)

where:
- αₖ are mixing proportions (∑ₖ αₖ = 1)
- φ(x; μ, Σ) is the Gaussian density
- K is the number of mixture components

# EM Algorithm
The model is typically fit using Expectation-Maximization:
1. E-step: Compute responsibilities r_ik = P(Z=k|xᵢ)
2. M-step: Update parameters using responsibilities as weights

# Model Selection
Number of components K can be selected via:
- Cross-validation
- BIC: -2 log L + k log n
- AIC: -2 log L + 2k

# Fields
- `n_components::Int`: Number of mixture components
- `weights::Vector{Float64}`: Mixing proportions (αₖ)
- `means::Matrix{Float64}`: Component means (p × K)
- `covariances::Vector{Matrix{Float64}}`: Component covariances
- `covariance_type::Symbol`: :full, :diagonal, or :spherical
"""
mutable struct GaussianMixtureDensity
    n_components::Int
    weights::Vector{Float64}
    means::Matrix{Float64}
    covariances::Vector{Matrix{Float64}}
    covariance_type::Symbol
    fitted::Bool
    n_features::Int

    # Fitting parameters
    max_iter::Int
    tol::Float64
    n_init::Int
    log_likelihood::Float64

    function GaussianMixtureDensity(; n_components::Int=2,
                                   covariance_type::Symbol=:full,
                                   max_iter::Int=100, tol::Float64=1e-6,
                                   n_init::Int=1)
        covariance_type ∈ [:full, :diagonal, :spherical] ||
            throw(ArgumentError("covariance_type must be :full, :diagonal, or :spherical"))

        new(n_components, Float64[], Matrix{Float64}(undef, 0, 0),
            Matrix{Float64}[], covariance_type, false, 0,
            max_iter, tol, n_init, -Inf)
    end
end

"""
    fit!(model::GaussianMixtureDensity, X::AbstractMatrix)

Fit Gaussian mixture model using the EM algorithm.

From ESL Algorithm 6.1:
1. Initialize parameters (random or k-means++)
2. Repeat until convergence:
   - E-step: Compute responsibilities
   - M-step: Update parameters
"""
function fit!(model::GaussianMixtureDensity, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    model.n_features = p
    K = model.n_components

    best_ll = -Inf
    best_params = nothing

    for init in 1:model.n_init
        # Initialize parameters
        weights, means, covariances = _initialize_gmm(X_f, K, model.covariance_type, rng)

        prev_ll = -Inf

        for iter in 1:model.max_iter
            # E-step: compute responsibilities
            responsibilities = _e_step(X_f, weights, means, covariances)

            # M-step: update parameters
            weights, means, covariances = _m_step(X_f, responsibilities, model.covariance_type)

            # Compute log-likelihood
            ll = _log_likelihood(X_f, weights, means, covariances)

            # Check convergence
            if abs(ll - prev_ll) < model.tol
                break
            end
            prev_ll = ll
        end

        if prev_ll > best_ll
            best_ll = prev_ll
            best_params = (weights=copy(weights), means=copy(means),
                          covariances=deepcopy(covariances))
        end
    end

    model.weights = best_params.weights
    model.means = best_params.means
    model.covariances = best_params.covariances
    model.log_likelihood = best_ll
    model.fitted = true

    return model
end

function _initialize_gmm(X::Matrix{Float64}, K::Int, cov_type::Symbol,
                        rng::AbstractRNG)
    n, p = size(X)

    # K-means++ initialization for means
    means = zeros(p, K)
    means[:, 1] = X[rand(rng, 1:n), :]

    for k in 2:K
        # Distance to nearest center
        min_dist = fill(Inf, n)
        for i in 1:n
            for j in 1:k-1
                d = sum((X[i, :] .- means[:, j]).^2)
                min_dist[i] = min(min_dist[i], d)
            end
        end
        # Select next center with probability proportional to distance²
        probs = min_dist ./ sum(min_dist)
        cumprobs = cumsum(probs)
        r = rand(rng)
        idx = findfirst(cumprobs .≥ r)
        means[:, k] = X[idx, :]
    end

    # Initialize weights uniformly
    weights = fill(1.0 / K, K)

    # Initialize covariances
    covariances = Vector{Matrix{Float64}}(undef, K)
    X_cov = cov(X)

    for k in 1:K
        if cov_type == :full
            covariances[k] = copy(X_cov)
        elseif cov_type == :diagonal
            covariances[k] = diagm(diag(X_cov))
        else  # spherical
            covariances[k] = mean(diag(X_cov)) * I(p)
        end
    end

    return weights, means, covariances
end

function _e_step(X::Matrix{Float64}, weights::Vector{Float64},
                means::Matrix{Float64}, covariances::Vector{Matrix{Float64}})
    n, p = size(X)
    K = length(weights)

    # Compute log responsibilities
    log_resp = zeros(n, K)

    for k in 1:K
        μ = means[:, k]
        Σ = covariances[k] + 1e-6 * I(p)

        try
            Σ_chol = cholesky(Hermitian(Σ))
            log_det = 2 * sum(log.(diag(Σ_chol.L)))

            for i in 1:n
                diff = X[i, :] .- μ
                mahal = dot(diff, Σ_chol \ diff)
                log_resp[i, k] = log(weights[k]) - 0.5 * p * log(2π) -
                                0.5 * log_det - 0.5 * mahal
            end
        catch
            # Fallback for singular covariance
            log_det = log(max(det(Σ), 1e-300))
            Σ_inv = pinv(Σ)
            for i in 1:n
                diff = X[i, :] .- μ
                mahal = dot(diff, Σ_inv * diff)
                log_resp[i, k] = log(weights[k]) - 0.5 * p * log(2π) -
                                0.5 * log_det - 0.5 * mahal
            end
        end
    end

    # Normalize to get responsibilities
    resp = zeros(n, K)
    for i in 1:n
        max_log = maximum(log_resp[i, :])
        exp_resp = exp.(log_resp[i, :] .- max_log)
        resp[i, :] = exp_resp ./ sum(exp_resp)
    end

    return resp
end

function _m_step(X::Matrix{Float64}, resp::Matrix{Float64}, cov_type::Symbol)
    n, p = size(X)
    K = size(resp, 2)

    # Effective counts
    Nk = sum(resp, dims=1)[:]

    # Update weights
    weights = Nk ./ n

    # Update means
    means = zeros(p, K)
    for k in 1:K
        for j in 1:p
            means[j, k] = dot(resp[:, k], X[:, j]) / max(Nk[k], 1e-10)
        end
    end

    # Update covariances
    covariances = Vector{Matrix{Float64}}(undef, K)

    for k in 1:K
        X_centered = X .- means[:, k]'
        weighted_cov = zeros(p, p)
        for i in 1:n
            weighted_cov .+= resp[i, k] .* (X_centered[i, :] * X_centered[i, :]')
        end
        weighted_cov ./= max(Nk[k], 1e-10)

        # Regularize
        weighted_cov += 1e-6 * I(p)

        if cov_type == :full
            covariances[k] = weighted_cov
        elseif cov_type == :diagonal
            covariances[k] = diagm(diag(weighted_cov))
        else  # spherical
            covariances[k] = mean(diag(weighted_cov)) * I(p)
        end
    end

    return weights, means, covariances
end

function _log_likelihood(X::Matrix{Float64}, weights::Vector{Float64},
                        means::Matrix{Float64}, covariances::Vector{Matrix{Float64}})
    n, p = size(X)
    K = length(weights)

    ll = 0.0
    for i in 1:n
        log_sum = -Inf
        for k in 1:K
            μ = means[:, k]
            Σ = covariances[k] + 1e-6 * I(p)

            try
                Σ_chol = cholesky(Hermitian(Σ))
                log_det = 2 * sum(log.(diag(Σ_chol.L)))
                diff = X[i, :] .- μ
                mahal = dot(diff, Σ_chol \ diff)
                log_pdf = -0.5 * p * log(2π) - 0.5 * log_det - 0.5 * mahal
                log_component = log(weights[k]) + log_pdf
                log_sum = log_sum == -Inf ? log_component :
                         log_sum + log(1 + exp(log_component - log_sum))
            catch
                continue
            end
        end
        ll += log_sum
    end

    return ll
end

"""
    pdf(model::GaussianMixtureDensity, X::AbstractMatrix)

Evaluate mixture density at given points.
"""
function pdf(model::GaussianMixtureDensity, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    p = model.n_features
    K = model.n_components

    densities = zeros(n)

    for i in 1:n
        for k in 1:K
            μ = model.means[:, k]
            Σ = model.covariances[k] + 1e-6 * I(p)

            try
                Σ_chol = cholesky(Hermitian(Σ))
                log_det = 2 * sum(log.(diag(Σ_chol.L)))
                diff = X[i, :] .- μ
                mahal = dot(diff, Σ_chol \ diff)
                component_pdf = exp(-0.5 * p * log(2π) - 0.5 * log_det - 0.5 * mahal)
                densities[i] += model.weights[k] * component_pdf
            catch
                continue
            end
        end
    end

    return densities
end

"""
    predict_proba(model::GaussianMixtureDensity, X::AbstractMatrix)

Compute component responsibilities (posterior probabilities).
"""
function predict_proba(model::GaussianMixtureDensity, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return _e_step(Float64.(X), model.weights, model.means, model.covariances)
end

"""
    predict(model::GaussianMixtureDensity, X::AbstractMatrix)

Assign each observation to the component with highest responsibility.
"""
function predict(model::GaussianMixtureDensity, X::AbstractMatrix{<:Real})
    resp = predict_proba(model, X)
    return [argmax(resp[i, :]) for i in 1:size(X, 1)]
end

"""
    sample(model::GaussianMixtureDensity, n::Int; rng=Random.GLOBAL_RNG)

Draw samples from the fitted mixture density.
"""
function sample(model::GaussianMixtureDensity, n_samples::Int;
               rng::AbstractRNG=Random.GLOBAL_RNG)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    p = model.n_features
    K = model.n_components
    samples = zeros(n_samples, p)

    for i in 1:n_samples
        # Select component
        r = rand(rng)
        cumweights = cumsum(model.weights)
        k = findfirst(cumweights .≥ r)

        # Sample from component
        μ = model.means[:, k]
        Σ = model.covariances[k]

        try
            Σ_chol = cholesky(Hermitian(Σ + 1e-6 * I(p)))
            samples[i, :] = μ .+ Σ_chol.L * randn(rng, p)
        catch
            samples[i, :] = μ .+ sqrt.(diag(Σ)) .* randn(rng, p)
        end
    end

    return samples
end

"""
    bic(model::GaussianMixtureDensity, X::AbstractMatrix)

Compute Bayesian Information Criterion.

BIC = -2 log L + k log n

where k is the number of free parameters.
"""
function bic(model::GaussianMixtureDensity, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n, p = size(X)
    K = model.n_components

    # Number of parameters
    n_weights = K - 1
    n_means = K * p

    if model.covariance_type == :full
        n_cov = K * p * (p + 1) / 2
    elseif model.covariance_type == :diagonal
        n_cov = K * p
    else  # spherical
        n_cov = K
    end

    n_params = n_weights + n_means + n_cov

    ll = _log_likelihood(Float64.(X), model.weights, model.means, model.covariances)

    return -2 * ll + n_params * log(n)
end

"""
    aic(model::GaussianMixtureDensity, X::AbstractMatrix)

Compute Akaike Information Criterion.

AIC = -2 log L + 2k
"""
function aic(model::GaussianMixtureDensity, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n, p = size(X)
    K = model.n_components

    n_weights = K - 1
    n_means = K * p

    if model.covariance_type == :full
        n_cov = K * p * (p + 1) / 2
    elseif model.covariance_type == :diagonal
        n_cov = K * p
    else
        n_cov = K
    end

    n_params = n_weights + n_means + n_cov

    ll = _log_likelihood(Float64.(X), model.weights, model.means, model.covariances)

    return -2 * ll + 2 * n_params
end

"""
    select_n_components(X::AbstractMatrix; max_components=10, criterion=:bic)

Select optimal number of mixture components using information criterion.
"""
function select_n_components(X::AbstractMatrix{<:Real};
                            max_components::Int=10, criterion::Symbol=:bic)
    criterion ∈ [:bic, :aic] || throw(ArgumentError("criterion must be :bic or :aic"))

    scores = zeros(max_components)

    for k in 1:max_components
        model = GaussianMixtureDensity(n_components=k)
        fit!(model, X)

        if criterion == :bic
            scores[k] = bic(model, X)
        else
            scores[k] = aic(model, X)
        end
    end

    opt_k = argmin(scores)
    return (n_components=opt_k, scores=scores)
end

# Accessor functions
is_fitted(model::GaussianMixtureDensity) = model.fitted

function Base.show(io::IO, model::GaussianMixtureDensity)
    if model.fitted
        print(io, "GaussianMixtureDensity(K=$(model.n_components), " *
                  "cov=$(model.covariance_type), LL=$(round(model.log_likelihood, digits=2)))")
    else
        print(io, "GaussianMixtureDensity(K=$(model.n_components), not fitted)")
    end
end

export GaussianMixtureDensity, bic, aic, select_n_components
