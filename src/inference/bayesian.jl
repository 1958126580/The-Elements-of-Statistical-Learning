# ==============================================================================
# Bayesian Methods (ESL Section 8.4)
# ==============================================================================
#
# Bayesian approaches to statistical learning including posterior inference,
# model comparison, and Bayesian model averaging.
#
# Reference: ESL Section 8.4 - Relationship Between Bootstrap and Bayesian Inference
# ==============================================================================

"""
    BayesianLinearRegression

Bayesian linear regression with conjugate normal-inverse-gamma prior.

From ESL: Bayesian regression places a prior on the parameters and
computes the posterior distribution:
    p(β, σ² | y, X) ∝ p(y | X, β, σ²) p(β | σ²) p(σ²)

With conjugate priors, the posterior has a closed form.

# Prior specification
- β | σ² ~ N(β₀, σ² Σ₀)
- σ² ~ Inv-Gamma(ν₀/2, ν₀σ₀²/2)

# Fields
- `β₀::Vector{Float64}`: Prior mean for β
- `Σ₀_inv::Matrix{Float64}`: Prior precision for β (inverse of prior covariance / σ²)
- `ν₀::Float64`: Prior degrees of freedom for σ²
- `σ₀²::Float64`: Prior scale for σ²
- `posterior_mean::Vector{Float64}`: Posterior mean of β
- `posterior_cov::Matrix{Float64}`: Posterior covariance of β
- `posterior_ν::Float64`: Posterior df for σ²
- `posterior_s²::Float64`: Posterior scale for σ²
"""
mutable struct BayesianLinearRegression <: RegressionModel{Float64}
    # Prior parameters
    β₀::Vector{Float64}
    Σ₀_inv::Matrix{Float64}
    ν₀::Float64
    σ₀²::Float64

    # Posterior parameters
    posterior_mean::Vector{Float64}
    posterior_cov::Matrix{Float64}
    posterior_ν::Float64
    posterior_s²::Float64

    # Data
    X::Matrix{Float64}
    y::Vector{Float64}
    fitted::Bool
    n_features::Int

    function BayesianLinearRegression(; β₀::Vector{Float64}=Float64[],
                                     prior_precision::Float64=0.01,
                                     ν₀::Float64=1.0, σ₀²::Float64=1.0)
        new(β₀, Matrix{Float64}(undef, 0, 0) .* prior_precision, ν₀, σ₀²,
            Float64[], Matrix{Float64}(undef, 0, 0), 0.0, 0.0,
            Matrix{Float64}(undef, 0, 0), Float64[], false, 0)
    end
end

function fit!(model::BayesianLinearRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    model.X = Float64.(X)
    model.y = Float64.(y)
    model.n_features = p

    # Default prior if not specified
    if isempty(model.β₀)
        model.β₀ = zeros(p)
        model.Σ₀_inv = 0.01 * I(p)  # Weak prior
    end

    # Posterior calculations (conjugate update)
    XtX = X' * X
    Xty = X' * y

    # Posterior precision
    Σ_n_inv = model.Σ₀_inv + XtX
    model.posterior_cov = inv(Σ_n_inv)

    # Posterior mean
    model.posterior_mean = model.posterior_cov * (model.Σ₀_inv * model.β₀ + Xty)

    # Posterior for σ²
    model.posterior_ν = model.ν₀ + n

    # Posterior scale
    β_n = model.posterior_mean
    residuals = y - X * β_n
    rss = sum(residuals.^2)
    prior_contribution = (model.β₀ - β_n)' * model.Σ₀_inv * (model.β₀ - β_n)
    model.posterior_s² = (model.ν₀ * model.σ₀² + rss + prior_contribution) / model.posterior_ν

    model.fitted = true
    return model
end

function predict(model::BayesianLinearRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return X_new * model.posterior_mean
end

"""
    predict_distribution(model::BayesianLinearRegression, X_new::AbstractMatrix)

Get predictive distribution (mean and variance) at new points.

The predictive distribution is a t-distribution:
    y_new | y, X ~ t_{ν_n}(X_new β_n, s_n² (I + X_new Σ_n X_new'))
"""
function predict_distribution(model::BayesianLinearRegression,
                             X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    pred_mean = X_new * model.posterior_mean

    # Predictive variance
    pred_var = zeros(m)
    for i in 1:m
        x = X_new[i, :]
        pred_var[i] = model.posterior_s² * (1 + dot(x, model.posterior_cov * x))
    end

    return (mean=pred_mean, variance=pred_var, df=model.posterior_ν)
end

"""
    credible_interval(model::BayesianLinearRegression, coef_idx::Int; level=0.95)

Compute credible interval for a coefficient.
"""
function credible_interval(model::BayesianLinearRegression, coef_idx::Int;
                          level::Float64=0.95)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    α = 1 - level
    mean = model.posterior_mean[coef_idx]
    var = model.posterior_cov[coef_idx, coef_idx] * model.posterior_s²

    # t-distribution quantile
    t_crit = quantile(TDist(model.posterior_ν), 1 - α/2)
    se = sqrt(var)

    lower = mean - t_crit * se
    upper = mean + t_crit * se

    return (mean=mean, lower=lower, upper=upper, level=level)
end

"""
    log_marginal_likelihood(model::BayesianLinearRegression)

Compute log marginal likelihood (model evidence).

Used for Bayesian model comparison:
    log p(y|X) = ∫ p(y|X,β,σ²) p(β|σ²) p(σ²) dβ dσ²

Higher values indicate better model fit, penalized by complexity.
"""
function log_marginal_likelihood(model::BayesianLinearRegression)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.y)
    p = model.n_features

    # Log marginal likelihood for conjugate normal model
    # This is a simplified version

    term1 = -n/2 * log(2π)
    term2 = 0.5 * logdet(model.Σ₀_inv) - 0.5 * logdet(model.Σ₀_inv + model.X' * model.X)
    term3 = loggamma(model.posterior_ν/2) - loggamma(model.ν₀/2)
    term4 = (model.ν₀/2) * log(model.ν₀ * model.σ₀²) -
            (model.posterior_ν/2) * log(model.posterior_ν * model.posterior_s²)

    return term1 + term2 + term3 + term4
end

"""
    BayesianModelAveraging

Bayesian model averaging over a set of candidate models.

From ESL Section 8.4: BMA combines predictions from multiple models
weighted by their posterior probabilities:
    p(y_new | y) = ∑ₘ p(y_new | M_m, y) p(M_m | y)

where p(M_m | y) ∝ p(y | M_m) p(M_m).
"""
mutable struct BayesianModelAveraging
    models::Vector{Any}
    log_marginal_likelihoods::Vector{Float64}
    posterior_probs::Vector{Float64}
    prior_probs::Vector{Float64}

    BayesianModelAveraging() = new(Any[], Float64[], Float64[], Float64[])
end

"""
    fit!(bma::BayesianModelAveraging, models::AbstractVector,
        X::AbstractMatrix, y::AbstractVector; prior_probs=nothing)

Fit Bayesian model averaging.
"""
function fit!(bma::BayesianModelAveraging, models::AbstractVector,
             X::AbstractMatrix, y::AbstractVector;
             prior_probs::Union{Nothing, AbstractVector}=nothing)
    K = length(models)

    if prior_probs === nothing
        bma.prior_probs = fill(1/K, K)
    else
        bma.prior_probs = prior_probs
    end

    bma.models = Any[]
    bma.log_marginal_likelihoods = zeros(K)

    for (k, model) in enumerate(models)
        fitted_model = deepcopy(model)
        fit!(fitted_model, X, y)
        push!(bma.models, fitted_model)

        # Compute marginal likelihood if available
        if hasmethod(log_marginal_likelihood, (typeof(fitted_model),))
            bma.log_marginal_likelihoods[k] = log_marginal_likelihood(fitted_model)
        else
            # Approximate using BIC
            ŷ = predict(fitted_model, X)
            n = length(y)
            rss = sum((y .- ŷ).^2)
            df = hasmethod(effective_df, (typeof(fitted_model),)) ?
                 effective_df(fitted_model) : size(X, 2)
            bma.log_marginal_likelihoods[k] = -n/2 * log(rss/n) - df/2 * log(n)
        end
    end

    # Compute posterior probabilities
    log_priors = log.(bma.prior_probs)
    log_unnorm = bma.log_marginal_likelihoods .+ log_priors

    max_log = maximum(log_unnorm)
    bma.posterior_probs = exp.(log_unnorm .- max_log)
    bma.posterior_probs ./= sum(bma.posterior_probs)

    return bma
end

function predict(bma::BayesianModelAveraging, X_new::AbstractMatrix)
    K = length(bma.models)
    n = size(X_new, 1)
    predictions = zeros(n)

    for k in 1:K
        predictions .+= bma.posterior_probs[k] .* predict(bma.models[k], X_new)
    end

    return predictions
end

"""
    predict_distribution(bma::BayesianModelAveraging, X_new::AbstractMatrix)

Predictive distribution accounting for model uncertainty.
"""
function predict_distribution(bma::BayesianModelAveraging, X_new::AbstractMatrix)
    K = length(bma.models)
    n = size(X_new, 1)

    # Weighted predictions
    mean_pred = zeros(n)
    var_pred = zeros(n)

    model_means = zeros(n, K)
    model_vars = zeros(n, K)

    for k in 1:K
        model_means[:, k] = predict(bma.models[k], X_new)

        # Estimate variance if available
        if hasmethod(predict_distribution, (typeof(bma.models[k]), typeof(X_new)))
            dist = predict_distribution(bma.models[k], X_new)
            model_vars[:, k] = dist.variance
        else
            model_vars[:, k] .= 1.0  # Default
        end
    end

    # BMA mean
    for k in 1:K
        mean_pred .+= bma.posterior_probs[k] .* model_means[:, k]
    end

    # BMA variance (includes model uncertainty)
    for k in 1:K
        var_pred .+= bma.posterior_probs[k] .* (model_vars[:, k] .+ model_means[:, k].^2)
    end
    var_pred .-= mean_pred.^2

    return (mean=mean_pred, variance=var_pred)
end

"""
    bayes_factor(model1, model2, X::AbstractMatrix, y::AbstractVector)

Compute Bayes factor for model comparison.

BF₁₂ = p(y|M₁) / p(y|M₂)

- BF > 1: evidence for model 1
- BF < 1: evidence for model 2
- |log BF| > 3: strong evidence
"""
function bayes_factor(model1, model2, X::AbstractMatrix, y::AbstractVector)
    m1 = deepcopy(model1)
    m2 = deepcopy(model2)

    fit!(m1, X, y)
    fit!(m2, X, y)

    log_ml1 = log_marginal_likelihood(m1)
    log_ml2 = log_marginal_likelihood(m2)

    log_bf = log_ml1 - log_ml2

    return (bayes_factor=exp(log_bf), log_bayes_factor=log_bf,
            model1_log_ml=log_ml1, model2_log_ml=log_ml2)
end

"""
    jeffreys_scale(log_bf::Real)

Interpret Bayes factor using Jeffreys' scale.
"""
function jeffreys_scale(log_bf::Real)
    abs_log_bf = abs(log_bf)

    if abs_log_bf < log(3)
        strength = "barely worth mentioning"
    elseif abs_log_bf < log(10)
        strength = "substantial"
    elseif abs_log_bf < log(30)
        strength = "strong"
    elseif abs_log_bf < log(100)
        strength = "very strong"
    else
        strength = "decisive"
    end

    direction = log_bf > 0 ? "model 1" : "model 2"

    return "Evidence for $direction is $strength (log BF = $(round(log_bf, digits=2)))"
end

# Accessor functions
coef(model::BayesianLinearRegression) = model.posterior_mean
is_fitted(model::BayesianLinearRegression) = model.fitted

function Base.show(io::IO, model::BayesianLinearRegression)
    if model.fitted
        p = model.n_features
        print(io, "BayesianLinearRegression(p=$p, posterior_df=$(model.posterior_ν))")
    else
        print(io, "BayesianLinearRegression(not fitted)")
    end
end

export BayesianLinearRegression, BayesianModelAveraging
export predict_distribution, credible_interval, log_marginal_likelihood
export bayes_factor, jeffreys_scale
