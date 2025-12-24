# ==============================================================================
# Information Criteria (ESL Section 7.5-7.7)
# ==============================================================================
#
# Model selection criteria based on penalized likelihood.
#
# Reference: ESL Section 7.5-7.7 - Estimates of In-Sample Prediction Error
# ==============================================================================

"""
    InformationCriteria

Collection of information criteria for model selection.

From ESL: Information criteria estimate expected test error by adding a
complexity penalty to training error:
    IC = Training Error + Complexity Penalty
"""
struct InformationCriteria
    aic::Float64
    bic::Float64
    aicc::Float64
    cp::Float64
    n::Int
    df::Float64
    rss::Float64
    σ²::Float64
end

"""
    compute_information_criteria(y::AbstractVector, ŷ::AbstractVector, df::Real;
                                σ²=nothing)

Compute AIC, BIC, AICc, and Mallows' Cp.

# Arguments
- `y`: Observed responses
- `ŷ`: Predicted values
- `df`: Degrees of freedom (effective number of parameters)
- `σ²`: Known or estimated noise variance (if nothing, estimated from residuals)

# Criteria

## AIC (Akaike Information Criterion)
From ESL Section 7.5: Estimates Kullback-Leibler distance to true model:
    AIC = -2 log L + 2d

For Gaussian errors with known variance:
    AIC = RSS/σ² + 2d

## BIC (Bayesian Information Criterion)
From ESL Section 7.7: Derives from Bayesian model comparison:
    BIC = -2 log L + d log(n)

More heavily penalizes complexity than AIC.

## AICc (Corrected AIC)
Finite-sample correction for AIC:
    AICc = AIC + 2d(d+1)/(n-d-1)

## Mallows' Cp
From ESL Section 7.5:
    Cp = RSS/σ² + 2d - n

Unbiased estimate of prediction error if σ² is known.
"""
function compute_information_criteria(y::AbstractVector, ŷ::AbstractVector,
                                     df::Real; σ²::Union{Nothing, Real}=nothing)
    n = length(y)
    residuals = y .- ŷ
    rss = sum(residuals.^2)

    # Estimate σ² if not provided
    if σ² === nothing
        # Use residual variance with df correction
        σ² = rss / max(n - df, 1)
    end
    σ² = max(σ², 1e-10)  # Prevent division by zero

    # AIC: -2 log L + 2d
    # For Gaussian: -2 log L = n log(2π) + n log(σ²) + RSS/σ²
    # Simplified (dropping constants): AIC ∝ n log(RSS/n) + 2d
    aic = n * log(rss / n) + 2 * df

    # BIC: -2 log L + d log(n)
    bic = n * log(rss / n) + df * log(n)

    # AICc: corrected AIC for finite samples
    if n - df - 1 > 0
        aicc = aic + 2 * df * (df + 1) / (n - df - 1)
    else
        aicc = Inf
    end

    # Mallows' Cp
    cp = rss / σ² + 2 * df - n

    return InformationCriteria(aic, bic, aicc, cp, n, Float64(df), rss, Float64(σ²))
end

"""
    aic(y::AbstractVector, ŷ::AbstractVector, df::Real; σ²=nothing)

Compute Akaike Information Criterion.

From ESL Equation 7.30:
    AIC = err̄ + (2d/n)σ̂²

where err̄ is training error and d is effective degrees of freedom.
"""
function aic(y::AbstractVector, ŷ::AbstractVector, df::Real;
            σ²::Union{Nothing, Real}=nothing)
    ic = compute_information_criteria(y, ŷ, df; σ²=σ²)
    return ic.aic
end

"""
    bic(y::AbstractVector, ŷ::AbstractVector, df::Real; σ²=nothing)

Compute Bayesian Information Criterion.

From ESL Section 7.7:
    BIC = err̄ + (d log(n)/n)σ̂²

BIC penalizes complex models more heavily than AIC, especially for large n.
Consistent model selector (converges to true model as n→∞) under certain conditions.
"""
function bic(y::AbstractVector, ŷ::AbstractVector, df::Real;
            σ²::Union{Nothing, Real}=nothing)
    ic = compute_information_criteria(y, ŷ, df; σ²=σ²)
    return ic.bic
end

"""
    aicc(y::AbstractVector, ŷ::AbstractVector, df::Real; σ²=nothing)

Compute corrected AIC.

The correction term addresses the positive bias of AIC in finite samples:
    AICc = AIC + 2d(d+1)/(n-d-1)

Particularly important when n/d is small.
"""
function aicc(y::AbstractVector, ŷ::AbstractVector, df::Real;
             σ²::Union{Nothing, Real}=nothing)
    ic = compute_information_criteria(y, ŷ, df; σ²=σ²)
    return ic.aicc
end

"""
    mallows_cp(y::AbstractVector, ŷ::AbstractVector, df::Real, σ²::Real)

Compute Mallows' Cp statistic.

From ESL Section 7.5: For a model with d parameters, if the model is correct:
    E[Cp] = d

Values of Cp near d indicate the model fits well without overfitting.
Values much larger than d suggest the model is missing important terms.

# Note
Requires known or estimated σ² from a larger model.
"""
function mallows_cp(y::AbstractVector, ŷ::AbstractVector, df::Real, σ²::Real)
    n = length(y)
    rss = sum((y .- ŷ).^2)
    return rss / σ² + 2 * df - n
end

"""
    select_by_criterion(models, X::AbstractMatrix, y::AbstractVector;
                       criterion=:aic, σ²=nothing)

Select best model according to information criterion.

# Arguments
- `models`: Vector of (model, df) tuples or models with known df
- `criterion`: One of :aic, :bic, :aicc, :cp
"""
function select_by_criterion(model_predictions::AbstractVector,
                            y::AbstractVector, dfs::AbstractVector;
                            criterion::Symbol=:aic,
                            σ²::Union{Nothing, Real}=nothing)
    criterion ∈ [:aic, :bic, :aicc, :cp] ||
        throw(ArgumentError("criterion must be :aic, :bic, :aicc, or :cp"))

    n_models = length(model_predictions)
    scores = zeros(n_models)

    for i in 1:n_models
        ŷ = model_predictions[i]
        df = dfs[i]

        ic = compute_information_criteria(y, ŷ, df; σ²=σ²)

        if criterion == :aic
            scores[i] = ic.aic
        elseif criterion == :bic
            scores[i] = ic.bic
        elseif criterion == :aicc
            scores[i] = ic.aicc
        else  # :cp
            scores[i] = ic.cp
        end
    end

    best_idx = argmin(scores)
    return (best_index=best_idx, scores=scores,
            best_score=scores[best_idx], criterion=criterion)
end

"""
    aic_weights(model_predictions, y::AbstractVector, dfs::AbstractVector)

Compute Akaike weights for model averaging.

From ESL: Akaike weights provide a measure of relative evidence for each model:
    wᵢ = exp(-½Δᵢ) / ∑ⱼexp(-½Δⱼ)

where Δᵢ = AICᵢ - AIC_min.

These can be interpreted as approximate posterior probabilities.
"""
function aic_weights(model_predictions::AbstractVector,
                    y::AbstractVector, dfs::AbstractVector)
    n_models = length(model_predictions)
    aics = zeros(n_models)

    for i in 1:n_models
        aics[i] = aic(y, model_predictions[i], dfs[i])
    end

    aic_min = minimum(aics)
    deltas = aics .- aic_min

    raw_weights = exp.(-0.5 .* deltas)
    weights = raw_weights ./ sum(raw_weights)

    return (weights=weights, aics=aics, deltas=deltas)
end

"""
    deviance_information_criterion(log_likelihood_samples::AbstractVector,
                                  log_likelihood_at_mean::Real)

Compute Deviance Information Criterion (DIC).

For Bayesian models with MCMC output:
    DIC = D̄ + pD

where:
- D̄ = E[-2 log L] = average deviance
- pD = D̄ - D(θ̄) = effective number of parameters
"""
function deviance_information_criterion(log_likelihood_samples::AbstractVector,
                                       log_likelihood_at_mean::Real)
    deviances = -2 .* log_likelihood_samples
    D_bar = mean(deviances)
    D_theta_bar = -2 * log_likelihood_at_mean

    pD = D_bar - D_theta_bar
    dic = D_bar + pD

    return (dic=dic, pD=pD, D_bar=D_bar)
end

"""
    waic(log_likelihood_matrix::AbstractMatrix)

Compute Widely Applicable Information Criterion.

WAIC is a fully Bayesian approach using the log pointwise predictive density:
    WAIC = -2(lppd - pWAIC)

where:
- lppd = ∑ᵢ log[(1/S)∑ₛ p(yᵢ|θˢ)]
- pWAIC = ∑ᵢ Var_s[log p(yᵢ|θˢ)]

# Arguments
- `log_likelihood_matrix`: S × n matrix where entry (s,i) is log p(yᵢ|θˢ)
"""
function waic(log_likelihood_matrix::AbstractMatrix)
    S, n = size(log_likelihood_matrix)

    # Log pointwise predictive density
    # lppd_i = log[(1/S)∑ₛ exp(log p(yᵢ|θˢ))] = logsumexp(...) - log(S)
    lppd = 0.0
    pWAIC = 0.0

    for i in 1:n
        ll_i = log_likelihood_matrix[:, i]

        # Log predictive density for point i
        max_ll = maximum(ll_i)
        lppd_i = log(mean(exp.(ll_i .- max_ll))) + max_ll
        lppd += lppd_i

        # Variance of log likelihood
        pWAIC += var(ll_i)
    end

    waic_val = -2 * (lppd - pWAIC)

    return (waic=waic_val, lppd=lppd, pWAIC=pWAIC)
end

export InformationCriteria, compute_information_criteria
export aic, bic, aicc, mallows_cp
export select_by_criterion, aic_weights
export deviance_information_criterion, waic
