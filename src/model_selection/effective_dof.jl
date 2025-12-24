# ==============================================================================
# Effective Degrees of Freedom (ESL Section 7.6)
# ==============================================================================
#
# Methods for computing and estimating effective degrees of freedom
# for various modeling approaches.
#
# Reference: ESL Section 7.6 - The Effective Number of Parameters
# ==============================================================================

"""
    effective_degrees_of_freedom(ŷ::AbstractVector, y::AbstractVector,
                                X::AbstractMatrix; method=:covariance)

Estimate effective degrees of freedom from predictions.

From ESL Section 7.6: The effective number of parameters can be defined as:
    df(ŷ) = ∑ᵢ Cov(ŷᵢ, yᵢ) / σ²

For linear smoothers ŷ = Sy, this equals tr(S).

# Methods
- `:trace`: Use trace of hat matrix (requires hat matrix)
- `:covariance`: Estimate from covariance (more general)
- `:residual`: Estimate from residual variance
"""
function effective_degrees_of_freedom(ŷ::AbstractVector, y::AbstractVector,
                                     X::AbstractMatrix;
                                     method::Symbol=:residual)
    n = length(y)

    if method == :residual
        # Estimate from residual variance
        # σ² = RSS / (n - df) → df ≈ n - RSS/σ̂²
        # Use robust estimate of σ² from large model
        rss = sum((y .- ŷ).^2)

        # Conservative estimate using all data
        p = size(X, 2)
        σ² = rss / max(n - p, 1)

        # This is a rough approximation
        df = n - rss / σ²
        return max(1.0, min(df, n - 1))

    else
        throw(ArgumentError("Unknown method: $method. Use :trace or :residual"))
    end
end

"""
    trace_effective_df(H::AbstractMatrix)

Compute effective degrees of freedom as trace of hat matrix.

For linear smoothers ŷ = Hy:
    df = tr(H)

This is exact for linear models and smoothers.
"""
function trace_effective_df(H::AbstractMatrix)
    return tr(H)
end

"""
    ridge_effective_df(X::AbstractMatrix, λ::Real)

Compute effective degrees of freedom for ridge regression.

From ESL Section 3.4.4:
    df(λ) = ∑ⱼ dⱼ² / (dⱼ² + λ)

where dⱼ are the singular values of X.
"""
function ridge_effective_df(X::AbstractMatrix, λ::Real)
    F = svd(X)
    d = F.S
    return sum(d.^2 ./ (d.^2 .+ λ))
end

"""
    smoothing_spline_effective_df(K::AbstractMatrix, λ::Real)

Compute effective degrees of freedom for smoothing spline.

For the smoother matrix S_λ = N(N'N + λΩ)⁻¹N':
    df(λ) = tr(S_λ)
"""
function smoothing_spline_effective_df(N::AbstractMatrix, Ω::AbstractMatrix, λ::Real)
    S = N * ((N' * N + λ * Ω) \ N')
    return tr(S)
end

"""
    lasso_effective_df(active_set::AbstractVector)

Approximate effective degrees of freedom for LASSO.

From Zou, Hastie, Tibshirani (2007): An unbiased estimate of LASSO df is
the number of non-zero coefficients:
    df = |{j : β̂ⱼ ≠ 0}|

This is remarkably simple compared to ridge regression.
"""
function lasso_effective_df(active_set::AbstractVector)
    return length(active_set)
end

"""
    lasso_effective_df(β::AbstractVector)

Compute effective df from coefficient vector.
"""
function lasso_effective_df(β::AbstractVector)
    return count(!=(0), β)
end

"""
    random_forest_effective_df(model, X::AbstractMatrix, y::AbstractVector;
                              n_permutations=50, rng=Random.GLOBAL_RNG)

Estimate effective degrees of freedom for random forest.

Uses a permutation-based approach since RF doesn't have a simple hat matrix:
    df ≈ n - E[RSS_perm] / σ²

where RSS_perm is RSS when y is randomly permuted.
"""
function random_forest_effective_df(model, X::AbstractMatrix, y::AbstractVector;
                                   n_permutations::Int=50,
                                   rng::AbstractRNG=Random.GLOBAL_RNG)
    n = length(y)

    # Original predictions
    ŷ = predict(model, X)
    rss_orig = sum((y .- ŷ).^2)

    # Permutation RSS (null model)
    rss_perms = zeros(n_permutations)

    for p in 1:n_permutations
        y_perm = y[randperm(rng, n)]

        # Refit on permuted data
        model_perm = deepcopy(model)
        fit!(model_perm, X, y_perm)

        ŷ_perm = predict(model_perm, X)
        rss_perms[p] = sum((y_perm .- ŷ_perm).^2)
    end

    # Estimate σ² from permuted data (no signal)
    σ²_null = mean(rss_perms) / n

    # Effective df
    df = n * (1 - rss_orig / (n * σ²_null))

    return max(1.0, min(df, n - 1))
end

"""
    stein_unbiased_risk_estimate(y::AbstractVector, ŷ::AbstractVector,
                                df::Real, σ²::Real)

Compute Stein's Unbiased Risk Estimate (SURE).

From ESL: SURE provides an unbiased estimate of prediction error:
    SURE = RSS + 2df × σ² - n × σ²

For linear models, this equals Cp × σ².
"""
function stein_unbiased_risk_estimate(y::AbstractVector, ŷ::AbstractVector,
                                     df::Real, σ²::Real)
    n = length(y)
    rss = sum((y .- ŷ).^2)
    return rss + 2 * df * σ² - n * σ²
end

"""
    degrees_of_freedom_test(H::AbstractMatrix, α::Real=0.05)

Test if degrees of freedom significantly exceeds a threshold.

Useful for testing whether additional model complexity is warranted.
"""
function degrees_of_freedom_test(H::AbstractMatrix, expected_df::Real;
                                α::Float64=0.05)
    actual_df = tr(H)

    # Asymptotic distribution: under null, approximately normal
    # This is a simplified version
    diff = actual_df - expected_df

    # p-value (two-sided)
    # Using asymptotic normal approximation
    se = sqrt(2 * expected_df)  # Simplified SE
    z = diff / se
    p_value = 2 * (1 - cdf(Normal(), abs(z)))

    return (actual_df=actual_df, expected_df=expected_df,
            difference=diff, p_value=p_value, significant=p_value < α)
end

"""
    equivalent_kernel_df(weights::AbstractMatrix)

Compute effective df from equivalent kernel weights.

For a general linear smoother with weight matrix W where
ŷᵢ = ∑ⱼ wᵢⱼ yⱼ, the effective df is tr(W).
"""
function equivalent_kernel_df(W::AbstractMatrix)
    return tr(W)
end

"""
    optimism_based_df(train_error::Real, test_error::Real, σ²::Real, n::Int)

Estimate effective df from training vs test error difference.

From ESL: The optimism is approximately 2dσ²/n, so:
    d ≈ n(test_error - train_error) / (2σ²)
"""
function optimism_based_df(train_error::Real, test_error::Real, σ²::Real, n::Int)
    optimism = test_error - train_error
    df = n * optimism / (2 * σ²)
    return max(0.0, df)
end

export effective_degrees_of_freedom, trace_effective_df
export ridge_effective_df, smoothing_spline_effective_df
export lasso_effective_df, random_forest_effective_df
export stein_unbiased_risk_estimate, degrees_of_freedom_test
export equivalent_kernel_df, optimism_based_df
