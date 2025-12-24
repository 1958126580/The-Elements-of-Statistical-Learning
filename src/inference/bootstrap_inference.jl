# ==============================================================================
# Bootstrap Inference (ESL Section 8.2)
# ==============================================================================
#
# Bootstrap methods for statistical inference, confidence intervals,
# and hypothesis testing.
#
# Reference: ESL Section 8.2 - The Bootstrap and Maximum Likelihood Methods
# ==============================================================================

"""
    BootstrapConfidenceInterval

Result of bootstrap confidence interval computation.
"""
struct BootstrapConfidenceInterval
    estimate::Float64
    lower::Float64
    upper::Float64
    level::Float64
    method::Symbol
    bootstrap_samples::Vector{Float64}
end

"""
    bootstrap_percentile_ci(statistic::Function, X::AbstractMatrix, y::AbstractVector;
                           n_bootstrap=1000, α=0.05, rng=Random.GLOBAL_RNG)

Compute percentile bootstrap confidence interval.

From ESL Section 8.2: The percentile interval uses quantiles of the
bootstrap distribution directly:
    [θ̂*_(α/2), θ̂*_(1-α/2)]

Simple but can be biased for small samples.
"""
function bootstrap_percentile_ci(statistic::Function,
                                X::AbstractMatrix, y::AbstractVector;
                                n_bootstrap::Int=1000, α::Float64=0.05,
                                rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    original = statistic(X, y)

    # Bootstrap samples
    samples = zeros(n_bootstrap)
    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        samples[b] = statistic(X[boot_idx, :], y[boot_idx])
    end

    lower = quantile(samples, α/2)
    upper = quantile(samples, 1 - α/2)

    return BootstrapConfidenceInterval(original, lower, upper, 1-α, :percentile, samples)
end

"""
    bootstrap_basic_ci(statistic::Function, X::AbstractMatrix, y::AbstractVector;
                      n_bootstrap=1000, α=0.05, rng=Random.GLOBAL_RNG)

Compute basic (pivotal) bootstrap confidence interval.

Uses the bootstrap distribution of (θ̂* - θ̂) to construct:
    [2θ̂ - θ̂*_(1-α/2), 2θ̂ - θ̂*_(α/2)]

Corrects for bias relative to percentile method.
"""
function bootstrap_basic_ci(statistic::Function,
                           X::AbstractMatrix, y::AbstractVector;
                           n_bootstrap::Int=1000, α::Float64=0.05,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    original = statistic(X, y)

    samples = zeros(n_bootstrap)
    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        samples[b] = statistic(X[boot_idx, :], y[boot_idx])
    end

    q_lower = quantile(samples, α/2)
    q_upper = quantile(samples, 1 - α/2)

    # Pivotal inversion
    lower = 2 * original - q_upper
    upper = 2 * original - q_lower

    return BootstrapConfidenceInterval(original, lower, upper, 1-α, :basic, samples)
end

"""
    bootstrap_bca_ci(statistic::Function, X::AbstractMatrix, y::AbstractVector;
                    n_bootstrap=1000, α=0.05, rng=Random.GLOBAL_RNG)

Compute BCa (bias-corrected and accelerated) bootstrap confidence interval.

From ESL Section 8.2: BCa is the most accurate bootstrap CI method,
correcting for both bias and skewness:

    [θ̂*_(α₁), θ̂*_(α₂)]

where α₁, α₂ are adjusted quantiles based on:
- z₀: bias correction (proportion of bootstrap samples < θ̂)
- a: acceleration (measures skewness via jackknife)
"""
function bootstrap_bca_ci(statistic::Function,
                         X::AbstractMatrix, y::AbstractVector;
                         n_bootstrap::Int=1000, α::Float64=0.05,
                         rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    original = statistic(X, y)

    # Bootstrap samples
    samples = zeros(n_bootstrap)
    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        samples[b] = statistic(X[boot_idx, :], y[boot_idx])
    end

    # Bias correction: z₀ = Φ⁻¹(proportion of samples < original)
    prop_less = mean(samples .< original)
    prop_less = clamp(prop_less, 0.001, 0.999)  # Prevent Inf
    z0 = quantile(Normal(), prop_less)

    # Acceleration: estimated from jackknife
    jackknife_vals = zeros(n)
    for i in 1:n
        # Leave-one-out
        mask = trues(n)
        mask[i] = false
        jackknife_vals[i] = statistic(X[mask, :], y[mask])
    end

    θ_dot = mean(jackknife_vals)
    num = sum((θ_dot .- jackknife_vals).^3)
    den = 6 * (sum((θ_dot .- jackknife_vals).^2))^(3/2)
    a = den > 0 ? num / den : 0.0

    # Adjusted quantiles
    z_α_lower = quantile(Normal(), α/2)
    z_α_upper = quantile(Normal(), 1 - α/2)

    α1 = cdf(Normal(), z0 + (z0 + z_α_lower) / (1 - a * (z0 + z_α_lower)))
    α2 = cdf(Normal(), z0 + (z0 + z_α_upper) / (1 - a * (z0 + z_α_upper)))

    # Clamp to valid range
    α1 = clamp(α1, 0.001, 0.999)
    α2 = clamp(α2, 0.001, 0.999)

    lower = quantile(samples, α1)
    upper = quantile(samples, α2)

    return BootstrapConfidenceInterval(original, lower, upper, 1-α, :bca, samples)
end

"""
    bootstrap_t_ci(statistic::Function, se_estimator::Function,
                  X::AbstractMatrix, y::AbstractVector;
                  n_bootstrap=1000, α=0.05, rng=Random.GLOBAL_RNG)

Compute studentized (bootstrap-t) confidence interval.

Uses the bootstrap distribution of the t-statistic:
    t* = (θ̂* - θ̂) / se(θ̂*)

Most accurate for symmetric pivotal statistics.
"""
function bootstrap_t_ci(statistic::Function, se_estimator::Function,
                       X::AbstractMatrix, y::AbstractVector;
                       n_bootstrap::Int=1000, α::Float64=0.05,
                       rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    original = statistic(X, y)
    original_se = se_estimator(X, y)

    # Bootstrap t-values
    t_samples = zeros(n_bootstrap)

    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]

        θ_boot = statistic(X_boot, y_boot)
        se_boot = se_estimator(X_boot, y_boot)

        t_samples[b] = se_boot > 0 ? (θ_boot - original) / se_boot : 0.0
    end

    # Quantiles of t-distribution
    t_lower = quantile(t_samples, α/2)
    t_upper = quantile(t_samples, 1 - α/2)

    # CI using t-quantiles
    lower = original - t_upper * original_se
    upper = original - t_lower * original_se

    return BootstrapConfidenceInterval(original, lower, upper, 1-α, :studentized, t_samples)
end

"""
    bootstrap_hypothesis_test(X::AbstractMatrix, y::AbstractVector,
                             statistic::Function, null_value::Real=0.0;
                             n_bootstrap=1000, rng=Random.GLOBAL_RNG)

Bootstrap hypothesis test.

Tests H₀: θ = null_value vs H₁: θ ≠ null_value using the bootstrap.
"""
function bootstrap_hypothesis_test(X::AbstractMatrix, y::AbstractVector,
                                  statistic::Function, null_value::Real=0.0;
                                  n_bootstrap::Int=1000,
                                  rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    observed = statistic(X, y)

    # Center data at null hypothesis (for proper null distribution)
    # This is approximate and depends on the statistic

    # Bootstrap under null
    samples = zeros(n_bootstrap)
    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        samples[b] = statistic(X[boot_idx, :], y[boot_idx])
    end

    # Center bootstrap samples
    samples_centered = samples .- mean(samples) .+ null_value

    # Two-sided p-value
    test_stat = abs(observed - null_value)
    p_value = mean(abs.(samples_centered .- null_value) .≥ test_stat)

    return (observed=observed, null_value=null_value, p_value=p_value,
            bootstrap_samples=samples)
end

"""
    bootstrap_coefficient_inference(model_constructor, X::AbstractMatrix, y::AbstractVector;
                                   n_bootstrap=1000, α=0.05, rng=Random.GLOBAL_RNG)

Bootstrap inference for all model coefficients.

Returns confidence intervals and p-values for each coefficient.
"""
function bootstrap_coefficient_inference(model_constructor::Function,
                                        X::AbstractMatrix, y::AbstractVector;
                                        n_bootstrap::Int=1000, α::Float64=0.05,
                                        rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)

    # Fit original model
    model = model_constructor()
    fit!(model, X, y)
    original_coefs = coef(model)

    # Bootstrap coefficients
    boot_coefs = zeros(n_bootstrap, p)

    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        model_boot = model_constructor()
        fit!(model_boot, X[boot_idx, :], y[boot_idx])
        boot_coefs[b, :] = coef(model_boot)
    end

    # Compute CIs and p-values for each coefficient
    results = []

    for j in 1:p
        samples = boot_coefs[:, j]
        mean_coef = mean(samples)
        se_coef = std(samples)

        lower = quantile(samples, α/2)
        upper = quantile(samples, 1 - α/2)

        # Two-sided p-value (test H₀: βⱼ = 0)
        centered = samples .- mean_coef
        p_value = mean(abs.(centered) .≥ abs(original_coefs[j] - mean_coef))

        push!(results, (
            coefficient=j,
            estimate=original_coefs[j],
            se=se_coef,
            ci_lower=lower,
            ci_upper=upper,
            p_value=p_value
        ))
    end

    return results
end

"""
    residual_bootstrap_inference(model, X::AbstractMatrix, y::AbstractVector;
                                n_bootstrap=1000, α=0.05, rng=Random.GLOBAL_RNG)

Bootstrap inference by resampling residuals.

Preserves the design matrix X while resampling residuals:
    y* = Xβ̂ + ε*

where ε* are sampled from the centered residuals.
"""
function residual_bootstrap_inference(model, X::AbstractMatrix, y::AbstractVector;
                                     n_bootstrap::Int=1000, α::Float64=0.05,
                                     rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)

    # Fit original model
    fit!(model, X, y)
    ŷ = predict(model, X)
    residuals = y .- ŷ
    residuals_centered = residuals .- mean(residuals)

    original_coefs = coef(model)

    # Bootstrap by resampling residuals
    boot_coefs = zeros(n_bootstrap, p)

    for b in 1:n_bootstrap
        # Resample residuals
        resid_idx = rand(rng, 1:n, n)
        y_boot = ŷ .+ residuals_centered[resid_idx]

        model_boot = deepcopy(model)
        fit!(model_boot, X, y_boot)
        boot_coefs[b, :] = coef(model_boot)
    end

    # Compute statistics
    results = []
    for j in 1:p
        samples = boot_coefs[:, j]
        se = std(samples)
        lower = quantile(samples, α/2)
        upper = quantile(samples, 1 - α/2)

        push!(results, (
            coefficient=j,
            estimate=original_coefs[j],
            se=se,
            ci_lower=lower,
            ci_upper=upper
        ))
    end

    return results
end

export BootstrapConfidenceInterval
export bootstrap_percentile_ci, bootstrap_basic_ci, bootstrap_bca_ci, bootstrap_t_ci
export bootstrap_hypothesis_test, bootstrap_coefficient_inference
export residual_bootstrap_inference
