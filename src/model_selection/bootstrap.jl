# ==============================================================================
# Bootstrap Methods for Model Assessment (ESL Section 7.11)
# ==============================================================================
#
# Bootstrap resampling methods for estimating prediction error and
# model uncertainty.
#
# Reference: ESL Section 7.11 - Bootstrap Methods
# ==============================================================================

"""
    BootstrapResult

Result of bootstrap estimation.

Contains bootstrap samples, original estimate, and derived statistics.
"""
struct BootstrapResult
    original_estimate::Float64
    bootstrap_estimates::Vector{Float64}
    mean::Float64
    std_error::Float64
    bias::Float64
    ci_lower::Float64
    ci_upper::Float64
    ci_level::Float64
end

"""
    bootstrap_estimate(statistic, X::AbstractMatrix, y::AbstractVector;
                      n_bootstrap=200, ci_level=0.95, rng=Random.GLOBAL_RNG)

Bootstrap estimation of a statistic with confidence intervals.

From ESL Section 7.11: Bootstrap generates B datasets by sampling with
replacement from the original data. The standard error of a statistic θ̂
is estimated as:
    σ̂_boot = √[(1/(B-1))∑(θ̂ᵇ - θ̂̄)²]

# Arguments
- `statistic`: Function (X, y) → scalar
- `n_bootstrap`: Number of bootstrap samples
- `ci_level`: Confidence interval level (default 0.95)
"""
function bootstrap_estimate(statistic::Function,
                           X::AbstractMatrix, y::AbstractVector;
                           n_bootstrap::Int=200, ci_level::Float64=0.95,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)

    # Original estimate
    original = statistic(X, y)

    # Bootstrap samples
    estimates = zeros(n_bootstrap)

    for b in 1:n_bootstrap
        boot_idx = rand(rng, 1:n, n)
        estimates[b] = statistic(X[boot_idx, :], y[boot_idx])
    end

    # Statistics
    mean_est = mean(estimates)
    std_est = std(estimates)
    bias = mean_est - original

    # Percentile confidence interval
    α = (1 - ci_level) / 2
    ci_lower = quantile(estimates, α)
    ci_upper = quantile(estimates, 1 - α)

    return BootstrapResult(original, estimates, mean_est, std_est,
                          bias, ci_lower, ci_upper, ci_level)
end

"""
    bootstrap_632(model_constructor, X::AbstractMatrix, y::AbstractVector;
                 n_bootstrap=200, metric=mse, rng=Random.GLOBAL_RNG)

Bootstrap .632 estimator of prediction error.

From ESL Section 7.11: The .632 estimator corrects for the optimistic bias
of training error:

    Err̂⁽⁰·⁶³²⁾ = 0.368 × err̄ + 0.632 × Err̂⁽¹⁾

where:
- err̄ is the training error
- Err̂⁽¹⁾ is the leave-one-out bootstrap estimate

The factor 0.632 comes from the probability that any observation appears
in a bootstrap sample: 1 - (1-1/n)ⁿ ≈ 1 - e⁻¹ ≈ 0.632.
"""
function bootstrap_632(model_constructor::Function,
                      X::AbstractMatrix, y::AbstractVector;
                      n_bootstrap::Int=200, metric::Function=mse,
                      rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)

    # Track out-of-bag predictions for each observation
    oob_predictions = [Float64[] for _ in 1:n]
    train_errors = Float64[]

    for b in 1:n_bootstrap
        # Bootstrap sample
        boot_idx = rand(rng, 1:n, n)
        oob_idx = setdiff(1:n, boot_idx)

        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]

        # Fit model
        model = model_constructor()
        fit!(model, X_boot, y_boot)

        # Training error
        ŷ_train = predict(model, X_boot)
        push!(train_errors, metric(y_boot, ŷ_train))

        # Out-of-bag predictions
        if !isempty(oob_idx)
            ŷ_oob = predict(model, X[oob_idx, :])
            for (i, idx) in enumerate(oob_idx)
                push!(oob_predictions[idx], ŷ_oob[i])
            end
        end
    end

    # Leave-one-out bootstrap error
    loo_errors = Float64[]
    for i in 1:n
        if !isempty(oob_predictions[i])
            mean_pred = mean(oob_predictions[i])
            if eltype(y) <: Integer
                # Classification: majority vote
                push!(loo_errors, mean_pred != y[i] ? 1.0 : 0.0)
            else
                push!(loo_errors, (y[i] - mean_pred)^2)
            end
        end
    end

    err_bar = mean(train_errors)  # Average training error
    err_1 = mean(loo_errors)      # Leave-one-out bootstrap error

    # .632 estimator
    err_632 = 0.368 * err_bar + 0.632 * err_1

    return (error_632=err_632, train_error=err_bar, loo_error=err_1,
            n_bootstrap=n_bootstrap)
end

"""
    bootstrap_632plus(model_constructor, X::AbstractMatrix, y::AbstractVector;
                     n_bootstrap=200, metric=mse, rng=Random.GLOBAL_RNG)

Bootstrap .632+ estimator with correction for overfitting.

From ESL: The .632+ estimator adjusts for cases where models severely overfit:

    Err̂⁽⁰·⁶³²⁺⁾ = (1-ŵ) × err̄ + ŵ × Err̂⁽¹⁾

where ŵ = 0.632 / (1 - 0.368 × R̂) and R̂ measures relative overfitting.
"""
function bootstrap_632plus(model_constructor::Function,
                          X::AbstractMatrix, y::AbstractVector;
                          n_bootstrap::Int=200, metric::Function=mse,
                          rng::AbstractRNG=Random.GLOBAL_RNG)
    result_632 = bootstrap_632(model_constructor, X, y;
                              n_bootstrap=n_bootstrap, metric=metric, rng=rng)

    err_bar = result_632.train_error
    err_1 = result_632.loo_error

    # No-information error rate (random predictions)
    if eltype(y) <: Integer
        # Classification: sum of misclassification probabilities
        classes = unique(y)
        p = [mean(y .== c) for c in classes]
        γ̂ = sum(p .* (1 .- p))  # Expected error with random labels
    else
        # Regression: variance of y
        γ̂ = var(y)
    end

    # Relative overfitting rate
    R̂ = (err_1 - err_bar) / (γ̂ - err_bar)
    R̂ = clamp(R̂, 0.0, 1.0)

    # Weight
    ŵ = 0.632 / (1 - 0.368 * R̂)

    # .632+ estimator
    err_632plus = (1 - ŵ) * err_bar + ŵ * err_1

    return (error_632plus=err_632plus, error_632=result_632.error_632,
            train_error=err_bar, loo_error=err_1, R=R̂, weight=ŵ)
end

"""
    bootstrap_optimism(model_constructor, X::AbstractMatrix, y::AbstractVector;
                      n_bootstrap=200, metric=mse, rng=Random.GLOBAL_RNG)

Estimate prediction error via bootstrap estimate of optimism.

From ESL: An alternative bootstrap approach estimates the optimism directly:
    op̂ = (1/B)∑[Errᵇ(X*, y*) - errᵇ]

where Errᵇ tests on original data and errᵇ is training error on bootstrap sample.
"""
function bootstrap_optimism(model_constructor::Function,
                           X::AbstractMatrix, y::AbstractVector;
                           n_bootstrap::Int=200, metric::Function=mse,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    optimisms = Float64[]

    for b in 1:n_bootstrap
        # Bootstrap sample
        boot_idx = rand(rng, 1:n, n)
        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]

        # Fit model on bootstrap sample
        model = model_constructor()
        fit!(model, X_boot, y_boot)

        # Training error (on bootstrap sample)
        ŷ_train = predict(model, X_boot)
        err_train = metric(y_boot, ŷ_train)

        # Test error (on original data)
        ŷ_orig = predict(model, X)
        err_test = metric(y, ŷ_orig)

        push!(optimisms, err_test - err_train)
    end

    # Average optimism
    avg_optimism = mean(optimisms)

    # Training error on original data
    model = model_constructor()
    fit!(model, X, y)
    ŷ = predict(model, X)
    train_error = metric(y, ŷ)

    # Corrected error estimate
    corrected_error = train_error + avg_optimism

    return (error=corrected_error, train_error=train_error,
            optimism=avg_optimism, optimism_samples=optimisms)
end

"""
    parametric_bootstrap(model, X::AbstractMatrix, y::AbstractVector,
                        test_statistic::Function;
                        n_bootstrap=1000, rng=Random.GLOBAL_RNG)

Parametric bootstrap using the fitted model to generate data.

Unlike the non-parametric bootstrap, generates new data from the fitted
model's assumed distribution.
"""
function parametric_bootstrap(model, X::AbstractMatrix, y::AbstractVector,
                             test_statistic::Function;
                             n_bootstrap::Int=1000,
                             rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)

    # Fit model
    fit!(model, X, y)
    ŷ = predict(model, X)
    residuals = y .- ŷ
    σ̂ = std(residuals)

    # Original statistic
    original = test_statistic(model, X, y)

    # Bootstrap
    estimates = zeros(n_bootstrap)

    for b in 1:n_bootstrap
        # Generate new y from fitted model + noise
        y_star = ŷ .+ σ̂ .* randn(rng, n)

        # Refit
        model_star = deepcopy(model)
        fit!(model_star, X, y_star)

        estimates[b] = test_statistic(model_star, X, y_star)
    end

    return BootstrapResult(original, estimates, mean(estimates), std(estimates),
                          mean(estimates) - original,
                          quantile(estimates, 0.025), quantile(estimates, 0.975), 0.95)
end

"""
    wild_bootstrap(model, X::AbstractMatrix, y::AbstractVector,
                  test_statistic::Function;
                  n_bootstrap=1000, rng=Random.GLOBAL_RNG)

Wild bootstrap for heteroscedastic errors.

Preserves the heteroscedasticity structure by resampling residuals
with random signs/weights rather than from a common distribution.
"""
function wild_bootstrap(model, X::AbstractMatrix, y::AbstractVector,
                       test_statistic::Function;
                       n_bootstrap::Int=1000,
                       rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)

    # Fit model
    fit!(model, X, y)
    ŷ = predict(model, X)
    residuals = y .- ŷ

    # Original statistic
    original = test_statistic(model, X, y)

    estimates = zeros(n_bootstrap)

    for b in 1:n_bootstrap
        # Rademacher weights: ±1 with probability 0.5
        weights = rand(rng, [-1.0, 1.0], n)

        # New residuals with preserved magnitude but random sign
        y_star = ŷ .+ residuals .* weights

        # Refit
        model_star = deepcopy(model)
        fit!(model_star, X, y_star)

        estimates[b] = test_statistic(model_star, X, y_star)
    end

    return BootstrapResult(original, estimates, mean(estimates), std(estimates),
                          mean(estimates) - original,
                          quantile(estimates, 0.025), quantile(estimates, 0.975), 0.95)
end

export BootstrapResult, bootstrap_estimate
export bootstrap_632, bootstrap_632plus, bootstrap_optimism
export parametric_bootstrap, wild_bootstrap
