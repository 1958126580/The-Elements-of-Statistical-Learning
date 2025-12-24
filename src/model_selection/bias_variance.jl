# ==============================================================================
# Bias-Variance Tradeoff (ESL Section 7.3)
# ==============================================================================
#
# Analysis of the bias-variance decomposition of prediction error,
# fundamental to understanding model selection.
#
# Reference: ESL Section 7.3 - The Bias-Variance Decomposition
# ==============================================================================

"""
    BiasVarianceDecomposition

Result of bias-variance analysis for a prediction method.

From ESL Section 7.3: For squared error loss, the expected prediction error
at a point x₀ can be decomposed as:

    EPE(x₀) = Var(y₀) + Bias²(f̂(x₀)) + Var(f̂(x₀))
            = Irreducible Error + Bias² + Variance

# Components
- `bias²`: Squared difference between expected prediction and true function
- `variance`: Variance of predictions across training sets
- `irreducible_error`: Variance of y given x (cannot be reduced)
- `mse`: Total mean squared error

# Trade-off
- Simple models: high bias, low variance
- Complex models: low bias, high variance
- Optimal complexity minimizes their sum
"""
struct BiasVarianceDecomposition
    bias_squared::Float64
    variance::Float64
    irreducible_error::Float64
    mse::Float64
    points::Vector{Float64}  # Evaluation points
    bias_by_point::Vector{Float64}
    variance_by_point::Vector{Float64}
end

"""
    bias_variance_analysis(model_type, X_train, y_train, X_test, y_test, f_true;
                          n_bootstrap=100, rng=Random.GLOBAL_RNG)

Estimate bias-variance decomposition via bootstrap resampling.

# Algorithm
1. Generate B bootstrap training sets
2. Fit model on each bootstrap sample
3. Compute predictions at test points
4. Estimate:
   - Bias² = (mean prediction - true value)²
   - Variance = variance of predictions across bootstrap samples
"""
function bias_variance_analysis(model_constructor::Function,
                               X_train::AbstractMatrix, y_train::AbstractVector,
                               X_test::AbstractMatrix, y_test::AbstractVector,
                               f_true::AbstractVector;
                               n_bootstrap::Int=100,
                               rng::AbstractRNG=Random.GLOBAL_RNG)
    n_train = size(X_train, 1)
    n_test = size(X_test, 1)

    # Store predictions from each bootstrap sample
    predictions = zeros(n_bootstrap, n_test)

    for b in 1:n_bootstrap
        # Bootstrap sample
        boot_idx = rand(rng, 1:n_train, n_train)
        X_boot = X_train[boot_idx, :]
        y_boot = y_train[boot_idx]

        # Fit model
        model = model_constructor()
        fit!(model, X_boot, y_boot)

        # Predict on test set
        predictions[b, :] = predict(model, X_test)
    end

    # Compute decomposition at each point
    mean_pred = vec(mean(predictions, dims=1))
    var_pred = vec(var(predictions, dims=1))

    bias_by_point = (mean_pred .- f_true).^2
    variance_by_point = var_pred

    # Irreducible error estimated from residual variance
    residuals = y_test .- f_true
    irreducible = var(residuals)

    # Aggregate
    bias_squared = mean(bias_by_point)
    variance = mean(variance_by_point)
    mse = mean((predictions .- f_true').^2)

    return BiasVarianceDecomposition(
        bias_squared, variance, irreducible, mse,
        Float64[], bias_by_point, variance_by_point
    )
end

"""
    bias_variance_curve(model_constructor, X, y, f_true, complexities;
                       n_bootstrap=50, rng=Random.GLOBAL_RNG)

Compute bias-variance tradeoff curve across model complexities.

Returns arrays of bias² and variance values for each complexity level,
useful for visualization of the tradeoff.
"""
function bias_variance_curve(model_constructor::Function,
                            X::AbstractMatrix, y::AbstractVector,
                            f_true::AbstractVector,
                            complexities::AbstractVector;
                            test_fraction::Float64=0.3,
                            n_bootstrap::Int=50,
                            rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    n_test = floor(Int, n * test_fraction)
    n_train = n - n_test

    # Split data
    perm = randperm(rng, n)
    train_idx = perm[1:n_train]
    test_idx = perm[n_train+1:end]

    X_train, y_train = X[train_idx, :], y[train_idx]
    X_test, y_test = X[test_idx, :], y[test_idx]
    f_test = f_true[test_idx]

    n_comp = length(complexities)
    bias_squared = zeros(n_comp)
    variances = zeros(n_comp)
    mses = zeros(n_comp)

    for (i, complexity) in enumerate(complexities)
        # Model constructor takes complexity parameter
        model_fn = () -> model_constructor(complexity)

        bv = bias_variance_analysis(model_fn, X_train, y_train,
                                   X_test, y_test, f_test;
                                   n_bootstrap=n_bootstrap, rng=rng)

        bias_squared[i] = bv.bias_squared
        variances[i] = bv.variance
        mses[i] = bv.mse
    end

    return (complexities=complexities, bias_squared=bias_squared,
            variance=variances, mse=mses)
end

"""
    expected_optimism(model, X::AbstractMatrix, y::AbstractVector)

Estimate expected optimism of training error.

From ESL Section 7.4: The optimism is defined as:
    op = Eᵧ[Err_in] - Eᵧ[err]

where Err_in is expected error on new data and err is training error.

For linear smoothers with d effective parameters:
    op ≈ (2d/n)σ²
"""
function expected_optimism(model, X::AbstractMatrix, y::AbstractVector)
    # Compute training error
    ŷ = predict(model, X)
    train_error = mean((y .- ŷ).^2)

    # Estimate effective degrees of freedom and noise variance
    n = length(y)
    residuals = y .- ŷ

    # Estimate σ² from residuals
    if hasmethod(effective_df, (typeof(model),))
        df = effective_df(model)
    else
        df = n - 1  # Default assumption
    end

    σ² = sum(residuals.^2) / max(n - df, 1)

    # Optimism estimate
    optimism = 2 * df * σ² / n

    return (optimism=optimism, train_error=train_error,
            estimated_test_error=train_error + optimism,
            effective_df=df, noise_variance=σ²)
end

"""
    double_descent_analysis(model_constructor, X, y;
                           param_range, n_reps=20, rng=Random.GLOBAL_RNG)

Analyze double descent phenomenon in overparameterized models.

From recent literature extending ESL: In high-dimensional settings,
test error can exhibit a "double descent" curve:
1. Classical regime: error decreases then increases (bias-variance tradeoff)
2. Interpolation threshold: error peaks at n = p
3. Overparameterized regime: error decreases again as p >> n

# Arguments
- `model_constructor`: Function that takes parameter count and returns model
- `param_range`: Range of parameter counts to test
- `n_reps`: Number of train/test splits for averaging
"""
function double_descent_analysis(model_constructor::Function,
                                X::AbstractMatrix, y::AbstractVector;
                                param_range::AbstractRange,
                                test_fraction::Float64=0.2,
                                n_reps::Int=20,
                                rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    n_test = floor(Int, n * test_fraction)
    n_train = n - n_test

    train_errors = zeros(length(param_range))
    test_errors = zeros(length(param_range))

    for (i, n_params) in enumerate(param_range)
        train_sum = 0.0
        test_sum = 0.0

        for rep in 1:n_reps
            # Random split
            perm = randperm(rng, n)
            train_idx = perm[1:n_train]
            test_idx = perm[n_train+1:end]

            model = model_constructor(n_params)

            try
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ_train = predict(model, X[train_idx, :])
                ŷ_test = predict(model, X[test_idx, :])

                train_sum += mean((y[train_idx] .- ŷ_train).^2)
                test_sum += mean((y[test_idx] .- ŷ_test).^2)
            catch
                train_sum += Inf
                test_sum += Inf
            end
        end

        train_errors[i] = train_sum / n_reps
        test_errors[i] = test_sum / n_reps
    end

    return (param_range=collect(param_range), train_error=train_errors,
            test_error=test_errors, n_train=n_train)
end

export BiasVarianceDecomposition, bias_variance_analysis, bias_variance_curve
export expected_optimism, double_descent_analysis
