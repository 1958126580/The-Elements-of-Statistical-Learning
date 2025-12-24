# ==============================================================================
# Statistical Decision Theory (ESL Chapter 2)
# ==============================================================================
#
# This file implements concepts from statistical decision theory as presented
# in ESL Chapter 2. These provide the theoretical foundations for understanding
# the bias-variance tradeoff and optimal predictors.
#
# Reference: ESL Section 2.4 - Statistical Decision Theory
# ESL Section 2.9 - Bias-Variance Decomposition
# ==============================================================================

"""
    expected_prediction_error(f_true::Function, f_hat::Function,
                             X_dist::Distribution, ε_var::Real;
                             loss::LossFunction=SquaredErrorLoss(),
                             n_samples::Int=10000)

Estimate the Expected Prediction Error (EPE) via Monte Carlo simulation.

From ESL Equation 2.9: The EPE for a prediction rule f̂ is:

    EPE(f̂) = E[L(Y, f̂(X))]

where the expectation is over (X, Y) from the joint distribution.

For squared-error loss, this decomposes into:

    EPE = Var(ε) + Bias²(f̂) + Var(f̂)

# Arguments
- `f_true`: True underlying function
- `f_hat`: Estimated function
- `X_dist`: Distribution of X
- `ε_var`: Variance of irreducible error
- `loss`: Loss function
- `n_samples`: Number of Monte Carlo samples

# Returns
- Estimated EPE
"""
function expected_prediction_error(f_true::Function, f_hat::Function,
                                  X_dist::Distribution, ε_var::Real;
                                  loss::LossFunction=SquaredErrorLoss(),
                                  n_samples::Int=10000)
    total_loss = 0.0

    for _ in 1:n_samples
        # Sample X
        x = rand(X_dist)

        # True response
        y = f_true(x) + sqrt(ε_var) * randn()

        # Prediction
        ŷ = f_hat(x)

        # Accumulate loss
        total_loss += compute_loss(loss, y, ŷ)
    end

    return total_loss / n_samples
end

"""
    compute_loss(::SquaredErrorLoss, y::Real, ŷ::Real)

Compute squared error loss.
"""
compute_loss(::SquaredErrorLoss, y::Real, ŷ::Real) = (y - ŷ)^2

"""
    compute_loss(::AbsoluteErrorLoss, y::Real, ŷ::Real)

Compute absolute error loss.
"""
compute_loss(::AbsoluteErrorLoss, y::Real, ŷ::Real) = abs(y - ŷ)

"""
    compute_loss(::ZeroOneLoss, y, ŷ)

Compute 0-1 loss for classification.
"""
compute_loss(::ZeroOneLoss, y, ŷ) = y == ŷ ? 0.0 : 1.0

"""
    compute_loss(loss::HuberLoss, y::Real, ŷ::Real)

Compute Huber loss.
"""
function compute_loss(loss::HuberLoss, y::Real, ŷ::Real)
    r = y - ŷ
    if abs(r) ≤ loss.δ
        return 0.5 * r^2
    else
        return loss.δ * (abs(r) - 0.5 * loss.δ)
    end
end

# ==============================================================================
# Bias-Variance Decomposition
# ==============================================================================

"""
    BiasVarianceDecomposition

Results of bias-variance decomposition.

From ESL Equation 2.46: For squared-error loss at a query point x₀:

    EPE(x₀) = Var(Y|X = x₀) + Bias²(f̂(x₀)) + Var(f̂(x₀))
            = σ² + [E(f̂) - f(x₀)]² + E[(f̂ - E(f̂))²]

# Fields
- `irreducible_error::Float64`: Var(Y|X) = σ² (noise variance)
- `bias_squared::Float64`: [E(f̂) - f]²
- `variance::Float64`: Var(f̂)
- `total_error::Float64`: Sum of all components
"""
struct BiasVarianceDecomposition
    irreducible_error::Float64
    bias_squared::Float64
    variance::Float64
    total_error::Float64
end

"""
    bias_variance_decomposition(model_fn::Function, X_train::AbstractMatrix,
                               y_train::AbstractVector, x0::AbstractVector,
                               f_true::Real; n_bootstrap::Int=100,
                               rng=Random.GLOBAL_RNG)

Compute the bias-variance decomposition at a specific point.

# Algorithm
1. Use bootstrap resampling to generate B training sets
2. Fit model on each bootstrap sample
3. Compute predictions at x₀ from each model
4. Estimate:
   - Bias² = (mean(predictions) - f_true)²
   - Variance = var(predictions)

# Arguments
- `model_fn`: Function (X, y) -> fitted model with predict method
- `X_train`: Training features
- `y_train`: Training targets
- `x0`: Query point
- `f_true`: True function value at x0
- `n_bootstrap`: Number of bootstrap samples
- `rng`: Random number generator

# Returns
- `BiasVarianceDecomposition` struct
"""
function bias_variance_decomposition(model_fn::Function,
                                    X_train::AbstractMatrix,
                                    y_train::AbstractVector,
                                    x0::AbstractVector,
                                    f_true::Real;
                                    n_bootstrap::Int=100,
                                    rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X_train, 1)
    x0_mat = reshape(x0, 1, :)

    # Collect predictions from bootstrap models
    predictions = Float64[]

    for _ in 1:n_bootstrap
        # Bootstrap sample
        idx = rand(rng, 1:n, n)
        X_b = X_train[idx, :]
        y_b = y_train[idx]

        # Fit model
        model = model_fn(X_b, y_b)

        # Predict at x0
        ŷ = predict(model, x0_mat)[1]
        push!(predictions, ŷ)
    end

    # Compute decomposition
    mean_pred = mean(predictions)
    bias_squared = (mean_pred - f_true)^2
    variance = var(predictions)

    # Estimate irreducible error (from residual variance in training)
    model_full = model_fn(X_train, y_train)
    residuals = y_train .- predict(model_full, X_train)
    irreducible = var(residuals)

    total = irreducible + bias_squared + variance

    return BiasVarianceDecomposition(irreducible, bias_squared, variance, total)
end

"""
    bias_variance_tradeoff_curve(model_fn::Function, complexity_param::Symbol,
                                param_values::AbstractVector,
                                X_train::AbstractMatrix, y_train::AbstractVector,
                                X_test::AbstractMatrix, y_test::AbstractVector;
                                n_bootstrap::Int=100, rng=Random.GLOBAL_RNG)

Compute bias-variance tradeoff across a range of model complexity values.

From ESL Figure 2.11: As model complexity increases, bias typically
decreases while variance increases. The optimal model minimizes total error.

# Arguments
- `model_fn`: Function (X, y, param_value) -> fitted model
- `complexity_param`: Name of complexity parameter
- `param_values`: Values of complexity parameter to evaluate
- `X_train, y_train`: Training data
- `X_test, y_test`: Test data
- `n_bootstrap`: Number of bootstrap samples
- `rng`: Random number generator

# Returns
- Dictionary with :param_values, :bias_squared, :variance, :test_error
"""
function bias_variance_tradeoff_curve(model_fn::Function,
                                     complexity_param::Symbol,
                                     param_values::AbstractVector,
                                     X_train::AbstractMatrix,
                                     y_train::AbstractVector,
                                     X_test::AbstractMatrix,
                                     y_test::AbstractVector;
                                     n_bootstrap::Int=100,
                                     rng::AbstractRNG=Random.GLOBAL_RNG)
    n_train = size(X_train, 1)
    n_test = size(X_test, 1)

    results = Dict{Symbol, Vector{Float64}}(
        :param_values => Float64.(param_values),
        :bias_squared => Float64[],
        :variance => Float64[],
        :test_error => Float64[]
    )

    for param in param_values
        # Collect predictions from bootstrap models on test set
        all_predictions = zeros(n_bootstrap, n_test)

        for b in 1:n_bootstrap
            # Bootstrap sample
            idx = rand(rng, 1:n_train, n_train)
            X_b = X_train[idx, :]
            y_b = y_train[idx]

            # Fit model with this parameter value
            model = model_fn(X_b, y_b, param)
            all_predictions[b, :] = predict(model, X_test)
        end

        # Average prediction across bootstrap samples
        mean_predictions = vec(mean(all_predictions, dims=1))

        # Bias squared: average of (mean_pred - y_test)²
        bias_sq = mean((mean_predictions .- y_test).^2)

        # Variance: average variance of predictions
        var_pred = mean(var(all_predictions, dims=1))

        # Test error: average MSE
        test_errors = [mse(y_test, all_predictions[b, :]) for b in 1:n_bootstrap]
        test_error = mean(test_errors)

        push!(results[:bias_squared], bias_sq)
        push!(results[:variance], var_pred)
        push!(results[:test_error], test_error)
    end

    return results
end

# ==============================================================================
# Optimal Predictors
# ==============================================================================

"""
    bayes_optimal_regression(y_values::AbstractVector, weights::AbstractVector;
                            loss::LossFunction=SquaredErrorLoss())

Compute the Bayes optimal point prediction for regression.

From ESL Section 2.4: The optimal predictor under squared-error loss
is the conditional expectation:

    f(x) = E[Y | X = x]

Under absolute-error loss, it's the conditional median.

# Arguments
- `y_values`: Possible Y values
- `weights`: Probabilities/weights for each Y value
- `loss`: Loss function

# Returns
- Optimal point prediction
"""
function bayes_optimal_regression(y_values::AbstractVector,
                                 weights::AbstractVector;
                                 loss::LossFunction=SquaredErrorLoss())
    weights = weights ./ sum(weights)  # Normalize

    if loss isa SquaredErrorLoss
        # Optimal is the weighted mean
        return sum(y_values .* weights)
    elseif loss isa AbsoluteErrorLoss
        # Optimal is the weighted median
        # Sort by y values
        perm = sortperm(y_values)
        y_sorted = y_values[perm]
        w_sorted = weights[perm]
        cumw = cumsum(w_sorted)
        # Find median
        idx = findfirst(w -> w >= 0.5, cumw)
        return y_sorted[idx]
    else
        # Numerical optimization for general loss
        loss_fn = ŷ -> sum(weights .* [compute_loss(loss, y, ŷ) for y in y_values])
        result = optimize(loss_fn, minimum(y_values), maximum(y_values))
        return Optim.minimizer(result)
    end
end

"""
    bayes_classifier(class_probabilities::AbstractVector, classes::AbstractVector;
                    loss_matrix::Union{AbstractMatrix, Nothing}=nothing)

Compute the Bayes optimal classification.

From ESL Section 2.4: Under 0-1 loss, the Bayes classifier assigns to the
class with highest posterior probability:

    Ĝ(x) = argmax_g P(G = g | X = x)

With a general loss matrix L where L[i,j] is the loss for predicting
class j when true class is i, we minimize expected loss:

    Ĝ(x) = argmin_g ∑_k P(G = k | X = x) L[k, g]

# Arguments
- `class_probabilities`: P(G = g | X) for each class
- `classes`: Class labels
- `loss_matrix`: Optional loss matrix (default: 0-1 loss)

# Returns
- Optimal class prediction
"""
function bayes_classifier(class_probabilities::AbstractVector,
                         classes::AbstractVector;
                         loss_matrix::Union{AbstractMatrix, Nothing}=nothing)
    K = length(classes)
    length(class_probabilities) == K || throw(DimensionMismatch(
        "Probability vector must match number of classes"))

    if loss_matrix === nothing
        # 0-1 loss: predict class with highest probability
        return classes[argmax(class_probabilities)]
    else
        # General loss: minimize expected loss
        size(loss_matrix) == (K, K) || throw(DimensionMismatch(
            "Loss matrix must be K × K"))

        expected_loss = zeros(K)
        for g in 1:K
            expected_loss[g] = sum(class_probabilities .* loss_matrix[:, g])
        end
        return classes[argmin(expected_loss)]
    end
end

"""
    bayes_error_rate(class_probabilities::AbstractMatrix)

Compute the Bayes error rate from class probability estimates.

From ESL Equation 2.23: The Bayes error rate is:

    1 - E[max_g P(G = g | X)]

This is the irreducible error for classification.

# Arguments
- `class_probabilities`: Matrix (n × K) of class probabilities

# Returns
- Estimated Bayes error rate
"""
function bayes_error_rate(class_probabilities::AbstractMatrix)
    max_probs = maximum(class_probabilities, dims=2)
    return 1 - mean(max_probs)
end

# ==============================================================================
# Model Complexity Measures
# ==============================================================================

"""
    effective_number_of_parameters(H::AbstractMatrix)

Compute effective number of parameters from hat matrix.

From ESL Equation 2.54: For linear smoothers ŷ = Sy (or ŷ = Hy for
linear regression), the effective number of parameters is:

    df(S) = trace(S)

For linear regression, this equals p (number of predictors).

# Arguments
- `H`: Hat matrix (or smoother matrix S)

# Returns
- Effective number of parameters
"""
function effective_number_of_parameters(H::AbstractMatrix)
    return tr(H)
end

"""
    degrees_of_freedom(H::AbstractMatrix; type=:trace)

Compute degrees of freedom for a linear smoother.

Several definitions exist:
- :trace: df₁ = trace(S)
- :squared: df₂ = trace(S'S)

From ESL Section 5.4.1: These two definitions coincide for projection
matrices but differ for general smoothers.

# Arguments
- `H`: Hat/smoother matrix
- `type`: Type of degrees of freedom (:trace or :squared)

# Returns
- Degrees of freedom
"""
function degrees_of_freedom(H::AbstractMatrix; type=:trace)
    if type == :trace
        return tr(H)
    elseif type == :squared
        return tr(H' * H)
    else
        throw(ArgumentError("Unknown type: $type"))
    end
end

"""
    model_complexity_knn(k::Int, n::Int)

Compute model complexity for K-nearest neighbors.

From ESL Section 2.5: For KNN, the effective degrees of freedom is
approximately n/k.

# Arguments
- `k`: Number of neighbors
- `n`: Number of training samples

# Returns
- Effective degrees of freedom
"""
model_complexity_knn(k::Int, n::Int) = n / k

# ==============================================================================
# Curse of Dimensionality Analysis
# ==============================================================================

"""
    curse_of_dimensionality_demo(p::Int; k::Int=10, n::Int=1000)

Demonstrate the curse of dimensionality for nearest neighbors.

From ESL Section 2.5: In high dimensions, all points tend to be far from
each other. The median distance from the origin to the closest data point
grows with dimension.

For p uniformly distributed points in a unit hypercube, the median distance
to the closest point to 0 is:

    d(p, n) ≈ (1 - 1/2^(1/n))^(1/p)

# Arguments
- `p`: Number of dimensions
- `k`: Number of neighbors to consider
- `n`: Number of data points

# Returns
- Dictionary with :expected_distance, :volume_fraction
"""
function curse_of_dimensionality_demo(p::Int; k::Int=10, n::Int=1000)
    # Expected fraction of volume needed to capture K nearest neighbors
    volume_fraction = (k / n)^(1/p)

    # Expected distance to nearest neighbor (approximate)
    # For uniform in [0,1]^p, distance scales as (k/n)^(1/p)
    expected_distance = volume_fraction

    # Edge length of hypercube containing k/n fraction of points
    edge_length = volume_fraction^(1/p)

    return Dict(
        :dimension => p,
        :expected_distance => expected_distance,
        :volume_fraction => volume_fraction,
        :edge_length => edge_length
    )
end

"""
    sample_sparsity(p::Int, n::Int)

Measure sample sparsity in high dimensions.

From ESL Section 2.5: The ratio of edge length to cover a fixed fraction
of data grows exponentially with dimension.

# Arguments
- `p`: Number of dimensions
- `n`: Number of samples

# Returns
- Dictionary with various sparsity measures
"""
function sample_sparsity(p::Int, n::Int)
    # Average distance to nearest neighbor (for uniform [0,1]^p)
    avg_nn_distance = 0.5 * n^(-1/p)

    # Edge length to capture 10% of data
    capture_10_edge = 0.1^(1/p)

    # Fraction of unit cube covered by balls around n points with r=0.1
    coverage_r01 = min(1.0, n * (0.1^p) * π^(p/2) / gamma(p/2 + 1))

    return Dict(
        :dimension => p,
        :n_samples => n,
        :avg_nn_distance => avg_nn_distance,
        :edge_to_capture_10pct => capture_10_edge,
        :coverage_r01 => coverage_r01
    )
end
