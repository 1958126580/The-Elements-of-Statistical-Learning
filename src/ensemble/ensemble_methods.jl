# ==============================================================================
# General Ensemble Methods (ESL Chapter 16)
# ==============================================================================
#
# Additional ensemble techniques including voting, averaging, and
# model combination strategies.
#
# Reference: ESL Chapter 16 - Ensemble Learning
# ==============================================================================

"""
    AbstractEnsembleMethod

Abstract type for ensemble combination methods.
"""
abstract type AbstractEnsembleMethod end

"""
    VotingClassifier

Ensemble classifier using voting.

From ESL: Combine predictions from multiple classifiers by majority
voting (hard) or averaging predicted probabilities (soft).

# Fields
- `estimators`: Vector of fitted classifiers
- `weights`: Optional weights for each classifier
- `voting`: :hard or :soft
"""
mutable struct VotingClassifier <: ClassificationModel{Int}
    estimators::Vector{Any}
    weights::Vector{Float64}
    voting::Symbol
    classes::Vector
    fitted::Bool

    function VotingClassifier(estimators::Vector{Any};
                             weights::Vector{Float64}=Float64[],
                             voting::Symbol=:hard)
        voting ∈ [:hard, :soft] || throw(ArgumentError("voting must be :hard or :soft"))
        n = length(estimators)
        if isempty(weights)
            weights = ones(n) / n
        end
        length(weights) == n || throw(DimensionMismatch("weights must match estimators"))
        new(estimators, weights, voting, [], false)
    end
end

function fit!(model::VotingClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector)
    model.classes = sort(unique(y))

    for estimator in model.estimators
        fit!(estimator, X, y)
    end

    model.fitted = true
    return model
end

function predict(model::VotingClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    n_estimators = length(model.estimators)
    n_classes = length(model.classes)

    if model.voting == :hard
        # Hard voting: majority vote
        votes = zeros(Int, m, n_classes)

        for (k, estimator) in enumerate(model.estimators)
            preds = predict(estimator, X_new)
            for i in 1:m
                class_idx = findfirst(model.classes .== preds[i])
                if class_idx !== nothing
                    votes[i, class_idx] += 1
                end
            end
        end

        predictions = [model.classes[argmax(votes[i, :])] for i in 1:m]
    else
        # Soft voting: weighted average of probabilities
        proba = predict_proba(model, X_new)
        predictions = [model.classes[argmax(proba[i, :])] for i in 1:m]
    end

    return predictions
end

function predict_proba(model::VotingClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    n_classes = length(model.classes)

    proba = zeros(m, n_classes)

    for (k, estimator) in enumerate(model.estimators)
        if hasmethod(predict_proba, (typeof(estimator), typeof(X_new)))
            est_proba = predict_proba(estimator, X_new)
            proba .+= model.weights[k] .* est_proba
        else
            # Fall back to 0/1 predictions
            preds = predict(estimator, X_new)
            for i in 1:m
                class_idx = findfirst(model.classes .== preds[i])
                if class_idx !== nothing
                    proba[i, class_idx] += model.weights[k]
                end
            end
        end
    end

    # Normalize
    for i in 1:m
        row_sum = sum(proba[i, :])
        if row_sum > 0
            proba[i, :] ./= row_sum
        else
            proba[i, :] .= 1 / n_classes
        end
    end

    return proba
end

"""
    AveragingRegressor

Ensemble regressor using averaging.

Combine predictions from multiple regressors by (weighted) averaging.
"""
mutable struct AveragingRegressor <: RegressionModel{Float64}
    estimators::Vector{Any}
    weights::Vector{Float64}
    fitted::Bool

    function AveragingRegressor(estimators::Vector{Any};
                               weights::Vector{Float64}=Float64[])
        n = length(estimators)
        if isempty(weights)
            weights = ones(n) / n
        end
        length(weights) == n || throw(DimensionMismatch("weights must match estimators"))
        new(estimators, weights, false)
    end
end

function fit!(model::AveragingRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    for estimator in model.estimators
        fit!(estimator, X, y)
    end
    model.fitted = true
    return model
end

function predict(model::AveragingRegressor, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    predictions = zeros(m)

    for (k, estimator) in enumerate(model.estimators)
        predictions .+= model.weights[k] .* predict(estimator, X_new)
    end

    return predictions
end

"""
    MedianRegressor

Ensemble regressor using median prediction.

More robust to outliers than averaging.
"""
mutable struct MedianRegressor <: RegressionModel{Float64}
    estimators::Vector{Any}
    fitted::Bool

    MedianRegressor(estimators::Vector{Any}) = new(estimators, false)
end

function fit!(model::MedianRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    for estimator in model.estimators
        fit!(estimator, X, y)
    end
    model.fitted = true
    return model
end

function predict(model::MedianRegressor, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    n_estimators = length(model.estimators)

    all_preds = zeros(m, n_estimators)
    for (k, estimator) in enumerate(model.estimators)
        all_preds[:, k] = predict(estimator, X_new)
    end

    return [median(all_preds[i, :]) for i in 1:m]
end

"""
    mixture_of_experts(X, y, n_experts; expert_type, gating_type)

Train mixture of experts model.

From ESL Section 9.5: Combine multiple experts with soft gating function
that determines which expert to use for each input.
"""
function mixture_of_experts(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                           n_experts::Int=3, expert_type=nothing,
                           max_iter::Int=100, tol::Float64=1e-6,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Initialize gate weights (softmax regression)
    gate_weights = randn(rng, p + 1, n_experts) * 0.1

    # Initialize expert parameters (linear regression)
    expert_weights = [randn(rng, p + 1) * 0.1 for _ in 1:n_experts]

    # Add intercept
    X_aug = hcat(ones(n), X_f)

    prev_ll = -Inf

    for iter in 1:max_iter
        # E-step: compute responsibilities
        gate_probs = _compute_gate_probs(X_aug, gate_weights)
        expert_preds = [X_aug * w for w in expert_weights]

        # Responsibilities (posterior probability of expert given data)
        responsibilities = zeros(n, n_experts)
        for i in 1:n
            for k in 1:n_experts
                # Gaussian likelihood
                residual = y_f[i] - expert_preds[k][i]
                responsibilities[i, k] = gate_probs[i, k] * exp(-0.5 * residual^2)
            end
            sum_resp = sum(responsibilities[i, :])
            if sum_resp > 0
                responsibilities[i, :] ./= sum_resp
            else
                responsibilities[i, :] .= 1 / n_experts
            end
        end

        # M-step: update parameters

        # Update experts (weighted least squares)
        for k in 1:n_experts
            W = Diagonal(responsibilities[:, k])
            expert_weights[k] = (X_aug' * W * X_aug + 1e-6 * I) \ (X_aug' * W * y_f)
        end

        # Update gate (softmax regression via IRLS)
        for iter_gate in 1:5
            gate_probs = _compute_gate_probs(X_aug, gate_weights)
            for k in 1:n_experts-1  # Last class is reference
                residuals = responsibilities[:, k] .- gate_probs[:, k]
                W = Diagonal(gate_probs[:, k] .* (1 .- gate_probs[:, k]) .+ 1e-8)
                gate_weights[:, k] += 0.1 * ((X_aug' * W * X_aug + 1e-6 * I) \
                                             (X_aug' * residuals))
            end
        end

        # Check convergence
        ll = sum(log.(sum(gate_probs .* [exp.(-0.5 * (y_f .- p).^2)
                    for p in expert_preds], dims=2) .+ 1e-300))
        if abs(ll - prev_ll) < tol
            break
        end
        prev_ll = ll
    end

    # Prediction function
    function predict_fn(X_new)
        m = size(X_new, 1)
        X_new_aug = hcat(ones(m), Float64.(X_new))

        gate_probs = _compute_gate_probs(X_new_aug, gate_weights)
        expert_preds = [X_new_aug * w for w in expert_weights]

        preds = zeros(m)
        for i in 1:m
            for k in 1:n_experts
                preds[i] += gate_probs[i, k] * expert_preds[k][i]
            end
        end
        return preds
    end

    return (predict=predict_fn, gate_weights=gate_weights,
            expert_weights=expert_weights, n_experts=n_experts)
end

function _compute_gate_probs(X_aug::Matrix{Float64}, gate_weights::Matrix{Float64})
    n = size(X_aug, 1)
    n_experts = size(gate_weights, 2)

    logits = X_aug * gate_weights
    # Softmax
    probs = zeros(n, n_experts)
    for i in 1:n
        max_logit = maximum(logits[i, :])
        exp_logits = exp.(logits[i, :] .- max_logit)
        probs[i, :] = exp_logits ./ sum(exp_logits)
    end
    return probs
end

"""
    diversity_measures(predictions_matrix::Matrix)

Compute ensemble diversity measures.

High diversity among ensemble members often leads to better generalization.

# Returns
- `disagreement`: Average pairwise disagreement rate
- `kappa`: Cohen's kappa statistic
- `entropy`: Average prediction entropy
"""
function diversity_measures(predictions_matrix::AbstractMatrix)
    n, k = size(predictions_matrix)  # n samples, k classifiers

    # Pairwise disagreement
    disagreement = 0.0
    n_pairs = 0
    for i in 1:k-1
        for j in i+1:k
            disagreement += mean(predictions_matrix[:, i] .!= predictions_matrix[:, j])
            n_pairs += 1
        end
    end
    disagreement /= n_pairs

    # Kappa statistic (for binary)
    if length(unique(predictions_matrix)) == 2
        kappa_vals = Float64[]
        for i in 1:k-1
            for j in i+1:k
                p1, p2 = predictions_matrix[:, i], predictions_matrix[:, j]
                po = mean(p1 .== p2)
                pe = mean(p1) * mean(p2) + (1 - mean(p1)) * (1 - mean(p2))
                if pe < 1
                    push!(kappa_vals, (po - pe) / (1 - pe))
                end
            end
        end
        kappa = mean(kappa_vals)
    else
        kappa = NaN
    end

    # Entropy
    classes = unique(predictions_matrix)
    entropy_vals = Float64[]
    for i in 1:n
        votes = predictions_matrix[i, :]
        probs = [mean(votes .== c) for c in classes]
        probs = probs[probs .> 0]
        push!(entropy_vals, -sum(probs .* log2.(probs)))
    end
    entropy = mean(entropy_vals)

    return (disagreement=disagreement, kappa=kappa, entropy=entropy)
end

"""
    oracle_performance(predictions_matrix::Matrix, y_true::AbstractVector)

Compute oracle performance (upper bound for ensemble).

The oracle always picks the correct classifier for each instance.
"""
function oracle_performance(predictions_matrix::AbstractMatrix,
                           y_true::AbstractVector)
    n, k = size(predictions_matrix)

    # Oracle accuracy
    oracle_correct = 0
    for i in 1:n
        if any(predictions_matrix[i, :] .== y_true[i])
            oracle_correct += 1
        end
    end
    oracle_accuracy = oracle_correct / n

    # Individual accuracies
    individual_acc = [mean(predictions_matrix[:, j] .== y_true) for j in 1:k]

    # Ensemble accuracy (majority vote)
    ensemble_preds = [mode(predictions_matrix[i, :]) for i in 1:n]
    ensemble_acc = mean(ensemble_preds .== y_true)

    return (oracle=oracle_accuracy, individual=individual_acc,
            ensemble=ensemble_acc)
end

function mode(x)
    counts = Dict{eltype(x), Int}()
    for v in x
        counts[v] = get(counts, v, 0) + 1
    end
    return argmax(counts)
end

"""
    calibrated_ensemble(model, X_cal::AbstractMatrix, y_cal::AbstractVector)

Calibrate ensemble predictions using Platt scaling.
"""
function calibrated_ensemble(model, X_cal::AbstractMatrix{<:Real},
                            y_cal::AbstractVector; method::Symbol=:platt)
    n = size(X_cal, 1)

    # Get raw predictions/scores
    if hasmethod(predict_proba, (typeof(model), typeof(X_cal)))
        raw_proba = predict_proba(model, X_cal)
        raw_scores = raw_proba[:, 2]  # Assume binary for simplicity
    else
        raw_scores = Float64.(predict(model, X_cal))
    end

    # Platt scaling: fit logistic regression
    y_binary = Float64.(y_cal .== maximum(y_cal))

    # Simple gradient descent for sigmoid parameters
    A, B = 0.0, 0.0
    lr = 0.01

    for iter in 1:1000
        probs = 1.0 ./ (1.0 .+ exp.(-(A .* raw_scores .+ B)))
        probs = clamp.(probs, 1e-10, 1 - 1e-10)

        # Gradient
        grad_A = sum((probs .- y_binary) .* raw_scores)
        grad_B = sum(probs .- y_binary)

        A -= lr * grad_A / n
        B -= lr * grad_B / n
    end

    # Return calibration function
    function calibrate(scores)
        return 1.0 ./ (1.0 .+ exp.(-(A .* scores .+ B)))
    end

    return (calibrate=calibrate, A=A, B=B)
end

"""
    ensemble_uncertainty(model, X_new::AbstractMatrix)

Quantify prediction uncertainty using ensemble disagreement.
"""
function ensemble_uncertainty(model, X_new::AbstractMatrix{<:Real})
    if !hasproperty(model, :estimators)
        throw(ArgumentError("Model must have estimators field"))
    end

    m = size(X_new, 1)
    n_estimators = length(model.estimators)

    all_preds = zeros(m, n_estimators)
    for (k, estimator) in enumerate(model.estimators)
        all_preds[:, k] = predict(estimator, X_new)
    end

    # Uncertainty measures
    uncertainty = zeros(m)
    predictions = zeros(m)

    for i in 1:m
        preds_i = all_preds[i, :]
        predictions[i] = mean(preds_i)
        uncertainty[i] = std(preds_i)
    end

    return (predictions=predictions, uncertainty=uncertainty,
            all_predictions=all_preds)
end

"""
    negative_correlation_learning(X, y, n_models; lambda=0.5)

Train ensemble with explicit diversity encouragement.

NCL adds correlation penalty to encourage disagreement among models.
"""
function negative_correlation_learning(X::AbstractMatrix{<:Real},
                                       y::AbstractVector{<:Real};
                                       n_models::Int=5, lambda::Float64=0.5,
                                       max_iter::Int=100, learning_rate::Float64=0.01,
                                       rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Add intercept
    X_aug = hcat(ones(n), X_f)

    # Initialize model weights
    weights = [randn(rng, p + 1) * 0.1 for _ in 1:n_models]

    for iter in 1:max_iter
        # Compute all predictions
        preds = [X_aug * w for w in weights]
        ensemble_pred = mean(preds)

        # Update each model
        for k in 1:n_models
            # Individual error
            error_k = y_f .- preds[k]

            # Correlation penalty term
            penalty = preds[k] .- ensemble_pred

            # Gradient
            gradient = -X_aug' * (error_k .+ lambda .* penalty) / n

            weights[k] .-= learning_rate .* gradient
        end
    end

    # Prediction function
    function predict_fn(X_new)
        m = size(X_new, 1)
        X_new_aug = hcat(ones(m), Float64.(X_new))

        all_preds = [X_new_aug * w for w in weights]
        return mean(all_preds)
    end

    return (predict=predict_fn, weights=weights, n_models=n_models)
end

# Accessor functions
is_fitted(model::VotingClassifier) = model.fitted
is_fitted(model::AveragingRegressor) = model.fitted
is_fitted(model::MedianRegressor) = model.fitted

export VotingClassifier, AveragingRegressor, MedianRegressor
export mixture_of_experts, diversity_measures, oracle_performance
export calibrated_ensemble, ensemble_uncertainty
export negative_correlation_learning
