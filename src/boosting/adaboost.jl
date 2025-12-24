# ==============================================================================
# AdaBoost (ESL Section 10.1)
# ==============================================================================
#
# Adaptive Boosting algorithm for classification, the original boosting method.
#
# Reference: ESL Section 10.1 - Boosting Methods
# ==============================================================================

"""
    AdaBoostClassifier <: ClassificationModel{Int}

Adaptive Boosting (AdaBoost.M1) classifier.

From ESL Section 10.1: AdaBoost sequentially fits weak classifiers, giving
higher weight to misclassified observations:

Algorithm 10.1 (AdaBoost.M1):
1. Initialize weights: wᵢ = 1/N
2. For m = 1 to M:
   a. Fit classifier Gₘ(x) to training data with weights wᵢ
   b. Compute weighted error: errₘ = ∑wᵢI(yᵢ≠Gₘ(xᵢ)) / ∑wᵢ
   c. Compute coefficient: αₘ = log((1-errₘ)/errₘ)
   d. Update weights: wᵢ ← wᵢ × exp(αₘI(yᵢ≠Gₘ(xᵢ)))
3. Output: G(x) = sign(∑αₘGₘ(x))

# Properties
- Exponential loss: minimizes E[exp(-yf(x))]
- Related to forward stagewise additive modeling
- Equivalent to gradient boosting with exponential loss
- Can overfit with noisy data

# Fields
- `base_learner`: Constructor for weak classifier (default: decision stump)
- `n_estimators`: Number of boosting iterations
- `learning_rate`: Optional shrinkage parameter
"""
mutable struct AdaBoostClassifier <: ClassificationModel{Int}
    base_learner::Function
    n_estimators::Int
    learning_rate::Float64
    classifiers::Vector{Any}
    classifier_weights::Vector{Float64}
    classes::Vector{Int}
    train_errors::Vector{Float64}
    staged_errors::Vector{Float64}
    fitted::Bool
    n_features::Int

    function AdaBoostClassifier(; base_learner::Function=() -> DecisionStump(),
                               n_estimators::Int=50, learning_rate::Float64=1.0)
        new(base_learner, n_estimators, learning_rate, Any[], Float64[],
            Int[], Float64[], Float64[], false, 0)
    end
end

"""
    DecisionStump

Simple decision stump (depth-1 tree) for use as weak learner.

A decision stump makes a single binary split on one feature.
"""
mutable struct DecisionStump <: ClassificationModel{Int}
    feature::Int
    threshold::Float64
    left_class::Int
    right_class::Int
    fitted::Bool

    DecisionStump() = new(0, 0.0, 0, 0, false)
end

function fit!(stump::DecisionStump, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer}, weights::AbstractVector{<:Real})
    n, p = size(X)
    classes = sort(unique(y))
    K = length(classes)

    best_error = Inf
    best_feature = 1
    best_threshold = 0.0
    best_left = classes[1]
    best_right = classes[1]

    for j in 1:p
        # Try all unique thresholds
        thresholds = unique(sort(X[:, j]))

        for i in 1:length(thresholds)-1
            thresh = (thresholds[i] + thresholds[i+1]) / 2

            left_mask = X[:, j] .<= thresh
            right_mask = .!left_mask

            # Best class for each side
            for left_class in classes
                for right_class in classes
                    pred = Vector{Int}(undef, n)
                    pred[left_mask] .= left_class
                    pred[right_mask] .= right_class

                    error = sum(weights[pred .!= y])

                    if error < best_error
                        best_error = error
                        best_feature = j
                        best_threshold = thresh
                        best_left = left_class
                        best_right = right_class
                    end
                end
            end
        end
    end

    stump.feature = best_feature
    stump.threshold = best_threshold
    stump.left_class = best_left
    stump.right_class = best_right
    stump.fitted = true

    return stump
end

function predict(stump::DecisionStump, X::AbstractMatrix{<:Real})
    stump.fitted || throw(ErrorException("Stump must be fitted first"))

    n = size(X, 1)
    predictions = Vector{Int}(undef, n)

    for i in 1:n
        if X[i, stump.feature] <= stump.threshold
            predictions[i] = stump.left_class
        else
            predictions[i] = stump.right_class
        end
    end

    return predictions
end

"""
    fit!(model::AdaBoostClassifier, X::AbstractMatrix, y::AbstractVector)

Fit AdaBoost classifier using Algorithm 10.1.
"""
function fit!(model::AdaBoostClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_features = p
    model.classes = sort(unique(y))

    # Convert to ±1 for binary classification
    y_binary = 2 .* (y .== model.classes[2]) .- 1

    # Initialize weights
    weights = fill(1.0 / n, n)

    model.classifiers = Any[]
    model.classifier_weights = Float64[]
    model.train_errors = Float64[]
    model.staged_errors = Float64[]

    for m in 1:model.n_estimators
        # Fit weak classifier
        classifier = model.base_learner()

        if hasmethod(fit!, (typeof(classifier), typeof(X), typeof(y), typeof(weights)))
            fit!(classifier, X, y, weights)
        else
            # Weighted resampling for classifiers that don't support weights
            sample_idx = sample(1:n, Weights(weights), n, replace=true)
            fit!(classifier, X[sample_idx, :], y[sample_idx])
        end

        # Predictions
        predictions = predict(classifier, X)
        pred_binary = 2 .* (predictions .== model.classes[2]) .- 1

        # Weighted error
        incorrect = pred_binary .!= y_binary
        err = sum(weights .* incorrect) / sum(weights)

        # Check if weak learner is useful
        if err >= 0.5
            # Reset to uniform weights and try again
            weights = fill(1.0 / n, n)
            continue
        end

        if err < 1e-10
            err = 1e-10
        end

        # Classifier weight
        α = model.learning_rate * 0.5 * log((1 - err) / err)

        # Update sample weights
        weights .*= exp.(-α .* y_binary .* pred_binary)
        weights ./= sum(weights)

        # Store
        push!(model.classifiers, classifier)
        push!(model.classifier_weights, α)
        push!(model.train_errors, err)

        # Staged error (cumulative)
        staged_pred = _adaboost_staged_predict(model, X, length(model.classifiers))
        staged_err = mean(staged_pred .!= y)
        push!(model.staged_errors, staged_err)
    end

    model.fitted = true
    return model
end

function _adaboost_staged_predict(model::AdaBoostClassifier, X::AbstractMatrix, n_estimators::Int)
    n = size(X, 1)
    scores = zeros(n)

    for m in 1:n_estimators
        pred = predict(model.classifiers[m], X)
        pred_binary = 2 .* (pred .== model.classes[2]) .- 1
        scores .+= model.classifier_weights[m] .* pred_binary
    end

    return [scores[i] >= 0 ? model.classes[2] : model.classes[1] for i in 1:n]
end

function predict(model::AdaBoostClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return _adaboost_staged_predict(model, X, length(model.classifiers))
end

function predict_proba(model::AdaBoostClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    scores = zeros(n)

    for m in 1:length(model.classifiers)
        pred = predict(model.classifiers[m], X)
        pred_binary = 2 .* (pred .== model.classes[2]) .- 1
        scores .+= model.classifier_weights[m] .* pred_binary
    end

    # Convert to probabilities using sigmoid
    p1 = 1 ./ (1 .+ exp.(-2 .* scores))
    return hcat(1 .- p1, p1)
end

"""
    staged_predict(model::AdaBoostClassifier, X::AbstractMatrix)

Predictions at each boosting iteration.

Useful for analyzing learning curves and finding optimal stopping point.
"""
function staged_predict(model::AdaBoostClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    M = length(model.classifiers)
    predictions = zeros(Int, n, M)

    scores = zeros(n)

    for m in 1:M
        pred = predict(model.classifiers[m], X)
        pred_binary = 2 .* (pred .== model.classes[2]) .- 1
        scores .+= model.classifier_weights[m] .* pred_binary

        predictions[:, m] = [scores[i] >= 0 ? model.classes[2] : model.classes[1] for i in 1:n]
    end

    return predictions
end

"""
    AdaBoostRegressor <: RegressionModel{Float64}

AdaBoost.R2 for regression.

Adapts AdaBoost to regression using relative squared error.
"""
mutable struct AdaBoostRegressor <: RegressionModel{Float64}
    base_learner::Function
    n_estimators::Int
    learning_rate::Float64
    loss::Symbol  # :linear, :square, :exponential
    regressors::Vector{Any}
    regressor_weights::Vector{Float64}
    fitted::Bool
    n_features::Int

    function AdaBoostRegressor(; base_learner::Function=() -> RegressionStump(),
                              n_estimators::Int=50, learning_rate::Float64=1.0,
                              loss::Symbol=:linear)
        loss ∈ [:linear, :square, :exponential] ||
            throw(ArgumentError("loss must be :linear, :square, or :exponential"))
        new(base_learner, n_estimators, learning_rate, loss, Any[], Float64[], false, 0)
    end
end

"""
    RegressionStump

Simple regression stump (single split).
"""
mutable struct RegressionStump <: RegressionModel{Float64}
    feature::Int
    threshold::Float64
    left_value::Float64
    right_value::Float64
    fitted::Bool

    RegressionStump() = new(0, 0.0, 0.0, 0.0, false)
end

function fit!(stump::RegressionStump, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}, weights::AbstractVector{<:Real})
    n, p = size(X)

    best_error = Inf
    best_feature = 1
    best_threshold = 0.0
    best_left = 0.0
    best_right = 0.0

    for j in 1:p
        x_j = X[:, j]
        sorted_idx = sortperm(x_j)
        x_sorted = x_j[sorted_idx]
        y_sorted = y[sorted_idx]
        w_sorted = weights[sorted_idx]

        for i in 1:n-1
            if x_sorted[i] == x_sorted[i+1]
                continue
            end

            thresh = (x_sorted[i] + x_sorted[i+1]) / 2

            # Weighted means
            left_w = sum(w_sorted[1:i])
            right_w = sum(w_sorted[i+1:n])

            if left_w > 0 && right_w > 0
                left_val = sum(w_sorted[1:i] .* y_sorted[1:i]) / left_w
                right_val = sum(w_sorted[i+1:n] .* y_sorted[i+1:n]) / right_w

                # Weighted squared error
                error = sum(w_sorted[1:i] .* (y_sorted[1:i] .- left_val).^2) +
                       sum(w_sorted[i+1:n] .* (y_sorted[i+1:n] .- right_val).^2)

                if error < best_error
                    best_error = error
                    best_feature = j
                    best_threshold = thresh
                    best_left = left_val
                    best_right = right_val
                end
            end
        end
    end

    stump.feature = best_feature
    stump.threshold = best_threshold
    stump.left_value = best_left
    stump.right_value = best_right
    stump.fitted = true

    return stump
end

function predict(stump::RegressionStump, X::AbstractMatrix{<:Real})
    stump.fitted || throw(ErrorException("Stump must be fitted first"))

    n = size(X, 1)
    predictions = zeros(n)

    for i in 1:n
        if X[i, stump.feature] <= stump.threshold
            predictions[i] = stump.left_value
        else
            predictions[i] = stump.right_value
        end
    end

    return predictions
end

function fit!(model::AdaBoostRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    model.n_features = p

    weights = fill(1.0 / n, n)

    model.regressors = Any[]
    model.regressor_weights = Float64[]

    for m in 1:model.n_estimators
        # Fit weak regressor
        regressor = model.base_learner()
        fit!(regressor, X, y, weights)

        # Predictions
        ŷ = predict(regressor, X)

        # Loss calculation
        errors = abs.(y .- ŷ)
        D = maximum(errors)

        if D > 0
            errors ./= D
        end

        if model.loss == :linear
            L = errors
        elseif model.loss == :square
            L = errors.^2
        else  # exponential
            L = 1 .- exp.(-errors)
        end

        # Average loss
        avg_loss = sum(weights .* L) / sum(weights)

        if avg_loss >= 0.5
            break
        end

        # Confidence
        β = avg_loss / (1 - avg_loss)

        # Update weights
        weights .*= β.^(1 .- L)
        weights ./= sum(weights)

        # Store
        push!(model.regressors, regressor)
        push!(model.regressor_weights, log(1 / β))
    end

    model.fitted = true
    return model
end

function predict(model::AdaBoostRegressor, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    M = length(model.regressors)

    # Weighted median
    all_predictions = zeros(n, M)
    for m in 1:M
        all_predictions[:, m] = predict(model.regressors[m], X)
    end

    predictions = zeros(n)
    for i in 1:n
        # Sort predictions by value
        perm = sortperm(all_predictions[i, :])
        sorted_preds = all_predictions[i, perm]
        sorted_weights = model.regressor_weights[perm]

        # Weighted median
        cumweights = cumsum(sorted_weights)
        total_weight = sum(sorted_weights)
        median_idx = findfirst(cumweights .>= total_weight / 2)
        predictions[i] = sorted_preds[median_idx]
    end

    return predictions
end

# Accessor functions
is_fitted(model::AdaBoostClassifier) = model.fitted
is_fitted(model::AdaBoostRegressor) = model.fitted
is_fitted(stump::DecisionStump) = stump.fitted
is_fitted(stump::RegressionStump) = stump.fitted

function Base.show(io::IO, model::AdaBoostClassifier)
    if model.fitted
        M = length(model.classifiers)
        print(io, "AdaBoostClassifier(n_estimators=$M)")
    else
        print(io, "AdaBoostClassifier(not fitted)")
    end
end

export AdaBoostClassifier, AdaBoostRegressor
export DecisionStump, RegressionStump
export staged_predict
