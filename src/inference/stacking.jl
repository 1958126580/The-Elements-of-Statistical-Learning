# ==============================================================================
# Stacking and Model Combination (ESL Section 8.8)
# ==============================================================================
#
# Stacked generalization and other model combination methods.
#
# Reference: ESL Section 8.8 - Model Averaging and Stacking
# ==============================================================================

"""
    StackedRegressor <: RegressionModel{Float64}

Stacked generalization for regression.

From ESL Section 8.8: Stacking learns how to combine predictions from
multiple base models by training a meta-learner on cross-validated predictions:

1. For each base model m, generate CV predictions ẑᵢ^(m)
2. Train meta-learner: ŷ = f(ẑ^(1), ẑ^(2), ..., ẑ^(M))

This typically outperforms simple averaging and can handle models with
different scales and biases.

# Fields
- `base_learners`: Vector of base model constructors
- `meta_learner`: Constructor for meta-learner (combines base predictions)
- `cv_folds`: Number of CV folds for generating meta-features
"""
mutable struct StackedRegressor <: RegressionModel{Float64}
    base_learners::Vector{Function}
    meta_learner::Function
    cv_folds::Int
    base_models::Vector{Any}      # Fitted on full data
    meta_model::Any
    fitted::Bool
    n_features::Int

    function StackedRegressor(base_learners::Vector{Function};
                             meta_learner::Function=() -> OLS(),
                             cv_folds::Int=5)
        new(base_learners, meta_learner, cv_folds, Any[], nothing, false, 0)
    end
end

function fit!(model::StackedRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    model.n_features = p
    M = length(model.base_learners)

    # Create CV folds
    folds = partition_indices(n, model.cv_folds; rng=rng)

    # Generate CV predictions for meta-features
    meta_features = zeros(n, M)

    for (m, learner_fn) in enumerate(model.base_learners)
        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:model.cv_folds if j != fold]...)

            learner = learner_fn()
            fit!(learner, X[train_idx, :], y[train_idx])
            meta_features[test_idx, m] = predict(learner, X[test_idx, :])
        end
    end

    # Train meta-learner on CV predictions
    model.meta_model = model.meta_learner()
    fit!(model.meta_model, meta_features, y)

    # Retrain base models on full data for prediction
    model.base_models = Any[]
    for learner_fn in model.base_learners
        learner = learner_fn()
        fit!(learner, X, y)
        push!(model.base_models, learner)
    end

    model.fitted = true
    return model
end

function predict(model::StackedRegressor, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    M = length(model.base_models)

    # Generate meta-features
    meta_features = zeros(m, M)
    for (i, base_model) in enumerate(model.base_models)
        meta_features[:, i] = predict(base_model, X_new)
    end

    # Meta-learner prediction
    return predict(model.meta_model, meta_features)
end

"""
    StackedClassifier <: ClassificationModel{Int}

Stacked generalization for classification.

Uses class probabilities from base models as meta-features.
"""
mutable struct StackedClassifier <: ClassificationModel{Int}
    base_learners::Vector{Function}
    meta_learner::Function
    cv_folds::Int
    base_models::Vector{Any}
    meta_model::Any
    classes::Vector{Int}
    use_proba::Bool
    fitted::Bool
    n_features::Int

    function StackedClassifier(base_learners::Vector{Function};
                              meta_learner::Function=() -> LogisticRegression(),
                              cv_folds::Int=5, use_proba::Bool=true)
        new(base_learners, meta_learner, cv_folds, Any[], nothing,
            Int[], use_proba, false, 0)
    end
end

function fit!(model::StackedClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer}; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    model.n_features = p
    model.classes = sort(unique(y))
    K = length(model.classes)
    M = length(model.base_learners)

    folds = partition_indices(n, model.cv_folds; rng=rng)

    # Meta-features: probabilities or predictions
    if model.use_proba
        meta_features = zeros(n, M * K)
    else
        meta_features = zeros(n, M)
    end

    for (m, learner_fn) in enumerate(model.base_learners)
        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:model.cv_folds if j != fold]...)

            learner = learner_fn()
            fit!(learner, X[train_idx, :], y[train_idx])

            if model.use_proba && hasmethod(predict_proba, (typeof(learner), typeof(X)))
                probs = predict_proba(learner, X[test_idx, :])
                col_start = (m - 1) * K + 1
                col_end = m * K
                meta_features[test_idx, col_start:col_end] = probs
            else
                preds = predict(learner, X[test_idx, :])
                meta_features[test_idx, m] = Float64.(preds)
            end
        end
    end

    # Train meta-learner
    model.meta_model = model.meta_learner()
    fit!(model.meta_model, meta_features, y)

    # Retrain base models on full data
    model.base_models = Any[]
    for learner_fn in model.base_learners
        learner = learner_fn()
        fit!(learner, X, y)
        push!(model.base_models, learner)
    end

    model.fitted = true
    return model
end

function predict_proba(model::StackedClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    M = length(model.base_models)
    K = length(model.classes)

    if model.use_proba
        meta_features = zeros(m, M * K)
        for (i, base_model) in enumerate(model.base_models)
            if hasmethod(predict_proba, (typeof(base_model), typeof(X_new)))
                probs = predict_proba(base_model, X_new)
                col_start = (i - 1) * K + 1
                col_end = i * K
                meta_features[:, col_start:col_end] = probs
            else
                preds = predict(base_model, X_new)
                for j in 1:m
                    k = findfirst(==(preds[j]), model.classes)
                    if k !== nothing
                        meta_features[j, (i-1)*K + k] = 1.0
                    end
                end
            end
        end
    else
        meta_features = zeros(m, M)
        for (i, base_model) in enumerate(model.base_models)
            meta_features[:, i] = Float64.(predict(base_model, X_new))
        end
    end

    return predict_proba(model.meta_model, meta_features)
end

function predict(model::StackedClassifier, X_new::AbstractMatrix{<:Real})
    probs = predict_proba(model, X_new)
    return [model.classes[argmax(probs[i, :])] for i in 1:size(X_new, 1)]
end

"""
    linear_stacking(models, X::AbstractMatrix, y::AbstractVector;
                   cv_folds=5, non_negative=true, rng=Random.GLOBAL_RNG)

Linear stacking with constrained weights.

Learns weights w such that:
    ŷ = ∑ₘ wₘ f̂ₘ(x)

with optional constraints:
- Non-negative weights
- Weights sum to 1

This is often used in ensemble competitions.
"""
function linear_stacking(models::AbstractVector,
                        X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                        cv_folds::Int=5, non_negative::Bool=true,
                        sum_to_one::Bool=false,
                        rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    M = length(models)

    folds = partition_indices(n, cv_folds; rng=rng)

    # CV predictions
    Z = zeros(n, M)

    for (m, model) in enumerate(models)
        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:cv_folds if j != fold]...)

            model_copy = deepcopy(model)
            fit!(model_copy, X[train_idx, :], y[train_idx])
            Z[test_idx, m] = predict(model_copy, X[test_idx, :])
        end
    end

    # Find optimal weights
    if non_negative
        # Non-negative least squares (simplified)
        w = Z \ y
        w = max.(w, 0.0)

        if sum_to_one && sum(w) > 0
            w ./= sum(w)
        end
    else
        # Ordinary least squares
        w = Z \ y

        if sum_to_one
            # Constrained regression (simplified)
            Z_aug = hcat(Z, ones(n))
            w_aug = Z_aug \ y
            w = w_aug[1:M]
            w ./= sum(w)
        end
    end

    # Refit models on full data
    fitted_models = []
    for model in models
        model_copy = deepcopy(model)
        fit!(model_copy, X, y)
        push!(fitted_models, model_copy)
    end

    # Prediction function
    function predict_fn(X_new)
        preds = zeros(size(X_new, 1))
        for (m, model) in enumerate(fitted_models)
            preds .+= w[m] * predict(model, X_new)
        end
        return preds
    end

    # CV error
    cv_pred = Z * w
    cv_error = mean((y .- cv_pred).^2)

    return (predict=predict_fn, weights=w, cv_error=cv_error, models=fitted_models)
end

"""
    super_learner(library::AbstractVector, X::AbstractMatrix, y::AbstractVector;
                 cv_folds=10, rng=Random.GLOBAL_RNG)

Super Learner ensemble (van der Laan et al.).

A specific implementation of stacking that:
1. Uses V-fold cross-validation for honest risk estimation
2. Optimizes weights to minimize CV risk
3. Includes library screening
"""
function super_learner(library::AbstractVector,
                      X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                      cv_folds::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    M = length(library)

    folds = partition_indices(n, cv_folds; rng=rng)

    # V-fold CV predictions
    Z = zeros(n, M)

    for (m, learner_fn) in enumerate(library)
        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:cv_folds if j != fold]...)

            learner = learner_fn()
            fit!(learner, X[train_idx, :], y[train_idx])
            Z[test_idx, m] = predict(learner, X[test_idx, :])
        end
    end

    # Individual CV risks
    cv_risks = [mean((y .- Z[:, m]).^2) for m in 1:M]

    # Optimize combination weights (non-negative least squares)
    w = Z \ y
    w = max.(w, 0.0)
    if sum(w) > 0
        w ./= sum(w)
    else
        # Fall back to best single model
        w = zeros(M)
        w[argmin(cv_risks)] = 1.0
    end

    # Super Learner CV risk
    sl_pred = Z * w
    sl_risk = mean((y .- sl_pred).^2)

    # Discrete Super Learner (best single model)
    discrete_sl = argmin(cv_risks)

    # Fit all models on full data
    fitted_models = []
    for learner_fn in library
        learner = learner_fn()
        fit!(learner, X, y)
        push!(fitted_models, learner)
    end

    # Prediction
    function predict_fn(X_new)
        preds = zeros(size(X_new, 1))
        for (m, model) in enumerate(fitted_models)
            preds .+= w[m] * predict(model, X_new)
        end
        return preds
    end

    return (predict=predict_fn, weights=w, sl_risk=sl_risk,
            cv_risks=cv_risks, discrete_sl=discrete_sl,
            models=fitted_models)
end

# Accessor functions
is_fitted(model::StackedRegressor) = model.fitted
is_fitted(model::StackedClassifier) = model.fitted

function Base.show(io::IO, model::StackedRegressor)
    M = length(model.base_learners)
    if model.fitted
        print(io, "StackedRegressor($M base models, fitted)")
    else
        print(io, "StackedRegressor($M base models, not fitted)")
    end
end

function Base.show(io::IO, model::StackedClassifier)
    M = length(model.base_learners)
    if model.fitted
        K = length(model.classes)
        print(io, "StackedClassifier($M models, $K classes)")
    else
        print(io, "StackedClassifier($M models, not fitted)")
    end
end

export StackedRegressor, StackedClassifier
export linear_stacking, super_learner
