# ==============================================================================
# K-Nearest Neighbors (ESL Chapter 2)
# ==============================================================================
#
# This file implements K-Nearest Neighbors as introduced in ESL Chapter 2.
# KNN is a simple but powerful nonparametric method that makes predictions
# based on the K training points closest to the query point.
#
# Reference: ESL Section 2.3.2 - Nearest-Neighbor Methods
# ==============================================================================

"""
    KNNRegressor <: RegressionModel{Float64}

K-Nearest Neighbors regression.

From ESL Section 2.3.2: K-nearest neighbor methods define the fitted value
for a query point x₀ as the average of the responses of the K closest
training points:

    f̂(x₀) = (1/K) ∑_{xᵢ ∈ Nₖ(x₀)} yᵢ

where Nₖ(x₀) is the neighborhood of x₀ defined by the K closest training
points in the feature space.

# Properties
From ESL Section 2.5:
- Effective degrees of freedom ≈ n/K
- Smaller K → more flexible model → lower bias, higher variance
- Larger K → smoother model → higher bias, lower variance
- K = 1 gives zero training error (interpolation)
- K = n gives constant prediction (mean of training y)

# Fields
- `X_train::Matrix{Float64}`: Stored training features
- `y_train::Vector{Float64}`: Stored training targets
- `k::Int`: Number of neighbors
- `metric::Symbol`: Distance metric (:euclidean, :manhattan, :chebyshev)
- `weights::Symbol`: Weighting scheme (:uniform, :distance)
- `fitted::Bool`: Whether model is fitted

# Example
```julia
# Generate data
X_train = randn(100, 2)
y_train = sin.(X_train[:, 1]) + cos.(X_train[:, 2]) + 0.1 * randn(100)

# Fit model
model = KNNRegressor(k=5)
fit!(model, X_train, y_train)

# Predict
X_test = randn(20, 2)
ŷ = predict(model, X_test)
```
"""
mutable struct KNNRegressor <: RegressionModel{Float64}
    X_train::Matrix{Float64}
    y_train::Vector{Float64}
    k::Int
    metric::Symbol
    weights::Symbol
    fitted::Bool
    tree::Union{KDTree, BallTree, Nothing}

    function KNNRegressor(; k::Int=5, metric::Symbol=:euclidean,
                         weights::Symbol=:uniform)
        k ≥ 1 || throw(ArgumentError("k must be ≥ 1"))
        metric in (:euclidean, :manhattan, :chebyshev) ||
            throw(ArgumentError("Unknown metric: $metric"))
        weights in (:uniform, :distance) ||
            throw(ArgumentError("Unknown weights: $weights"))

        new(Matrix{Float64}(undef, 0, 0), Float64[], k, metric, weights,
            false, nothing)
    end
end

"""
    fit!(model::KNNRegressor, X::AbstractMatrix, y::AbstractVector)

Fit the KNN regressor by storing training data and building a spatial index.

For KNN, "fitting" means storing the training data. We also build a
KD-tree for efficient nearest neighbor queries in high dimensions.

# Arguments
- `model`: KNNRegressor model
- `X`: Training features (n × p)
- `y`: Training targets (n,)
"""
function fit!(model::KNNRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))
    model.k ≤ n || throw(ArgumentError("k cannot exceed number of samples"))

    model.X_train = Float64.(X)
    model.y_train = Float64.(y)

    # Build spatial index for efficient queries
    # Note: NearestNeighbors.jl expects features as columns
    X_t = model.X_train'

    if model.metric == :euclidean
        model.tree = KDTree(X_t)
    elseif model.metric == :manhattan
        model.tree = BallTree(X_t, Cityblock())
    else  # :chebyshev
        model.tree = BallTree(X_t, Chebyshev())
    end

    model.fitted = true
    return model
end

"""
    predict(model::KNNRegressor, X::AbstractMatrix)

Predict targets for new data points.

# Algorithm
For each query point:
1. Find the K nearest neighbors in training data
2. Compute weighted average of their targets
   - If weights=:uniform: simple average
   - If weights=:distance: weight by 1/distance

# Arguments
- `model`: Fitted KNNRegressor
- `X`: Query features (n_query × p)

# Returns
- Predicted values (n_query,)
"""
function predict(model::KNNRegressor, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == size(model.X_train, 2) || throw(DimensionMismatch(
        "X must have same number of features as training data"))

    n = size(X, 1)
    X_t = Float64.(X)'  # Transpose for NearestNeighbors.jl

    # Find K nearest neighbors
    indices, distances = knn(model.tree, X_t, model.k, true)

    # Compute predictions
    predictions = zeros(n)

    for i in 1:n
        neighbor_idx = indices[i]
        neighbor_y = model.y_train[neighbor_idx]

        if model.weights == :uniform
            predictions[i] = mean(neighbor_y)
        else  # :distance
            dists = distances[i]
            # Handle zero distances (exact matches)
            if any(dists .== 0)
                zero_mask = dists .== 0
                predictions[i] = mean(neighbor_y[zero_mask])
            else
                w = 1.0 ./ dists
                predictions[i] = sum(w .* neighbor_y) / sum(w)
            end
        end
    end

    return predictions
end

# Single observation prediction
function predict(model::KNNRegressor, x::AbstractVector{<:Real})
    return predict(model, reshape(x, 1, :))[1]
end

is_fitted(model::KNNRegressor) = model.fitted
n_features(model::KNNRegressor) = model.fitted ? size(model.X_train, 2) : nothing

"""
    effective_degrees_of_freedom(model::KNNRegressor)

Compute the effective degrees of freedom for KNN.

From ESL Section 2.5: For KNN regression, the effective number of
parameters is approximately n/K.
"""
function effective_degrees_of_freedom(model::KNNRegressor)
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return size(model.X_train, 1) / model.k
end

# ==============================================================================
# K-Nearest Neighbors Classification
# ==============================================================================

"""
    KNNClassifier <: ClassificationModel{Int}

K-Nearest Neighbors classifier.

From ESL Section 2.3.2: For classification, the fitted value is the
majority vote among the K neighbors:

    Ĝ(x₀) = argmax_g (1/K) ∑_{xᵢ ∈ Nₖ(x₀)} I(yᵢ = g)

The estimated class probabilities are:

    P̂(G = g | X = x₀) = (1/K) ∑_{xᵢ ∈ Nₖ(x₀)} I(yᵢ = g)

# Fields
- `X_train::Matrix{Float64}`: Stored training features
- `y_train::Vector{Int}`: Stored training labels
- `k::Int`: Number of neighbors
- `metric::Symbol`: Distance metric
- `weights::Symbol`: Weighting scheme
- `classes::Vector{Int}`: Unique class labels
- `fitted::Bool`: Whether model is fitted

# Example
```julia
# Two-class classification
X, y = generate_classification_data(200, 2, 2; separation=2.0)

model = KNNClassifier(k=5)
fit!(model, X, y)

ŷ = predict(model, X_test)
proba = predict_proba(model, X_test)
```
"""
mutable struct KNNClassifier <: ClassificationModel{Int}
    X_train::Matrix{Float64}
    y_train::Vector{Int}
    k::Int
    metric::Symbol
    weights::Symbol
    classes::Vector{Int}
    fitted::Bool
    tree::Union{KDTree, BallTree, Nothing}

    function KNNClassifier(; k::Int=5, metric::Symbol=:euclidean,
                          weights::Symbol=:uniform)
        k ≥ 1 || throw(ArgumentError("k must be ≥ 1"))
        metric in (:euclidean, :manhattan, :chebyshev) ||
            throw(ArgumentError("Unknown metric: $metric"))
        weights in (:uniform, :distance) ||
            throw(ArgumentError("Unknown weights: $weights"))

        new(Matrix{Float64}(undef, 0, 0), Int[], k, metric, weights,
            Int[], false, nothing)
    end
end

"""
    fit!(model::KNNClassifier, X::AbstractMatrix, y::AbstractVector)

Fit the KNN classifier.
"""
function fit!(model::KNNClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))
    model.k ≤ n || throw(ArgumentError("k cannot exceed number of samples"))

    model.X_train = Float64.(X)
    model.y_train = Int.(y)
    model.classes = sort(unique(y))

    # Build spatial index
    X_t = model.X_train'

    if model.metric == :euclidean
        model.tree = KDTree(X_t)
    elseif model.metric == :manhattan
        model.tree = BallTree(X_t, Cityblock())
    else
        model.tree = BallTree(X_t, Chebyshev())
    end

    model.fitted = true
    return model
end

"""
    predict(model::KNNClassifier, X::AbstractMatrix)

Predict class labels for new data.

# Returns
- Predicted class labels (majority vote among K neighbors)
"""
function predict(model::KNNClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == size(model.X_train, 2) || throw(DimensionMismatch(
        "X must have same number of features as training data"))

    # Get probabilities
    proba = predict_proba(model, X)

    # Return class with highest probability
    return [model.classes[argmax(proba[i, :])] for i in 1:size(X, 1)]
end

"""
    predict_proba(model::KNNClassifier, X::AbstractMatrix)

Predict class probabilities for new data.

From ESL Section 2.3.2: The estimated probability of class g is the
proportion of the K neighbors belonging to class g.

# Returns
- Probability matrix (n × K) where K is number of classes
"""
function predict_proba(model::KNNClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    K = length(model.classes)
    X_t = Float64.(X)'

    # Find K nearest neighbors
    indices, distances = knn(model.tree, X_t, model.k, true)

    # Compute class probabilities
    proba = zeros(n, K)

    # Create class to index mapping
    class_to_idx = Dict(c => i for (i, c) in enumerate(model.classes))

    for i in 1:n
        neighbor_idx = indices[i]
        neighbor_y = model.y_train[neighbor_idx]

        if model.weights == :uniform
            # Count votes
            for y in neighbor_y
                proba[i, class_to_idx[y]] += 1.0
            end
            proba[i, :] ./= model.k
        else  # :distance
            dists = distances[i]
            # Handle zero distances
            if any(dists .== 0)
                zero_mask = dists .== 0
                for (j, y) in enumerate(neighbor_y)
                    if zero_mask[j]
                        proba[i, class_to_idx[y]] += 1.0
                    end
                end
                proba[i, :] ./= sum(zero_mask)
            else
                w = 1.0 ./ dists
                for (j, y) in enumerate(neighbor_y)
                    proba[i, class_to_idx[y]] += w[j]
                end
                proba[i, :] ./= sum(w)
            end
        end
    end

    return proba
end

is_fitted(model::KNNClassifier) = model.fitted
n_classes(model::KNNClassifier) = model.fitted ? length(model.classes) : nothing
n_features(model::KNNClassifier) = model.fitted ? size(model.X_train, 2) : nothing

# ==============================================================================
# Radius-Based Neighbors
# ==============================================================================

"""
    RadiusNeighborsRegressor <: RegressionModel{Float64}

Radius-based neighbors regression.

Instead of using a fixed number of neighbors K, use all neighbors
within a fixed radius r of the query point.

# Fields
- `X_train::Matrix{Float64}`: Training features
- `y_train::Vector{Float64}`: Training targets
- `radius::Float64`: Search radius
- `weights::Symbol`: Weighting scheme
- `outlier_value::Float64`: Value to return when no neighbors found
- `fitted::Bool`: Whether model is fitted
"""
mutable struct RadiusNeighborsRegressor <: RegressionModel{Float64}
    X_train::Matrix{Float64}
    y_train::Vector{Float64}
    radius::Float64
    weights::Symbol
    outlier_value::Float64
    fitted::Bool
    tree::Union{KDTree, Nothing}

    function RadiusNeighborsRegressor(; radius::Float64=1.0,
                                      weights::Symbol=:uniform,
                                      outlier_value::Float64=NaN)
        radius > 0 || throw(ArgumentError("radius must be positive"))
        new(Matrix{Float64}(undef, 0, 0), Float64[], radius, weights,
            outlier_value, false, nothing)
    end
end

function fit!(model::RadiusNeighborsRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    model.X_train = Float64.(X)
    model.y_train = Float64.(y)
    model.tree = KDTree(model.X_train')
    model.fitted = true
    return model
end

function predict(model::RadiusNeighborsRegressor, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    X_t = Float64.(X)'

    # Find neighbors within radius
    indices = inrange(model.tree, X_t, model.radius, true)

    predictions = zeros(n)
    for i in 1:n
        neighbor_idx = indices[i]
        if isempty(neighbor_idx)
            predictions[i] = model.outlier_value
        else
            neighbor_y = model.y_train[neighbor_idx]
            predictions[i] = mean(neighbor_y)
        end
    end

    return predictions
end

is_fitted(model::RadiusNeighborsRegressor) = model.fitted

# ==============================================================================
# Cross-Validation for K Selection
# ==============================================================================

"""
    select_k_cv(X::AbstractMatrix, y::AbstractVector;
               k_range=1:20, cv_folds=5, task=:regression,
               metric=nothing, rng=Random.GLOBAL_RNG)

Select optimal K for KNN using cross-validation.

From ESL Section 7.10: Cross-validation is the standard approach for
selecting tuning parameters like K in KNN.

# Arguments
- `X`: Feature matrix
- `y`: Target vector
- `k_range`: Range of K values to try
- `cv_folds`: Number of cross-validation folds
- `task`: :regression or :classification
- `metric`: Evaluation metric (default: MSE for regression, error rate for classification)
- `rng`: Random number generator

# Returns
- `(best_k, cv_scores)`: Optimal K and cross-validation scores for all K values
"""
function select_k_cv(X::AbstractMatrix, y::AbstractVector;
                    k_range=1:20, cv_folds=5, task=:regression,
                    metric=nothing, rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)

    if metric === nothing
        metric = task == :regression ? mse : error_rate
    end

    # Set up cross-validation
    cv = KFold(n_folds=cv_folds, shuffle=true, rng=rng)
    splits = split(cv, n)

    # Evaluate each K
    cv_scores = Dict{Int, Vector{Float64}}()

    for k in k_range
        if k > n * (cv_folds - 1) / cv_folds
            continue  # K too large for this sample size
        end

        fold_scores = Float64[]

        for (train_idx, test_idx) in splits
            X_train = X[train_idx, :]
            X_test = X[test_idx, :]
            y_train = y[train_idx]
            y_test = y[test_idx]

            if task == :regression
                model = KNNRegressor(k=k)
                fit!(model, X_train, y_train)
                y_pred = predict(model, X_test)
            else
                model = KNNClassifier(k=k)
                fit!(model, X_train, Int.(y_train))
                y_pred = predict(model, X_test)
            end

            push!(fold_scores, metric(y_test, y_pred))
        end

        cv_scores[k] = fold_scores
    end

    # Find best K (minimizing mean CV score)
    mean_scores = Dict(k => mean(scores) for (k, scores) in cv_scores)
    best_k = argmin(mean_scores)

    return best_k, cv_scores
end
