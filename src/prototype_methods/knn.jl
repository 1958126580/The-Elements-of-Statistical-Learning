# ==============================================================================
# K-Nearest Neighbors (ESL Section 13.3)
# ==============================================================================
#
# K-nearest neighbors classification and regression.
#
# Reference: ESL Section 13.3 - k-Nearest Neighbors
# ==============================================================================

"""
    AbstractDistance

Abstract type for distance functions.
"""
abstract type AbstractDistance end

"""
    EuclideanDistance <: AbstractDistance

Standard Euclidean distance: d(x, y) = √∑(xᵢ - yᵢ)²
"""
struct EuclideanDistance <: AbstractDistance end

function (::EuclideanDistance)(x::AbstractVector, y::AbstractVector)
    return sqrt(sum((x .- y).^2))
end

"""
    ManhattanDistance <: AbstractDistance

Manhattan (L1) distance: d(x, y) = ∑|xᵢ - yᵢ|
"""
struct ManhattanDistance <: AbstractDistance end

function (::ManhattanDistance)(x::AbstractVector, y::AbstractVector)
    return sum(abs.(x .- y))
end

"""
    ChebyshevDistance <: AbstractDistance

Chebyshev (L∞) distance: d(x, y) = max|xᵢ - yᵢ|
"""
struct ChebyshevDistance <: AbstractDistance end

function (::ChebyshevDistance)(x::AbstractVector, y::AbstractVector)
    return maximum(abs.(x .- y))
end

"""
    MinkowskiDistance <: AbstractDistance

Minkowski distance: d(x, y) = (∑|xᵢ - yᵢ|^p)^(1/p)
"""
struct MinkowskiDistance <: AbstractDistance
    p::Float64

    MinkowskiDistance(p::Float64=2.0) = new(p)
end

function (d::MinkowskiDistance)(x::AbstractVector, y::AbstractVector)
    return sum(abs.(x .- y).^d.p)^(1/d.p)
end

"""
    MahalanobisDistance <: AbstractDistance

Mahalanobis distance: d(x, y) = √((x-y)'Σ⁻¹(x-y))

Uses inverse covariance matrix for normalization.
"""
struct MahalanobisDistance <: AbstractDistance
    Σ_inv::Matrix{Float64}

    function MahalanobisDistance(X::AbstractMatrix)
        Σ = cov(X)
        Σ_inv = inv(Σ + 1e-6 * I(size(Σ, 1)))
        new(Σ_inv)
    end
end

function (d::MahalanobisDistance)(x::AbstractVector, y::AbstractVector)
    diff = x .- y
    return sqrt(dot(diff, d.Σ_inv * diff))
end

"""
    KNNClassifier <: ClassificationModel{Int}

K-Nearest Neighbors classifier.

From ESL Section 13.3: For classification, KNN assigns the class
that appears most frequently among the k nearest neighbors.

# Fields
- `k`: Number of neighbors
- `distance`: Distance function
- `weights`: :uniform or :distance
"""
mutable struct KNNClassifier <: ClassificationModel{Int}
    k::Int
    distance::AbstractDistance
    weights::Symbol

    X_train::Matrix{Float64}
    y_train::Vector
    classes::Vector
    fitted::Bool

    function KNNClassifier(; k::Int=5, distance::AbstractDistance=EuclideanDistance(),
                          weights::Symbol=:uniform)
        k >= 1 || throw(ArgumentError("k must be >= 1"))
        weights ∈ [:uniform, :distance] ||
            throw(ArgumentError("weights must be :uniform or :distance"))
        new(k, distance, weights, zeros(0, 0), [], [], false)
    end
end

function fit!(model::KNNClassifier, X::AbstractMatrix{<:Real}, y::AbstractVector)
    model.X_train = Float64.(X)
    model.y_train = y
    model.classes = sort(unique(y))
    model.fitted = true
    return model
end

function predict(model::KNNClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)
    n_train = size(model.X_train, 1)

    predictions = Vector{eltype(model.y_train)}(undef, m)

    for i in 1:m
        # Compute distances to all training points
        distances = [model.distance(X_f[i, :], model.X_train[j, :])
                    for j in 1:n_train]

        # Find k nearest neighbors
        neighbor_idx = partialsortperm(distances, 1:model.k)
        neighbor_labels = model.y_train[neighbor_idx]
        neighbor_dists = distances[neighbor_idx]

        # Weighted voting
        votes = Dict{eltype(model.y_train), Float64}()
        for (label, d) in zip(neighbor_labels, neighbor_dists)
            if model.weights == :uniform
                w = 1.0
            else  # :distance
                w = 1.0 / max(d, 1e-10)
            end
            votes[label] = get(votes, label, 0.0) + w
        end

        predictions[i] = argmax(votes)
    end

    return predictions
end

function predict_proba(model::KNNClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    n_classes = length(model.classes)
    X_f = Float64.(X_new)
    n_train = size(model.X_train, 1)

    proba = zeros(m, n_classes)

    for i in 1:m
        distances = [model.distance(X_f[i, :], model.X_train[j, :])
                    for j in 1:n_train]

        neighbor_idx = partialsortperm(distances, 1:model.k)
        neighbor_labels = model.y_train[neighbor_idx]
        neighbor_dists = distances[neighbor_idx]

        for (label, d) in zip(neighbor_labels, neighbor_dists)
            class_idx = findfirst(model.classes .== label)
            if model.weights == :uniform
                w = 1.0
            else
                w = 1.0 / max(d, 1e-10)
            end
            proba[i, class_idx] += w
        end

        proba[i, :] ./= sum(proba[i, :])
    end

    return proba
end

"""
    KNNRegressor <: RegressionModel{Float64}

K-Nearest Neighbors regressor.

For regression, KNN averages the target values of k nearest neighbors.
"""
mutable struct KNNRegressor <: RegressionModel{Float64}
    k::Int
    distance::AbstractDistance
    weights::Symbol

    X_train::Matrix{Float64}
    y_train::Vector{Float64}
    fitted::Bool

    function KNNRegressor(; k::Int=5, distance::AbstractDistance=EuclideanDistance(),
                         weights::Symbol=:uniform)
        k >= 1 || throw(ArgumentError("k must be >= 1"))
        new(k, distance, weights, zeros(0, 0), Float64[], false)
    end
end

function fit!(model::KNNRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    model.X_train = Float64.(X)
    model.y_train = Float64.(y)
    model.fitted = true
    return model
end

function predict(model::KNNRegressor, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)
    n_train = size(model.X_train, 1)

    predictions = zeros(m)

    for i in 1:m
        distances = [model.distance(X_f[i, :], model.X_train[j, :])
                    for j in 1:n_train]

        neighbor_idx = partialsortperm(distances, 1:model.k)
        neighbor_values = model.y_train[neighbor_idx]
        neighbor_dists = distances[neighbor_idx]

        if model.weights == :uniform
            predictions[i] = mean(neighbor_values)
        else  # :distance
            weights = 1.0 ./ max.(neighbor_dists, 1e-10)
            predictions[i] = sum(weights .* neighbor_values) / sum(weights)
        end
    end

    return predictions
end

"""
    optimal_k_cv(X, y; k_range=1:20, cv_folds=5)

Find optimal k using cross-validation.
"""
function optimal_k_cv(X::AbstractMatrix{<:Real}, y::AbstractVector;
                     k_range::AbstractRange=1:20, cv_folds::Int=5,
                     task::Symbol=:classification,
                     rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    folds = partition_indices(n, cv_folds; rng=rng)

    cv_scores = zeros(length(k_range))

    for (i, k) in enumerate(k_range)
        fold_scores = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:cv_folds if j != fold]...)

            if task == :classification
                model = KNNClassifier(k=k)
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ = predict(model, X[test_idx, :])
                push!(fold_scores, mean(ŷ .== y[test_idx]))
            else
                model = KNNRegressor(k=k)
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ = predict(model, X[test_idx, :])
                push!(fold_scores, -mean((ŷ .- y[test_idx]).^2))  # Negative MSE
            end
        end

        cv_scores[i] = mean(fold_scores)
    end

    best_idx = argmax(cv_scores)
    return (k=k_range[best_idx], scores=cv_scores, k_range=collect(k_range))
end

"""
    radius_neighbors(X_train, x_query, radius; distance)

Find all neighbors within a given radius.
"""
function radius_neighbors(X_train::Matrix{Float64}, x_query::AbstractVector,
                         radius::Float64; distance::AbstractDistance=EuclideanDistance())
    n = size(X_train, 1)
    neighbors = Int[]

    for i in 1:n
        d = distance(X_train[i, :], x_query)
        if d <= radius
            push!(neighbors, i)
        end
    end

    return neighbors
end

"""
    AdaptiveKNN

Adaptive KNN with variable k based on local density.

Uses larger k in sparse regions and smaller k in dense regions.
"""
mutable struct AdaptiveKNN <: ClassificationModel{Int}
    k_min::Int
    k_max::Int
    distance::AbstractDistance

    X_train::Matrix{Float64}
    y_train::Vector
    local_density::Vector{Float64}
    classes::Vector
    fitted::Bool

    function AdaptiveKNN(; k_min::Int=1, k_max::Int=20,
                        distance::AbstractDistance=EuclideanDistance())
        new(k_min, k_max, distance, zeros(0, 0), [], Float64[], [], false)
    end
end

function fit!(model::AdaptiveKNN, X::AbstractMatrix{<:Real}, y::AbstractVector)
    n = size(X, 1)
    model.X_train = Float64.(X)
    model.y_train = y
    model.classes = sort(unique(y))

    # Compute local density for each training point
    model.local_density = zeros(n)
    k_density = min(model.k_max, n - 1)

    for i in 1:n
        distances = [i == j ? Inf : model.distance(model.X_train[i, :], model.X_train[j, :])
                    for j in 1:n]
        k_nearest = partialsort(distances, k_density)
        model.local_density[i] = 1.0 / max(k_nearest, 1e-10)
    end

    model.fitted = true
    return model
end

function predict(model::AdaptiveKNN, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)
    n_train = size(model.X_train, 1)

    predictions = Vector{eltype(model.y_train)}(undef, m)

    for i in 1:m
        distances = [model.distance(X_f[i, :], model.X_train[j, :])
                    for j in 1:n_train]

        # Estimate local density at query point
        sorted_dists = sort(distances)
        local_density = 1.0 / max(sorted_dists[model.k_max], 1e-10)

        # Adaptive k based on density
        density_ratio = local_density / mean(model.local_density)
        k = round(Int, model.k_min + (model.k_max - model.k_min) / max(density_ratio, 0.1))
        k = clamp(k, model.k_min, min(model.k_max, n_train))

        # Classify
        neighbor_idx = partialsortperm(distances, 1:k)
        neighbor_labels = model.y_train[neighbor_idx]

        votes = Dict{eltype(model.y_train), Int}()
        for label in neighbor_labels
            votes[label] = get(votes, label, 0) + 1
        end

        predictions[i] = argmax(votes)
    end

    return predictions
end

is_fitted(model::KNNClassifier) = model.fitted
is_fitted(model::KNNRegressor) = model.fitted
is_fitted(model::AdaptiveKNN) = model.fitted

function Base.show(io::IO, model::KNNClassifier)
    if model.fitted
        print(io, "KNNClassifier(k=$(model.k), n=$(size(model.X_train, 1)))")
    else
        print(io, "KNNClassifier(k=$(model.k))")
    end
end

export AbstractDistance, EuclideanDistance, ManhattanDistance
export ChebyshevDistance, MinkowskiDistance, MahalanobisDistance
export KNNClassifier, KNNRegressor, AdaptiveKNN
export optimal_k_cv, radius_neighbors
