# ==============================================================================
# Radial Basis Function Networks (ESL Section 6.7)
# ==============================================================================
#
# RBF networks use radial basis functions as hidden layer activations.
#
# Reference: ESL Section 6.7 - Radial Basis Functions and Kernels
# ==============================================================================

"""
    RBFNetwork <: RegressionModel{Float64}

Radial Basis Function Network.

From ESL Section 6.7: An RBF network has the form:
    f(x) = β₀ + ∑ₖ βₖ h(||x - μₖ||/σₖ)

where h is a radial basis function (typically Gaussian) and
{μₖ} are the centers.

# Architecture
- Input layer → RBF hidden layer → Linear output layer
- Each hidden unit computes distance to a center
- Output is linear combination of RBF activations

# Fields
- `centers`: RBF center locations (K × p)
- `widths`: RBF width parameters (K,)
- `weights`: Output layer weights (K + 1,) including intercept
- `rbf_fn`: Radial basis function to use
"""
mutable struct RBFNetwork <: RegressionModel{Float64}
    centers::Matrix{Float64}
    widths::Vector{Float64}
    weights::Vector{Float64}
    rbf_fn::Symbol
    fitted::Bool
    n_features::Int

    function RBFNetwork(n_centers::Int; rbf_fn::Symbol=:gaussian)
        rbf_fn ∈ [:gaussian, :multiquadric, :inverse_multiquadric, :thin_plate] ||
            throw(ArgumentError("Unknown RBF function: $rbf_fn"))
        new(zeros(n_centers, 0), zeros(n_centers), Float64[],
            rbf_fn, false, 0)
    end
end

"""
    rbf_gaussian(r, σ)

Gaussian RBF: φ(r) = exp(-r²/(2σ²))
"""
function rbf_gaussian(r::Real, σ::Real)
    return exp(-r^2 / (2 * σ^2))
end

"""
    rbf_multiquadric(r, σ)

Multiquadric RBF: φ(r) = √(r² + σ²)
"""
function rbf_multiquadric(r::Real, σ::Real)
    return sqrt(r^2 + σ^2)
end

"""
    rbf_inverse_multiquadric(r, σ)

Inverse multiquadric RBF: φ(r) = 1/√(r² + σ²)
"""
function rbf_inverse_multiquadric(r::Real, σ::Real)
    return 1.0 / sqrt(r^2 + σ^2)
end

"""
    rbf_thin_plate(r, σ)

Thin plate spline RBF: φ(r) = r²log(r/σ)
"""
function rbf_thin_plate(r::Real, σ::Real)
    if r < 1e-10
        return 0.0
    end
    return r^2 * log(r / σ)
end

function get_rbf_fn(name::Symbol)
    if name == :gaussian
        return rbf_gaussian
    elseif name == :multiquadric
        return rbf_multiquadric
    elseif name == :inverse_multiquadric
        return rbf_inverse_multiquadric
    elseif name == :thin_plate
        return rbf_thin_plate
    else
        throw(ArgumentError("Unknown RBF: $name"))
    end
end

"""
    compute_activations(model::RBFNetwork, X::Matrix{Float64})

Compute RBF activations for all data points.
"""
function compute_activations(model::RBFNetwork, X::Matrix{Float64})
    n = size(X, 1)
    K = size(model.centers, 1)

    rbf = get_rbf_fn(model.rbf_fn)

    # Activation matrix (n × K)
    Φ = zeros(n, K)

    for i in 1:n
        for k in 1:K
            r = sqrt(sum((X[i, :] .- model.centers[k, :]).^2))
            Φ[i, k] = rbf(r, model.widths[k])
        end
    end

    return Φ
end

"""
    fit!(model::RBFNetwork, X::AbstractMatrix, y::AbstractVector;
        center_method=:kmeans, width_method=:nearest_neighbor)

Fit RBF network.

# Training Steps
1. Select centers (k-means, random, or all data points)
2. Set widths (nearest neighbor, fixed, or global)
3. Solve linear system for output weights

# Arguments
- `center_method`: :kmeans, :random, or :all
- `width_method`: :nearest_neighbor, :fixed, or :global
"""
function fit!(model::RBFNetwork, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real};
             center_method::Symbol=:kmeans,
             width_method::Symbol=:nearest_neighbor,
             fixed_width::Float64=1.0,
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    K = size(model.centers, 1)
    model.n_features = p

    # Step 1: Select centers
    if center_method == :kmeans
        model.centers = _kmeans_centers(X_f, K; rng=rng)
    elseif center_method == :random
        idx = randperm(rng, n)[1:min(K, n)]
        model.centers = X_f[idx, :]
    elseif center_method == :all
        model.centers = copy(X_f)
        K = n
    else
        throw(ArgumentError("Unknown center method: $center_method"))
    end

    # Step 2: Set widths
    if width_method == :nearest_neighbor
        model.widths = _nearest_neighbor_widths(model.centers)
    elseif width_method == :fixed
        model.widths = fill(fixed_width, K)
    elseif width_method == :global
        # Use average pairwise distance
        avg_dist = _average_pairwise_distance(model.centers)
        model.widths = fill(avg_dist, K)
    else
        throw(ArgumentError("Unknown width method: $width_method"))
    end

    # Step 3: Compute design matrix and solve
    Φ = compute_activations(model, X_f)

    # Add intercept column
    Φ_aug = hcat(ones(n), Φ)

    # Solve least squares
    model.weights = Φ_aug \ y_f

    model.fitted = true
    return model
end

function _kmeans_centers(X::Matrix{Float64}, K::Int;
                        max_iter::Int=100, rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)

    # Initialize centers randomly
    idx = randperm(rng, n)[1:K]
    centers = X[idx, :]

    for iter in 1:max_iter
        # Assign points to nearest center
        assignments = zeros(Int, n)
        for i in 1:n
            min_dist = Inf
            for k in 1:K
                d = sum((X[i, :] .- centers[k, :]).^2)
                if d < min_dist
                    min_dist = d
                    assignments[i] = k
                end
            end
        end

        # Update centers
        new_centers = copy(centers)
        for k in 1:K
            cluster_points = X[assignments .== k, :]
            if size(cluster_points, 1) > 0
                new_centers[k, :] = mean(cluster_points, dims=1)
            end
        end

        # Check convergence
        if sum((new_centers .- centers).^2) < 1e-6
            break
        end
        centers = new_centers
    end

    return centers
end

function _nearest_neighbor_widths(centers::Matrix{Float64})
    K = size(centers, 1)
    widths = zeros(K)

    for k in 1:K
        min_dist = Inf
        for j in 1:K
            if j != k
                d = sqrt(sum((centers[k, :] .- centers[j, :]).^2))
                min_dist = min(min_dist, d)
            end
        end
        widths[k] = max(min_dist, 1e-6)  # Avoid zero width
    end

    return widths
end

function _average_pairwise_distance(X::Matrix{Float64})
    n = size(X, 1)
    total = 0.0
    count = 0
    for i in 1:n
        for j in i+1:n
            total += sqrt(sum((X[i, :] .- X[j, :]).^2))
            count += 1
        end
    end
    return total / max(count, 1)
end

function predict(model::RBFNetwork, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    X_f = Float64.(X_new)

    Φ = compute_activations(model, X_f)
    Φ_aug = hcat(ones(n), Φ)

    return Φ_aug * model.weights
end

"""
    RBFNetworkClassifier <: ClassificationModel{Int}

RBF network for classification using softmax output.
"""
mutable struct RBFNetworkClassifier <: ClassificationModel{Int}
    centers::Matrix{Float64}
    widths::Vector{Float64}
    weights::Matrix{Float64}  # (K+1) × n_classes
    rbf_fn::Symbol
    classes::Vector
    fitted::Bool
    n_features::Int

    function RBFNetworkClassifier(n_centers::Int; rbf_fn::Symbol=:gaussian)
        new(zeros(n_centers, 0), zeros(n_centers), zeros(0, 0),
            rbf_fn, [], false, 0)
    end
end

function fit!(model::RBFNetworkClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector;
             center_method::Symbol=:kmeans,
             width_method::Symbol=:nearest_neighbor,
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    model.classes = sort(unique(y))
    n_classes = length(model.classes)
    model.n_features = p

    K = size(model.centers, 1)

    # One-hot encode targets
    Y = zeros(n, n_classes)
    for (i, yi) in enumerate(y)
        class_idx = findfirst(model.classes .== yi)
        Y[i, class_idx] = 1.0
    end

    # Select centers (same as regression)
    if center_method == :kmeans
        model.centers = _kmeans_centers(X_f, K; rng=rng)
    elseif center_method == :random
        idx = randperm(rng, n)[1:min(K, n)]
        model.centers = X_f[idx, :]
    else
        throw(ArgumentError("Unknown center method: $center_method"))
    end

    # Set widths
    if width_method == :nearest_neighbor
        model.widths = _nearest_neighbor_widths(model.centers)
    else
        avg_dist = _average_pairwise_distance(model.centers)
        model.widths = fill(avg_dist, K)
    end

    # Compute activations
    rbf = get_rbf_fn(model.rbf_fn)
    Φ = zeros(n, K)
    for i in 1:n
        for k in 1:K
            r = sqrt(sum((X_f[i, :] .- model.centers[k, :]).^2))
            Φ[i, k] = rbf(r, model.widths[k])
        end
    end

    Φ_aug = hcat(ones(n), Φ)

    # Solve for weights (multi-class)
    model.weights = Φ_aug \ Y

    model.fitted = true
    return model
end

function predict(model::RBFNetworkClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    proba = predict_proba(model, X_new)
    return [model.classes[argmax(proba[i, :])] for i in 1:size(X_new, 1)]
end

function predict_proba(model::RBFNetworkClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    X_f = Float64.(X_new)
    K = size(model.centers, 1)

    rbf = get_rbf_fn(model.rbf_fn)
    Φ = zeros(n, K)
    for i in 1:n
        for k in 1:K
            r = sqrt(sum((X_f[i, :] .- model.centers[k, :]).^2))
            Φ[i, k] = rbf(r, model.widths[k])
        end
    end

    Φ_aug = hcat(ones(n), Φ)
    scores = Φ_aug * model.weights

    # Softmax normalization
    proba = similar(scores)
    for i in 1:n
        max_score = maximum(scores[i, :])
        exp_scores = exp.(scores[i, :] .- max_score)
        proba[i, :] = exp_scores ./ sum(exp_scores)
    end

    return proba
end

"""
    normalized_rbf_network(X, y; n_centers, λ=0.1)

Normalized RBF network (Moody & Darken, 1989).

Output is normalized by sum of RBF activations:
    f(x) = ∑ₖ wₖ φ(x, μₖ) / ∑ₖ φ(x, μₖ)

This is equivalent to Nadaraya-Watson kernel regression
when using Gaussian RBFs.
"""
function normalized_rbf_network(X::AbstractMatrix{<:Real},
                               y::AbstractVector{<:Real};
                               n_centers::Int=20, λ::Float64=0.1,
                               rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # K-means for centers
    centers = _kmeans_centers(X_f, n_centers; rng=rng)
    widths = _nearest_neighbor_widths(centers)

    # Compute normalized activations
    Φ = zeros(n, n_centers)
    for i in 1:n
        total = 0.0
        for k in 1:n_centers
            r = sqrt(sum((X_f[i, :] .- centers[k, :]).^2))
            Φ[i, k] = rbf_gaussian(r, widths[k])
            total += Φ[i, k]
        end
        if total > 0
            Φ[i, :] ./= total
        end
    end

    # Regularized least squares
    weights = (Φ' * Φ + λ * I(n_centers)) \ (Φ' * y_f)

    # Prediction function
    function predict_fn(X_new)
        m = size(X_new, 1)
        X_new_f = Float64.(X_new)

        Φ_new = zeros(m, n_centers)
        for i in 1:m
            total = 0.0
            for k in 1:n_centers
                r = sqrt(sum((X_new_f[i, :] .- centers[k, :]).^2))
                Φ_new[i, k] = rbf_gaussian(r, widths[k])
                total += Φ_new[i, k]
            end
            if total > 0
                Φ_new[i, :] ./= total
            end
        end

        return Φ_new * weights
    end

    return (predict=predict_fn, centers=centers, widths=widths, weights=weights)
end

is_fitted(model::RBFNetwork) = model.fitted
is_fitted(model::RBFNetworkClassifier) = model.fitted

function Base.show(io::IO, model::RBFNetwork)
    K = size(model.centers, 1)
    if model.fitted
        print(io, "RBFNetwork($K centers, $(model.rbf_fn), fitted)")
    else
        print(io, "RBFNetwork($K centers, $(model.rbf_fn))")
    end
end

export RBFNetwork, RBFNetworkClassifier
export rbf_gaussian, rbf_multiquadric, rbf_inverse_multiquadric, rbf_thin_plate
export compute_activations, normalized_rbf_network
