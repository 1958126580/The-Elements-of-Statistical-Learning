# ==============================================================================
# Learning Vector Quantization (ESL Section 13.3.2)
# ==============================================================================
#
# LVQ: competitive learning for prototype-based classification.
#
# Reference: ESL Section 13.3.2 - Adaptive Nearest-Neighbor Methods
# ==============================================================================

"""
    LVQ1 <: ClassificationModel{Int}

Learning Vector Quantization (Kohonen, 1990).

From ESL Section 13.3.2: LVQ positions prototypes adaptively to
improve classification performance.

# Algorithm
1. Initialize prototypes (e.g., using k-means per class)
2. For each training point:
   a. Find nearest prototype
   b. If classes match: move prototype toward point
   c. If classes differ: move prototype away from point

# Update Rule
    mⱼ ← mⱼ + α(xᵢ - mⱼ)  if yᵢ = class(mⱼ)
    mⱼ ← mⱼ - α(xᵢ - mⱼ)  otherwise

# Fields
- `n_prototypes_per_class`: Number of prototypes per class
- `learning_rate`: Initial learning rate
- `n_epochs`: Number of training epochs
"""
mutable struct LVQ1 <: ClassificationModel{Int}
    n_prototypes_per_class::Int
    learning_rate::Float64
    n_epochs::Int

    prototypes::Matrix{Float64}
    prototype_labels::Vector
    classes::Vector
    fitted::Bool

    function LVQ1(; n_prototypes_per_class::Int=1,
                 learning_rate::Float64=0.1, n_epochs::Int=100)
        new(n_prototypes_per_class, learning_rate, n_epochs,
            zeros(0, 0), [], [], false)
    end
end

function fit!(model::LVQ1, X::AbstractMatrix{<:Real}, y::AbstractVector;
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    model.classes = sort(unique(y))
    n_classes = length(model.classes)

    # Initialize prototypes using k-means per class
    total_prototypes = n_classes * model.n_prototypes_per_class
    model.prototypes = zeros(total_prototypes, p)
    model.prototype_labels = []

    proto_idx = 1
    for class in model.classes
        class_mask = y .== class
        X_class = X_f[class_mask, :]
        n_class = size(X_class, 1)

        if n_class >= model.n_prototypes_per_class
            # K-means initialization
            centers = _kmeans_init(X_class, model.n_prototypes_per_class; rng=rng)
            for k in 1:model.n_prototypes_per_class
                model.prototypes[proto_idx, :] = centers[k, :]
                push!(model.prototype_labels, class)
                proto_idx += 1
            end
        else
            # Use all class points as prototypes
            for i in 1:n_class
                model.prototypes[proto_idx, :] = X_class[i, :]
                push!(model.prototype_labels, class)
                proto_idx += 1
            end
            # Fill remaining with copies
            for i in n_class+1:model.n_prototypes_per_class
                model.prototypes[proto_idx, :] = X_class[rand(rng, 1:n_class), :]
                push!(model.prototype_labels, class)
                proto_idx += 1
            end
        end
    end

    # Training
    for epoch in 1:model.n_epochs
        α = model.learning_rate * (1 - epoch / model.n_epochs)  # Decay

        perm = randperm(rng, n)
        for i in perm
            # Find nearest prototype
            dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                    for j in 1:total_prototypes]
            j_nearest = argmin(dists)

            # Update
            if model.prototype_labels[j_nearest] == y[i]
                # Attract
                model.prototypes[j_nearest, :] .+= α .* (X_f[i, :] .- model.prototypes[j_nearest, :])
            else
                # Repel
                model.prototypes[j_nearest, :] .-= α .* (X_f[i, :] .- model.prototypes[j_nearest, :])
            end
        end
    end

    model.fitted = true
    return model
end

function _kmeans_init(X::Matrix{Float64}, k::Int; rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    idx = randperm(rng, n)[1:min(k, n)]
    centers = X[idx, :]

    # Few iterations of k-means
    for iter in 1:10
        # Assign
        assignments = zeros(Int, n)
        for i in 1:n
            dists = [sum((X[i, :] .- centers[j, :]).^2) for j in 1:k]
            assignments[i] = argmin(dists)
        end

        # Update
        new_centers = copy(centers)
        for j in 1:k
            cluster_points = X[assignments .== j, :]
            if size(cluster_points, 1) > 0
                new_centers[j, :] = mean(cluster_points, dims=1)
            end
        end
        centers = new_centers
    end

    return centers
end

function predict(model::LVQ1, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)
    n_proto = size(model.prototypes, 1)

    predictions = Vector{eltype(model.prototype_labels)}(undef, m)

    for i in 1:m
        dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                for j in 1:n_proto]
        j_nearest = argmin(dists)
        predictions[i] = model.prototype_labels[j_nearest]
    end

    return predictions
end

"""
    LVQ21 <: ClassificationModel{Int}

LVQ 2.1: Improved version that updates two prototypes.

When the nearest and second-nearest prototypes have different labels,
and the point is near the decision boundary, update both:
- Move same-class prototype toward point
- Move different-class prototype away from point

This better refines the decision boundary.
"""
mutable struct LVQ21 <: ClassificationModel{Int}
    n_prototypes_per_class::Int
    learning_rate::Float64
    n_epochs::Int
    window_width::Float64  # Width of window around decision boundary

    prototypes::Matrix{Float64}
    prototype_labels::Vector
    classes::Vector
    fitted::Bool

    function LVQ21(; n_prototypes_per_class::Int=1,
                  learning_rate::Float64=0.1, n_epochs::Int=100,
                  window_width::Float64=0.3)
        new(n_prototypes_per_class, learning_rate, n_epochs, window_width,
            zeros(0, 0), [], [], false)
    end
end

function fit!(model::LVQ21, X::AbstractMatrix{<:Real}, y::AbstractVector;
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    model.classes = sort(unique(y))
    n_classes = length(model.classes)

    # Initialize (same as LVQ1)
    total_prototypes = n_classes * model.n_prototypes_per_class
    model.prototypes = zeros(total_prototypes, p)
    model.prototype_labels = []

    proto_idx = 1
    for class in model.classes
        class_mask = y .== class
        X_class = X_f[class_mask, :]

        centers = _kmeans_init(X_class, model.n_prototypes_per_class; rng=rng)
        for k in 1:model.n_prototypes_per_class
            model.prototypes[proto_idx, :] = centers[k, :]
            push!(model.prototype_labels, class)
            proto_idx += 1
        end
    end

    # Window condition: (d_c/d_w) ∈ ((1-s)/(1+s), (1+s)/(1-s))
    s = model.window_width
    w_low = (1 - s) / (1 + s)
    w_high = (1 + s) / (1 - s)

    # Training
    for epoch in 1:model.n_epochs
        α = model.learning_rate * (1 - epoch / model.n_epochs)

        perm = randperm(rng, n)
        for i in perm
            dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                    for j in 1:total_prototypes]

            sorted_idx = sortperm(dists)
            j1, j2 = sorted_idx[1], sorted_idx[2]
            d1, d2 = sqrt(dists[j1]), sqrt(dists[j2])

            label1 = model.prototype_labels[j1]
            label2 = model.prototype_labels[j2]

            # Check if in window and different labels
            if label1 != label2 && w_low < d1/d2 < w_high
                # Find which one is correct
                if label1 == y[i]
                    j_correct, j_wrong = j1, j2
                elseif label2 == y[i]
                    j_correct, j_wrong = j2, j1
                else
                    continue  # Neither is correct
                end

                # Update both
                model.prototypes[j_correct, :] .+= α .* (X_f[i, :] .- model.prototypes[j_correct, :])
                model.prototypes[j_wrong, :] .-= α .* (X_f[i, :] .- model.prototypes[j_wrong, :])
            end
        end
    end

    model.fitted = true
    return model
end

function predict(model::LVQ21, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)
    n_proto = size(model.prototypes, 1)

    predictions = Vector{eltype(model.prototype_labels)}(undef, m)

    for i in 1:m
        dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                for j in 1:n_proto]
        predictions[i] = model.prototype_labels[argmin(dists)]
    end

    return predictions
end

"""
    LVQ3 <: ClassificationModel{Int}

LVQ3: Further improvement with stabilization.

Adds a slow learning term for correct classifications to prevent
prototypes from drifting too far.
"""
mutable struct LVQ3 <: ClassificationModel{Int}
    n_prototypes_per_class::Int
    learning_rate::Float64
    n_epochs::Int
    window_width::Float64
    stabilize_rate::Float64  # ε for stabilization

    prototypes::Matrix{Float64}
    prototype_labels::Vector
    classes::Vector
    fitted::Bool

    function LVQ3(; n_prototypes_per_class::Int=1,
                 learning_rate::Float64=0.1, n_epochs::Int=100,
                 window_width::Float64=0.3, stabilize_rate::Float64=0.1)
        new(n_prototypes_per_class, learning_rate, n_epochs,
            window_width, stabilize_rate,
            zeros(0, 0), [], [], false)
    end
end

function fit!(model::LVQ3, X::AbstractMatrix{<:Real}, y::AbstractVector;
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    model.classes = sort(unique(y))
    n_classes = length(model.classes)

    # Initialize
    total_prototypes = n_classes * model.n_prototypes_per_class
    model.prototypes = zeros(total_prototypes, p)
    model.prototype_labels = []

    proto_idx = 1
    for class in model.classes
        class_mask = y .== class
        X_class = X_f[class_mask, :]

        centers = _kmeans_init(X_class, model.n_prototypes_per_class; rng=rng)
        for k in 1:model.n_prototypes_per_class
            model.prototypes[proto_idx, :] = centers[k, :]
            push!(model.prototype_labels, class)
            proto_idx += 1
        end
    end

    s = model.window_width
    w_low = (1 - s) / (1 + s)
    w_high = (1 + s) / (1 - s)
    ε = model.stabilize_rate

    for epoch in 1:model.n_epochs
        α = model.learning_rate * (1 - epoch / model.n_epochs)

        perm = randperm(rng, n)
        for i in perm
            dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                    for j in 1:total_prototypes]

            sorted_idx = sortperm(dists)
            j1, j2 = sorted_idx[1], sorted_idx[2]
            d1, d2 = sqrt(dists[j1]), sqrt(dists[j2])

            label1 = model.prototype_labels[j1]
            label2 = model.prototype_labels[j2]

            # Check window condition
            in_window = w_low < d1/d2 < w_high

            if label1 == y[i] && label2 == y[i]
                # Both are correct class - stabilize
                model.prototypes[j1, :] .+= ε * α .* (X_f[i, :] .- model.prototypes[j1, :])
                model.prototypes[j2, :] .+= ε * α .* (X_f[i, :] .- model.prototypes[j2, :])
            elseif in_window && label1 != label2
                # In window, different labels
                if label1 == y[i]
                    j_correct, j_wrong = j1, j2
                elseif label2 == y[i]
                    j_correct, j_wrong = j2, j1
                else
                    continue
                end

                model.prototypes[j_correct, :] .+= α .* (X_f[i, :] .- model.prototypes[j_correct, :])
                model.prototypes[j_wrong, :] .-= α .* (X_f[i, :] .- model.prototypes[j_wrong, :])
            end
        end
    end

    model.fitted = true
    return model
end

function predict(model::LVQ3, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)
    n_proto = size(model.prototypes, 1)

    predictions = Vector{eltype(model.prototype_labels)}(undef, m)

    for i in 1:m
        dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                for j in 1:n_proto]
        predictions[i] = model.prototype_labels[argmin(dists)]
    end

    return predictions
end

"""
    NeuralGas

Neural Gas algorithm for topology-preserving clustering.

A variant of competitive learning that uses soft neighborhood
adaptation, allowing multiple prototypes to update.
"""
mutable struct NeuralGas
    n_prototypes::Int
    learning_rate::Float64
    n_epochs::Int
    λ_initial::Float64  # Initial neighborhood size

    prototypes::Matrix{Float64}
    fitted::Bool

    function NeuralGas(; n_prototypes::Int=10, learning_rate::Float64=0.1,
                      n_epochs::Int=100, λ_initial::Float64=5.0)
        new(n_prototypes, learning_rate, n_epochs, λ_initial,
            zeros(0, 0), false)
    end
end

function fit!(model::NeuralGas, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Initialize prototypes randomly
    idx = randperm(rng, n)[1:model.n_prototypes]
    model.prototypes = X_f[idx, :]

    for epoch in 1:model.n_epochs
        α = model.learning_rate * (1 - epoch / model.n_epochs)
        λ = model.λ_initial * exp(-epoch / model.n_epochs * 5)

        perm = randperm(rng, n)
        for i in perm
            # Compute distances and rank prototypes
            dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                    for j in 1:model.n_prototypes]
            ranks = sortperm(sortperm(dists))  # Ranks 1, 2, ..., K

            # Update all prototypes with exponentially decaying influence
            for j in 1:model.n_prototypes
                h = exp(-(ranks[j] - 1) / λ)  # Neighborhood function
                model.prototypes[j, :] .+= α * h .* (X_f[i, :] .- model.prototypes[j, :])
            end
        end
    end

    model.fitted = true
    return model
end

function transform(model::NeuralGas, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    # Return cluster assignments
    assignments = zeros(Int, m)
    for i in 1:m
        dists = [sum((X_f[i, :] .- model.prototypes[j, :]).^2)
                for j in 1:model.n_prototypes]
        assignments[i] = argmin(dists)
    end

    return assignments
end

is_fitted(model::LVQ1) = model.fitted
is_fitted(model::LVQ21) = model.fitted
is_fitted(model::LVQ3) = model.fitted
is_fitted(model::NeuralGas) = model.fitted

export LVQ1, LVQ21, LVQ3, NeuralGas
