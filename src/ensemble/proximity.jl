# ==============================================================================
# Proximity Measures for Ensemble Methods (ESL Section 15.3.3)
# ==============================================================================
#
# Proximity matrices and related applications from random forests.
#
# Reference: ESL Section 15.3.3 - Proximity Plots
# ==============================================================================

"""
    ProximityMatrix

Proximity matrix from ensemble methods.

From ESL Section 15.3.3: The proximity between two observations is
the proportion of trees in which they end up in the same terminal node.

# Fields
- `matrix`: n × n proximity matrix (symmetric, values in [0,1])
- `n_trees`: Number of trees used to compute proximities
"""
struct ProximityMatrix
    matrix::Matrix{Float64}
    n_trees::Int
end

"""
    compute_proximity(model, X::AbstractMatrix)

Compute proximity matrix from a tree ensemble.

Two observations are proximal if they frequently land in the same
terminal node across trees.
"""
function compute_proximity(model, X::AbstractMatrix{<:Real})
    if !hasproperty(model, :trees)
        throw(ArgumentError("Model must have trees field"))
    end

    n = size(X, 1)
    X_f = Float64.(X)

    proximity = zeros(n, n)
    n_trees = length(model.trees)

    for tree in model.trees
        # Get terminal node IDs for all observations
        node_ids = _get_terminal_nodes(tree, X_f)

        # Increment proximity for pairs in same node
        for i in 1:n
            for j in i:n
                if node_ids[i] == node_ids[j]
                    proximity[i, j] += 1
                    proximity[j, i] += 1
                end
            end
        end
    end

    # Normalize by number of trees
    proximity ./= n_trees

    # Diagonal should be 1
    for i in 1:n
        proximity[i, i] = 1.0
    end

    return ProximityMatrix(proximity, n_trees)
end

"""
    _get_terminal_nodes(tree, X::Matrix{Float64})

Get terminal node ID for each observation.
"""
function _get_terminal_nodes(tree, X::Matrix{Float64})
    n = size(X, 1)
    node_ids = zeros(Int, n)

    for i in 1:n
        node_ids[i] = _get_terminal_node_id(tree, X[i, :], 1)
    end

    return node_ids
end

function _get_terminal_node_id(node, x::AbstractVector, current_id::Int)
    if node === nothing
        return current_id
    end

    if hasproperty(node, :is_leaf) && node.is_leaf
        return current_id
    end

    if hasproperty(node, :feature) && hasproperty(node, :threshold)
        if x[node.feature] <= node.threshold
            return _get_terminal_node_id(node.left, x, 2 * current_id)
        else
            return _get_terminal_node_id(node.right, x, 2 * current_id + 1)
        end
    end

    return current_id
end

"""
    proximity_to_distance(prox::ProximityMatrix)

Convert proximity to distance matrix: d = √(1 - proximity)
"""
function proximity_to_distance(prox::ProximityMatrix)
    return sqrt.(1.0 .- prox.matrix)
end

"""
    proximity_mds(prox::ProximityMatrix; n_components=2)

Multidimensional scaling of proximity matrix.

Project observations to low-dimensional space preserving proximities.
Useful for visualization of high-dimensional data structure.
"""
function proximity_mds(prox::ProximityMatrix; n_components::Int=2)
    n = size(prox.matrix, 1)

    # Convert to distance
    D = proximity_to_distance(prox)

    # Classical MDS (Torgerson)
    # Double centering
    D_sq = D.^2
    H = I(n) - ones(n, n) / n
    B = -0.5 * H * D_sq * H

    # Eigendecomposition
    B_sym = Symmetric(B)
    eigen_result = eigen(B_sym)

    # Sort by eigenvalue (descending)
    perm = sortperm(eigen_result.values, rev=true)
    eigenvalues = eigen_result.values[perm]
    eigenvectors = eigen_result.vectors[:, perm]

    # Take top components
    coords = eigenvectors[:, 1:n_components] *
             Diagonal(sqrt.(max.(eigenvalues[1:n_components], 0.0)))

    return (coordinates=coords, eigenvalues=eigenvalues[1:n_components])
end

"""
    outlier_measure(prox::ProximityMatrix, y::AbstractVector)

Compute outlier measure based on proximities.

From ESL: Outliers have small proximities to other observations
in the same class.

Outlier(i) = n / ∑ⱼ∈class(i) prox(i,j)²
"""
function outlier_measure(prox::ProximityMatrix, y::AbstractVector)
    n = size(prox.matrix, 1)
    classes = unique(y)

    outlier_scores = zeros(n)

    for class in classes
        class_idx = findall(y .== class)
        n_class = length(class_idx)

        for i in class_idx
            # Sum of squared proximities to same-class observations
            sum_prox_sq = 0.0
            for j in class_idx
                if i != j
                    sum_prox_sq += prox.matrix[i, j]^2
                end
            end

            # Outlier measure (high = outlier)
            if sum_prox_sq > 0
                outlier_scores[i] = n_class / sum_prox_sq
            else
                outlier_scores[i] = Inf
            end
        end
    end

    # Normalize within class
    for class in classes
        class_idx = findall(y .== class)
        class_scores = outlier_scores[class_idx]
        med = median(class_scores[isfinite.(class_scores)])
        if med > 0
            outlier_scores[class_idx] ./= med
        end
    end

    return outlier_scores
end

"""
    prototype_selection(prox::ProximityMatrix, y::AbstractVector; k=1)

Select prototype observations for each class.

Prototypes are observations with highest average proximity to
other members of their class.
"""
function prototype_selection(prox::ProximityMatrix, y::AbstractVector;
                            k::Int=1)
    classes = unique(y)
    prototypes = Dict{eltype(y), Vector{Int}}()

    for class in classes
        class_idx = findall(y .== class)
        n_class = length(class_idx)

        # Compute average proximity to same-class observations
        avg_prox = zeros(n_class)
        for (i, idx_i) in enumerate(class_idx)
            for idx_j in class_idx
                if idx_i != idx_j
                    avg_prox[i] += prox.matrix[idx_i, idx_j]
                end
            end
            avg_prox[i] /= (n_class - 1)
        end

        # Select top k prototypes
        top_k = sortperm(avg_prox, rev=true)[1:min(k, n_class)]
        prototypes[class] = class_idx[top_k]
    end

    return prototypes
end

"""
    missing_value_proximity_imputation(prox::ProximityMatrix, X::AbstractMatrix,
                                       missing_mask::AbstractMatrix)

Impute missing values using proximity-weighted averages.

For missing value X[i,j], use weighted average of X[:,j] where
weights are proximities to observation i.
"""
function missing_value_proximity_imputation(prox::ProximityMatrix,
                                           X::AbstractMatrix{<:Real},
                                           missing_mask::AbstractMatrix{Bool})
    n, p = size(X)
    X_imputed = Float64.(X)

    for i in 1:n
        for j in 1:p
            if missing_mask[i, j]
                # Get observations with non-missing values for feature j
                valid_idx = findall(.!missing_mask[:, j])

                if isempty(valid_idx)
                    continue
                end

                # Proximity-weighted average
                weights = prox.matrix[i, valid_idx]
                sum_weights = sum(weights)

                if sum_weights > 0
                    X_imputed[i, j] = sum(weights .* X[valid_idx, j]) / sum_weights
                else
                    X_imputed[i, j] = mean(X[valid_idx, j])
                end
            end
        end
    end

    return X_imputed
end

"""
    proximity_clustering(prox::ProximityMatrix; n_clusters=2)

Cluster observations based on proximity matrix.

Uses hierarchical clustering on the distance matrix derived from proximities.
"""
function proximity_clustering(prox::ProximityMatrix; n_clusters::Int=2)
    n = size(prox.matrix, 1)
    dist = proximity_to_distance(prox)

    # Hierarchical clustering (Ward's method approximation)
    clusters = collect(1:n)  # Each observation starts in its own cluster
    cluster_members = Dict(i => [i] for i in 1:n)

    while length(unique(clusters)) > n_clusters
        # Find closest pair of clusters
        best_dist = Inf
        best_i, best_j = 0, 0

        unique_clusters = unique(clusters)
        for (ci, c1) in enumerate(unique_clusters)
            for c2 in unique_clusters[ci+1:end]
                # Average linkage distance
                members1 = cluster_members[c1]
                members2 = cluster_members[c2]

                avg_dist = 0.0
                for m1 in members1
                    for m2 in members2
                        avg_dist += dist[m1, m2]
                    end
                end
                avg_dist /= (length(members1) * length(members2))

                if avg_dist < best_dist
                    best_dist = avg_dist
                    best_i, best_j = c1, c2
                end
            end
        end

        # Merge clusters
        for i in 1:n
            if clusters[i] == best_j
                clusters[i] = best_i
            end
        end
        append!(cluster_members[best_i], cluster_members[best_j])
        delete!(cluster_members, best_j)
    end

    # Renumber clusters 1 to k
    unique_clusters = unique(clusters)
    cluster_map = Dict(c => i for (i, c) in enumerate(unique_clusters))
    return [cluster_map[c] for c in clusters]
end

"""
    pairwise_class_proximity(prox::ProximityMatrix, y::AbstractVector)

Compute average proximity between and within classes.
"""
function pairwise_class_proximity(prox::ProximityMatrix, y::AbstractVector)
    classes = unique(y)
    n_classes = length(classes)

    within_class = zeros(n_classes)
    between_class = zeros(n_classes, n_classes)

    for (ci, c1) in enumerate(classes)
        idx1 = findall(y .== c1)

        # Within-class proximity
        n1 = length(idx1)
        if n1 > 1
            sum_prox = 0.0
            for i in idx1
                for j in idx1
                    if i != j
                        sum_prox += prox.matrix[i, j]
                    end
                end
            end
            within_class[ci] = sum_prox / (n1 * (n1 - 1))
        end

        # Between-class proximity
        for (cj, c2) in enumerate(classes)
            if ci < cj
                idx2 = findall(y .== c2)
                n2 = length(idx2)

                sum_prox = 0.0
                for i in idx1
                    for j in idx2
                        sum_prox += prox.matrix[i, j]
                    end
                end
                between_class[ci, cj] = sum_prox / (n1 * n2)
                between_class[cj, ci] = between_class[ci, cj]
            end
        end
    end

    return (within=within_class, between=between_class, classes=classes)
end

"""
    local_importance(model, X::AbstractMatrix, observation_idx::Int)

Compute local variable importance for a specific observation.

Uses proximity-weighted permutation importance.
"""
function local_importance(model, X::AbstractMatrix{<:Real},
                         observation_idx::Int;
                         n_repeats::Int=10,
                         rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Compute proximity
    prox = compute_proximity(model, X_f)

    # Baseline prediction for this observation
    x_obs = reshape(X_f[observation_idx, :], 1, p)
    base_pred = predict(model, x_obs)[1]

    importance = zeros(p)

    for j in 1:p
        perm_preds = Float64[]

        for r in 1:n_repeats
            # Sample replacement value using proximity weights
            weights = prox.matrix[observation_idx, :]
            weights[observation_idx] = 0  # Don't use self
            weights ./= sum(weights)

            # Weighted random sampling
            cum_weights = cumsum(weights)
            rand_val = rand(rng)
            donor_idx = findfirst(cum_weights .>= rand_val)
            if donor_idx === nothing
                donor_idx = n
            end

            # Permute feature j
            x_perm = copy(x_obs)
            x_perm[1, j] = X_f[donor_idx, j]

            push!(perm_preds, predict(model, x_perm)[1])
        end

        importance[j] = abs(base_pred - mean(perm_preds))
    end

    # Normalize
    if sum(importance) > 0
        importance ./= sum(importance)
    end

    return importance
end

export ProximityMatrix, compute_proximity
export proximity_to_distance, proximity_mds
export outlier_measure, prototype_selection
export missing_value_proximity_imputation
export proximity_clustering, pairwise_class_proximity
export local_importance
