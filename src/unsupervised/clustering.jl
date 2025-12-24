# ==============================================================================
# Clustering Methods (ESL Chapter 14)
# ==============================================================================
#
# Clustering algorithms for unsupervised learning.
#
# Reference: ESL Chapter 14 - Unsupervised Learning
# ==============================================================================

"""
    AbstractClusteringMethod

Abstract type for clustering algorithms.
"""
abstract type AbstractClusteringMethod end

"""
    KMeans <: AbstractClusteringMethod

K-Means clustering.

From ESL Section 14.3.6: K-means iteratively assigns points to nearest
centroid and updates centroids to be cluster means.

# Algorithm
1. Initialize K centroids
2. Repeat until convergence:
   a. Assign each point to nearest centroid
   b. Update centroids to cluster means

# Fields
- `K`: Number of clusters
- `max_iter`: Maximum iterations
- `n_init`: Number of random initializations
- `init_method`: :random or :kmeans++
"""
mutable struct KMeans <: AbstractClusteringMethod
    K::Int
    max_iter::Int
    n_init::Int
    init_method::Symbol

    centroids::Matrix{Float64}
    labels::Vector{Int}
    inertia::Float64
    n_iter::Int
    fitted::Bool

    function KMeans(; K::Int=8, max_iter::Int=300, n_init::Int=10,
                   init_method::Symbol=:kmeans_pp)
        K >= 1 || throw(ArgumentError("K must be >= 1"))
        new(K, max_iter, n_init, init_method,
            zeros(0, 0), Int[], 0.0, 0, false)
    end
end

function fit!(model::KMeans, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    best_inertia = Inf
    best_centroids = zeros(model.K, p)
    best_labels = zeros(Int, n)
    best_n_iter = 0

    for init in 1:model.n_init
        # Initialize centroids
        if model.init_method == :kmeans_pp
            centroids = _kmeans_pp_init(X_f, model.K; rng=rng)
        else
            idx = randperm(rng, n)[1:model.K]
            centroids = X_f[idx, :]
        end

        labels = zeros(Int, n)

        for iter in 1:model.max_iter
            # Assignment step
            old_labels = copy(labels)
            for i in 1:n
                dists = [sum((X_f[i, :] .- centroids[k, :]).^2) for k in 1:model.K]
                labels[i] = argmin(dists)
            end

            # Check convergence
            if labels == old_labels
                break
            end

            # Update step
            for k in 1:model.K
                cluster_points = X_f[labels .== k, :]
                if size(cluster_points, 1) > 0
                    centroids[k, :] = mean(cluster_points, dims=1)
                end
            end
        end

        # Compute inertia
        inertia = sum(sum((X_f[i, :] .- centroids[labels[i], :]).^2) for i in 1:n)

        if inertia < best_inertia
            best_inertia = inertia
            best_centroids = centroids
            best_labels = labels
        end
    end

    model.centroids = best_centroids
    model.labels = best_labels
    model.inertia = best_inertia
    model.fitted = true

    return model
end

function _kmeans_pp_init(X::Matrix{Float64}, K::Int; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    centroids = zeros(K, p)

    # First centroid: random
    idx = rand(rng, 1:n)
    centroids[1, :] = X[idx, :]

    # Remaining centroids: probability proportional to D²
    for k in 2:K
        dists = zeros(n)
        for i in 1:n
            min_dist = Inf
            for j in 1:k-1
                d = sum((X[i, :] .- centroids[j, :]).^2)
                min_dist = min(min_dist, d)
            end
            dists[i] = min_dist
        end

        # Sample proportional to squared distance
        probs = dists ./ sum(dists)
        cum_probs = cumsum(probs)
        r = rand(rng)
        idx = findfirst(cum_probs .>= r)
        if idx === nothing
            idx = n
        end
        centroids[k, :] = X[idx, :]
    end

    return centroids
end

function transform(model::KMeans, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    labels = zeros(Int, m)
    for i in 1:m
        dists = [sum((X_f[i, :] .- model.centroids[k, :]).^2) for k in 1:model.K]
        labels[i] = argmin(dists)
    end

    return labels
end

function fit_transform(model::KMeans, X::AbstractMatrix{<:Real};
                      rng::AbstractRNG=Random.GLOBAL_RNG)
    fit!(model, X; rng=rng)
    return model.labels
end

"""
    HierarchicalClustering <: AbstractClusteringMethod

Agglomerative hierarchical clustering.

From ESL Section 14.3.12: Builds a hierarchy of clusters by
successively merging the closest pairs.

# Linkage Methods
- :single: Minimum distance between clusters
- :complete: Maximum distance between clusters
- :average: Average distance between clusters
- :ward: Minimize within-cluster variance
"""
mutable struct HierarchicalClustering <: AbstractClusteringMethod
    n_clusters::Int
    linkage::Symbol
    distance::AbstractDistance

    labels::Vector{Int}
    dendrogram::Vector{Tuple{Int, Int, Float64, Int}}
    fitted::Bool

    function HierarchicalClustering(; n_clusters::Int=2, linkage::Symbol=:ward,
                                   distance::AbstractDistance=EuclideanDistance())
        linkage ∈ [:single, :complete, :average, :ward] ||
            throw(ArgumentError("Unknown linkage: $linkage"))
        new(n_clusters, linkage, distance, Int[], Tuple{Int,Int,Float64,Int}[], false)
    end
end

function fit!(model::HierarchicalClustering, X::AbstractMatrix{<:Real})
    n, p = size(X)
    X_f = Float64.(X)

    # Initialize: each point is its own cluster
    clusters = [[i] for i in 1:n]
    cluster_data = [X_f[i:i, :] for i in 1:n]

    # Distance matrix (upper triangular)
    dist_matrix = zeros(n, n)
    for i in 1:n
        for j in i+1:n
            dist_matrix[i, j] = model.distance(X_f[i, :], X_f[j, :])
        end
    end

    model.dendrogram = Tuple{Int, Int, Float64, Int}[]
    active = collect(1:n)  # Active cluster indices

    next_cluster_idx = n + 1

    while length(active) > 1
        # Find closest pair
        min_dist = Inf
        merge_i, merge_j = 0, 0

        for (ai, i) in enumerate(active)
            for (aj, j) in enumerate(active)
                if ai < aj
                    d = _linkage_distance(model.linkage, cluster_data[i],
                                         cluster_data[j], model.distance)
                    if d < min_dist
                        min_dist = d
                        merge_i, merge_j = i, j
                    end
                end
            end
        end

        # Merge clusters
        new_cluster = vcat(clusters[merge_i], clusters[merge_j])
        new_data = vcat(cluster_data[merge_i], cluster_data[merge_j])

        push!(clusters, new_cluster)
        push!(cluster_data, new_data)

        push!(model.dendrogram, (merge_i, merge_j, min_dist, length(new_cluster)))

        # Update active list
        filter!(x -> x != merge_i && x != merge_j, active)
        push!(active, next_cluster_idx)
        next_cluster_idx += 1
    end

    # Cut dendrogram at n_clusters
    model.labels = _cut_dendrogram(clusters, n, model.n_clusters)

    model.fitted = true
    return model
end

function _linkage_distance(linkage::Symbol, X1::Matrix{Float64}, X2::Matrix{Float64},
                          distance::AbstractDistance)
    n1 = size(X1, 1)
    n2 = size(X2, 1)

    if linkage == :single
        min_d = Inf
        for i in 1:n1
            for j in 1:n2
                min_d = min(min_d, distance(X1[i, :], X2[j, :]))
            end
        end
        return min_d

    elseif linkage == :complete
        max_d = 0.0
        for i in 1:n1
            for j in 1:n2
                max_d = max(max_d, distance(X1[i, :], X2[j, :]))
            end
        end
        return max_d

    elseif linkage == :average
        total = 0.0
        for i in 1:n1
            for j in 1:n2
                total += distance(X1[i, :], X2[j, :])
            end
        end
        return total / (n1 * n2)

    else  # :ward
        c1 = mean(X1, dims=1)
        c2 = mean(X2, dims=1)
        return sqrt(2 * n1 * n2 / (n1 + n2)) * sqrt(sum((c1 .- c2).^2))
    end
end

function _cut_dendrogram(clusters::Vector{Vector{Int}}, n::Int, n_clusters::Int)
    labels = zeros(Int, n)

    # Find the last (n_clusters - 1) merges to keep n_clusters clusters
    n_merges = length(clusters) - n
    cut_point = n_merges - n_clusters + 1

    # Get clusters at cut point
    if cut_point <= 0
        # Each point is its own cluster
        return collect(1:n)
    end

    # Work backwards to find active clusters at cut point
    active_after_cut = Set(1:n)

    for merge_idx in 1:cut_point
        # Simulate merges
        i, j = clusters[n + merge_idx][1], clusters[n + merge_idx][end]
        # This is simplified - in practice need to track merge tree properly
    end

    # Simple approach: use final clusters
    for i in n+cut_point+1:length(clusters)
        cluster = clusters[i]
        cluster_id = i - n - cut_point
        if cluster_id <= n_clusters
            for idx in cluster
                if idx <= n
                    labels[idx] = cluster_id
                end
            end
        end
    end

    # Fill any remaining unlabeled
    for i in 1:n
        if labels[i] == 0
            labels[i] = 1
        end
    end

    # Renumber to 1:n_clusters
    unique_labels = unique(labels)
    label_map = Dict(l => i for (i, l) in enumerate(unique_labels))
    return [label_map[l] for l in labels]
end

"""
    DBSCAN <: AbstractClusteringMethod

Density-Based Spatial Clustering of Applications with Noise.

Finds clusters as dense regions separated by sparse regions.
Can find clusters of arbitrary shape and identify outliers.

# Algorithm
1. Find core points (≥ min_samples within ε)
2. Connect core points within ε of each other
3. Assign non-core points to nearby clusters
4. Remaining points are noise (label = -1)
"""
mutable struct DBSCAN <: AbstractClusteringMethod
    ε::Float64
    min_samples::Int
    distance::AbstractDistance

    labels::Vector{Int}
    core_sample_indices::Vector{Int}
    n_clusters::Int
    fitted::Bool

    function DBSCAN(; ε::Float64=0.5, min_samples::Int=5,
                   distance::AbstractDistance=EuclideanDistance())
        ε > 0 || throw(ArgumentError("ε must be positive"))
        min_samples >= 1 || throw(ArgumentError("min_samples must be >= 1"))
        new(ε, min_samples, distance, Int[], Int[], 0, false)
    end
end

function fit!(model::DBSCAN, X::AbstractMatrix{<:Real})
    n, p = size(X)
    X_f = Float64.(X)

    # Find neighbors for each point
    neighbors = [Int[] for _ in 1:n]
    for i in 1:n
        for j in 1:n
            if i != j && model.distance(X_f[i, :], X_f[j, :]) <= model.ε
                push!(neighbors[i], j)
            end
        end
    end

    # Identify core points
    is_core = [length(neighbors[i]) >= model.min_samples for i in 1:n]
    model.core_sample_indices = findall(is_core)

    # Initialize labels
    model.labels = fill(-1, n)  # -1 = noise
    cluster_id = 0

    for i in 1:n
        if model.labels[i] != -1 || !is_core[i]
            continue
        end

        # Start new cluster
        cluster_id += 1
        model.labels[i] = cluster_id

        # BFS to expand cluster
        queue = copy(neighbors[i])
        visited = Set{Int}([i])

        while !isempty(queue)
            j = popfirst!(queue)

            if j in visited
                continue
            end
            push!(visited, j)

            if model.labels[j] == -1
                model.labels[j] = cluster_id
            elseif model.labels[j] != 0
                continue  # Already in another cluster
            end

            if is_core[j]
                model.labels[j] = cluster_id
                for k in neighbors[j]
                    if !(k in visited)
                        push!(queue, k)
                    end
                end
            end
        end
    end

    model.n_clusters = cluster_id
    model.fitted = true
    return model
end

"""
    SpectralClustering <: AbstractClusteringMethod

Spectral clustering using graph Laplacian eigenvectors.

From ESL Section 14.5.3: Uses eigenvectors of the graph Laplacian
to find clusters in non-convex shapes.

# Algorithm
1. Construct affinity matrix A
2. Compute normalized Laplacian L = D⁻¹/²AD⁻¹/²
3. Find top K eigenvectors
4. Cluster rows of eigenvector matrix using K-means
"""
mutable struct SpectralClustering <: AbstractClusteringMethod
    n_clusters::Int
    affinity::Symbol  # :rbf or :knn
    γ::Float64  # For RBF
    n_neighbors::Int  # For KNN

    labels::Vector{Int}
    affinity_matrix::Matrix{Float64}
    fitted::Bool

    function SpectralClustering(; n_clusters::Int=8, affinity::Symbol=:rbf,
                               γ::Float64=1.0, n_neighbors::Int=10)
        new(n_clusters, affinity, γ, n_neighbors,
            Int[], zeros(0, 0), false)
    end
end

function fit!(model::SpectralClustering, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Construct affinity matrix
    if model.affinity == :rbf
        A = zeros(n, n)
        for i in 1:n
            for j in 1:n
                d = sum((X_f[i, :] .- X_f[j, :]).^2)
                A[i, j] = exp(-model.γ * d)
            end
        end
    else  # :knn
        A = zeros(n, n)
        for i in 1:n
            dists = [sum((X_f[i, :] .- X_f[j, :]).^2) for j in 1:n]
            knn_idx = partialsortperm(dists, 1:model.n_neighbors+1)
            for j in knn_idx
                if j != i
                    A[i, j] = 1.0
                    A[j, i] = 1.0
                end
            end
        end
    end

    # Compute normalized Laplacian
    D = Diagonal(vec(sum(A, dims=2)))
    D_inv_sqrt = Diagonal(1.0 ./ sqrt.(diag(D) .+ 1e-10))
    L_norm = D_inv_sqrt * A * D_inv_sqrt

    # Eigen decomposition
    eigen_result = eigen(Symmetric(L_norm))
    idx = sortperm(eigen_result.values, rev=true)
    V = eigen_result.vectors[:, idx[1:model.n_clusters]]

    # Normalize rows
    for i in 1:n
        row_norm = sqrt(sum(V[i, :].^2))
        if row_norm > 0
            V[i, :] ./= row_norm
        end
    end

    # K-means on embedding
    kmeans = KMeans(K=model.n_clusters)
    fit!(kmeans, V; rng=rng)

    model.labels = kmeans.labels
    model.affinity_matrix = A
    model.fitted = true

    return model
end

"""
    GaussianMixtureClustering <: AbstractClusteringMethod

Gaussian Mixture Model clustering.

From ESL Section 14.3.7: Models data as mixture of Gaussians,
soft cluster assignments via posterior probabilities.
"""
mutable struct GaussianMixtureClustering <: AbstractClusteringMethod
    n_components::Int
    covariance_type::Symbol  # :full, :tied, :diag, :spherical
    max_iter::Int
    tol::Float64

    means::Matrix{Float64}
    covariances::Vector{Matrix{Float64}}
    weights::Vector{Float64}
    labels::Vector{Int}
    responsibilities::Matrix{Float64}
    converged::Bool
    fitted::Bool

    function GaussianMixtureClustering(; n_components::Int=8,
                                       covariance_type::Symbol=:full,
                                       max_iter::Int=100, tol::Float64=1e-3)
        new(n_components, covariance_type, max_iter, tol,
            zeros(0, 0), Matrix{Float64}[], Float64[], Int[],
            zeros(0, 0), false, false)
    end
end

function fit!(model::GaussianMixtureClustering, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    K = model.n_components

    # Initialize with K-means
    kmeans = KMeans(K=K)
    fit!(kmeans, X_f; rng=rng)

    model.means = kmeans.centroids
    model.weights = [mean(kmeans.labels .== k) for k in 1:K]
    model.covariances = [cov(X_f[kmeans.labels .== k, :]) + 1e-6 * I(p) for k in 1:K]

    prev_ll = -Inf

    for iter in 1:model.max_iter
        # E-step
        responsibilities = zeros(n, K)
        for i in 1:n
            for k in 1:K
                responsibilities[i, k] = model.weights[k] *
                    _mvn_pdf(X_f[i, :], model.means[k, :], model.covariances[k])
            end
            responsibilities[i, :] ./= sum(responsibilities[i, :]) + 1e-300
        end

        # M-step
        for k in 1:K
            Nk = sum(responsibilities[:, k])
            model.weights[k] = Nk / n
            model.means[k, :] = sum(responsibilities[:, k] .* X_f, dims=1) ./ Nk

            diff = X_f .- model.means[k, :]'
            model.covariances[k] = (diff' * (responsibilities[:, k] .* diff)) ./ Nk
            model.covariances[k] .+= 1e-6 * I(p)  # Regularization
        end

        # Log-likelihood
        ll = 0.0
        for i in 1:n
            li = sum(model.weights[k] * _mvn_pdf(X_f[i, :], model.means[k, :],
                     model.covariances[k]) for k in 1:K)
            ll += log(li + 1e-300)
        end

        if abs(ll - prev_ll) < model.tol
            model.converged = true
            break
        end
        prev_ll = ll

        model.responsibilities = responsibilities
    end

    model.labels = [argmax(model.responsibilities[i, :]) for i in 1:n]
    model.fitted = true
    return model
end

function _mvn_pdf(x::AbstractVector, μ::AbstractVector, Σ::Matrix{Float64})
    p = length(x)
    diff = x .- μ
    det_Σ = det(Σ)
    if det_Σ <= 0
        det_Σ = 1e-10
    end
    return exp(-0.5 * dot(diff, Σ \ diff)) / sqrt((2π)^p * det_Σ)
end

function predict_proba(model::GaussianMixtureClustering, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    K = model.n_components
    X_f = Float64.(X_new)

    proba = zeros(m, K)
    for i in 1:m
        for k in 1:K
            proba[i, k] = model.weights[k] *
                _mvn_pdf(X_f[i, :], model.means[k, :], model.covariances[k])
        end
        proba[i, :] ./= sum(proba[i, :]) + 1e-300
    end

    return proba
end

is_fitted(model::KMeans) = model.fitted
is_fitted(model::HierarchicalClustering) = model.fitted
is_fitted(model::DBSCAN) = model.fitted
is_fitted(model::SpectralClustering) = model.fitted
is_fitted(model::GaussianMixtureClustering) = model.fitted

export AbstractClusteringMethod
export KMeans, HierarchicalClustering, DBSCAN
export SpectralClustering, GaussianMixtureClustering
export fit_transform, transform, predict_proba
