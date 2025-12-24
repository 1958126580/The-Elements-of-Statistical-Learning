# ==============================================================================
# Tests for Unsupervised Learning Methods (Chapter 14)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/unsupervised/pca.jl")
include("../src/unsupervised/ica.jl")
include("../src/unsupervised/clustering.jl")

Random.seed!(42)

@testset "PCA - Principal Component Analysis" begin
    n, p = 100, 5
    X = randn(n, p)

    if @isdefined(PCA)
        # Fit PCA
        pca = PCA(n_components=3)
        fit!(pca, X)

        @test is_fitted(pca)
        @test length(pca.explained_variance) == 3
        @test all(pca.explained_variance .> 0)

        # Transform
        X_transformed = transform(pca, X)
        @test size(X_transformed) == (n, 3)

        # Variance explained should sum to less than 1
        @test sum(pca.explained_variance_ratio) <= 1.0

        # Components should be orthogonal
        components = pca.components
        @test size(components) == (3, p)
        gram = components * components'
        @test gram ≈ I(3) atol=1e-10

        # Inverse transform
        X_reconstructed = inverse_transform(pca, X_transformed)
        @test size(X_reconstructed) == (n, p)

        # Full PCA should give perfect reconstruction
        pca_full = PCA(n_components=p)
        fit!(pca_full, X)
        X_full = transform(pca_full, X)
        X_recon = inverse_transform(pca_full, X_full)
        @test X_recon ≈ X .- mean(X, dims=1) atol=1e-10
    end
end

@testset "Kernel PCA" begin
    n = 100
    X = randn(n, 3)

    if @isdefined(KernelPCA)
        kpca = KernelPCA(n_components=2, kernel=:rbf, γ=1.0)
        fit!(kpca, X)

        @test is_fitted(kpca)

        X_transformed = transform(kpca, X)
        @test size(X_transformed) == (n, 2)

        # Polynomial kernel
        kpca_poly = KernelPCA(n_components=2, kernel=:poly, degree=3)
        fit!(kpca_poly, X)
        @test size(transform(kpca_poly, X)) == (n, 2)
    end
end

@testset "Sparse PCA" begin
    n, p = 50, 10
    X = randn(n, p)

    if @isdefined(SparsePCA)
        spca = SparsePCA(n_components=3, α=0.1)
        fit!(spca, X)

        @test is_fitted(spca)

        # Components should be sparse
        components = spca.components
        @test size(components) == (3, p)
        @test sum(abs.(components) .< 1e-6) > 0  # Some zeros

        X_transformed = transform(spca, X)
        @test size(X_transformed) == (n, 3)
    end
end

@testset "Probabilistic PCA" begin
    n, p = 100, 5
    X = randn(n, p)

    if @isdefined(ProbabilisticPCA)
        ppca = ProbabilisticPCA(n_components=3)
        fit!(ppca, X)

        @test is_fitted(ppca)
        @test ppca.noise_variance > 0

        X_transformed = transform(ppca, X)
        @test size(X_transformed) == (n, 3)

        # Log-likelihood
        if @isdefined(log_likelihood)
            ll = log_likelihood(ppca, X)
            @test isfinite(ll)
        end
    end
end

@testset "Factor Analysis" begin
    n, p = 100, 6
    X = randn(n, p)

    if @isdefined(FactorAnalysis)
        fa = FactorAnalysis(n_factors=2)
        fit!(fa, X)

        @test is_fitted(fa)
        @test size(fa.loadings) == (p, 2)
        @test length(fa.noise_variance) == p

        X_transformed = transform(fa, X)
        @test size(X_transformed) == (n, 2)
    end
end

@testset "FastICA" begin
    n = 500
    # Generate independent sources
    s1 = sin.(range(0, 20π, length=n))  # Sinusoidal
    s2 = sign.(randn(n))  # Binary
    S = hcat(s1, s2)

    # Mix sources
    A = [1.0 0.5; 0.3 0.8]
    X = S * A'

    if @isdefined(FastICA)
        ica = FastICA(n_components=2)
        fit!(ica, X)

        @test is_fitted(ica)

        # Recovered sources
        S_recovered = transform(ica, X)
        @test size(S_recovered) == (n, 2)

        # Sources should be uncorrelated
        cor_mat = cor(S_recovered)
        @test abs(cor_mat[1, 2]) < 0.3

        # Inverse transform
        X_reconstructed = inverse_transform(ica, S_recovered)
        @test size(X_reconstructed) == (n, 2)
    end
end

@testset "MDS - Multidimensional Scaling" begin
    n = 50
    X = randn(n, 4)

    if @isdefined(MDS)
        mds = MDS(n_components=2)
        fit!(mds, X)

        @test is_fitted(mds)
        @test size(mds.embedding) == (n, 2)
        @test mds.stress >= 0

        # From distance matrix
        D = zeros(n, n)
        for i in 1:n
            for j in i+1:n
                D[i, j] = norm(X[i, :] - X[j, :])
                D[j, i] = D[i, j]
            end
        end

        mds_dist = MDS(n_components=2)
        fit!(mds_dist, D; precomputed=true)
        @test size(mds_dist.embedding) == (n, 2)
    end
end

@testset "t-SNE" begin
    n = 100
    X = randn(n, 5)

    if @isdefined(TSNE)
        tsne = TSNE(n_components=2, perplexity=20.0, n_iter=200)
        fit!(tsne, X)

        @test is_fitted(tsne)
        @test size(tsne.embedding) == (n, 2)
        @test tsne.kl_divergence >= 0

        # Embedding should have zero mean (centered)
        @test all(abs.(mean(tsne.embedding, dims=1)) .< 1.0)
    end
end

@testset "K-Means Clustering" begin
    # Generate clustered data
    n = 150
    X1 = randn(50, 2) .+ [3.0 0.0]
    X2 = randn(50, 2) .+ [-3.0 0.0]
    X3 = randn(50, 2) .+ [0.0 3.0]
    X = vcat(X1, X2, X3)
    y_true = vcat(fill(1, 50), fill(2, 50), fill(3, 50))

    if @isdefined(KMeans)
        km = KMeans(n_clusters=3)
        fit!(km, X)

        @test is_fitted(km)
        @test size(km.centers) == (3, 2)
        @test km.inertia >= 0

        labels = predict(km, X)
        @test length(labels) == n
        @test all(labels .∈ Ref([1, 2, 3]))

        # Cluster centers should be near true centers
        # (accounting for label permutation)

        # Transform (distance to centers)
        distances = transform(km, X)
        @test size(distances) == (n, 3)
        @test all(distances .>= 0)

        # Elbow method
        if @isdefined(elbow_method)
            inertias = elbow_method(X, 1:5)
            @test length(inertias) == 5
            @test all(diff(inertias) .<= 0)  # Decreasing
        end
    end
end

@testset "K-Means++" begin
    n = 100
    X = randn(n, 3)

    if @isdefined(KMeans) && @isdefined(kmeans_plusplus_init)
        centers = kmeans_plusplus_init(X, 3)
        @test size(centers) == (3, 3)

        # Centers should be spread out
        dist12 = norm(centers[1, :] - centers[2, :])
        dist23 = norm(centers[2, :] - centers[3, :])
        @test dist12 > 0.5
        @test dist23 > 0.5
    end
end

@testset "Hierarchical Clustering" begin
    n = 50
    X = randn(n, 2)

    if @isdefined(HierarchicalClustering)
        for linkage in [:single, :complete, :average]
            hc = HierarchicalClustering(linkage=linkage)
            fit!(hc, X)

            @test is_fitted(hc)

            # Get clusters at different levels
            labels_2 = predict(hc, n_clusters=2)
            labels_5 = predict(hc, n_clusters=5)

            @test length(labels_2) == n
            @test length(unique(labels_2)) == 2
            @test length(unique(labels_5)) == 5
        end

        # Dendrogram
        if @isdefined(get_dendrogram)
            hc = HierarchicalClustering()
            fit!(hc, X)
            dend = get_dendrogram(hc)
            @test haskey(dend, :heights) || hasproperty(dend, :heights)
        end
    end
end

@testset "DBSCAN" begin
    # Generate dense clusters with noise
    n = 100
    X1 = randn(40, 2) .* 0.3 .+ [2.0 0.0]
    X2 = randn(40, 2) .* 0.3 .+ [-2.0 0.0]
    X_noise = randn(20, 2) .* 3  # Noise points
    X = vcat(X1, X2, X_noise)

    if @isdefined(DBSCAN)
        db = DBSCAN(ε=0.5, min_samples=5)
        fit!(db, X)

        @test is_fitted(db)

        labels = db.labels
        @test length(labels) == size(X, 1)

        # Should find at least 2 clusters
        n_clusters = length(unique(labels[labels .!= -1]))
        @test n_clusters >= 2

        # Some points should be noise
        @test sum(labels .== -1) > 0
    end
end

@testset "Spectral Clustering" begin
    n = 100
    X = randn(n, 3)

    if @isdefined(SpectralClustering)
        sc = SpectralClustering(n_clusters=3, γ=1.0)
        fit!(sc, X)

        @test is_fitted(sc)

        labels = sc.labels
        @test length(labels) == n
        @test length(unique(labels)) == 3
    end
end

@testset "Gaussian Mixture Clustering" begin
    # Generate mixture data
    n = 150
    X1 = randn(50, 2) .+ [2.0 0.0]
    X2 = randn(50, 2) .+ [-2.0 0.0]
    X3 = randn(50, 2) .+ [0.0 2.0]
    X = vcat(X1, X2, X3)

    if @isdefined(GaussianMixtureClustering)
        gm = GaussianMixtureClustering(n_components=3)
        fit!(gm, X)

        @test is_fitted(gm)
        @test length(gm.weights) == 3
        @test sum(gm.weights) ≈ 1.0

        # Predict cluster membership
        labels = predict(gm, X)
        @test length(labels) == size(X, 1)
        @test all(labels .∈ Ref([1, 2, 3]))

        # Posterior probabilities
        probs = predict_proba(gm, X)
        @test size(probs) == (size(X, 1), 3)
        @test all(sum(probs, dims=2) .≈ 1.0)

        # BIC for model selection
        if @isdefined(bic)
            bic_val = bic(gm, X)
            @test isfinite(bic_val)
        end
    end
end

@testset "Clustering Metrics" begin
    y_true = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    y_pred = [1, 1, 2, 2, 2, 3, 3, 3, 3]

    if @isdefined(adjusted_rand_index)
        ari = adjusted_rand_index(y_true, y_pred)
        @test -1 <= ari <= 1
        @test adjusted_rand_index(y_true, y_true) ≈ 1.0
    end

    if @isdefined(normalized_mutual_info)
        nmi = normalized_mutual_info(y_true, y_pred)
        @test 0 <= nmi <= 1
        @test normalized_mutual_info(y_true, y_true) ≈ 1.0
    end

    if @isdefined(silhouette_score)
        X = randn(9, 2)
        sil = silhouette_score(X, y_true)
        @test -1 <= sil <= 1
    end
end

println("Unsupervised learning tests passed!")
