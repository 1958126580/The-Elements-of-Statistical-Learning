# ==============================================================================
# Tests for Prototype Methods (Chapter 13)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/prototype_methods/knn.jl")
include("../src/prototype_methods/lvq.jl")

Random.seed!(42)

@testset "Distance Metrics" begin
    x1 = [1.0, 2.0, 3.0]
    x2 = [4.0, 5.0, 6.0]

    # Euclidean distance
    if @isdefined(EuclideanDistance)
        d_eucl = EuclideanDistance()
        @test distance(d_eucl, x1, x2) ≈ sqrt(sum((x1 .- x2).^2))
        @test distance(d_eucl, x1, x1) ≈ 0.0
    end

    # Manhattan distance
    if @isdefined(ManhattanDistance)
        d_manh = ManhattanDistance()
        @test distance(d_manh, x1, x2) ≈ sum(abs.(x1 .- x2))
        @test distance(d_manh, x1, x1) ≈ 0.0
    end

    # Minkowski distance
    if @isdefined(MinkowskiDistance)
        d_mink = MinkowskiDistance(p=2)
        @test distance(d_mink, x1, x2) ≈ distance(EuclideanDistance(), x1, x2)

        d_mink1 = MinkowskiDistance(p=1)
        @test distance(d_mink1, x1, x2) ≈ distance(ManhattanDistance(), x1, x2)
    end

    # Mahalanobis distance
    if @isdefined(MahalanobisDistance)
        Σ = [1.0 0.5 0.0; 0.5 1.0 0.5; 0.0 0.5 1.0]
        d_maha = MahalanobisDistance(Σ)
        dist = distance(d_maha, x1, x2)
        @test dist >= 0
        @test distance(d_maha, x1, x1) ≈ 0.0 atol=1e-10
    end
end

@testset "KNN Classifier" begin
    # Generate simple 2-class problem
    n = 100
    X1 = randn(n÷2, 2) .+ [2.0 0.0]
    X2 = randn(n÷2, 2) .+ [-2.0 0.0]
    X = vcat(X1, X2)
    y = vcat(fill(1, n÷2), fill(2, n÷2))

    if @isdefined(KNNClassifier)
        # Test different k values
        for k in [1, 3, 5, 10]
            knn = KNNClassifier(k=k)
            fit!(knn, X, y)

            @test is_fitted(knn)

            ŷ = predict(knn, X)
            @test length(ŷ) == n
            @test all(ŷ .∈ Ref([1, 2]))
            @test accuracy(y, ŷ) > 0.85
        end

        # Probabilities
        knn = KNNClassifier(k=5)
        fit!(knn, X, y)
        probs = predict_proba(knn, X)
        @test size(probs) == (n, 2)
        @test all(sum(probs, dims=2) .≈ 1.0)

        # With different distance metric
        if @isdefined(ManhattanDistance)
            knn_manh = KNNClassifier(k=5, distance=ManhattanDistance())
            fit!(knn_manh, X, y)
            @test accuracy(y, predict(knn_manh, X)) > 0.8
        end
    end
end

@testset "KNN Regressor" begin
    n = 100
    X = randn(n, 2)
    y = X[:, 1] .+ 0.5 .* X[:, 2] .+ 0.1 .* randn(n)

    if @isdefined(KNNRegressor)
        for k in [1, 5, 10]
            knn = KNNRegressor(k=k)
            fit!(knn, X, y)

            @test is_fitted(knn)

            ŷ = predict(knn, X)
            @test length(ŷ) == n
            @test all(isfinite.(ŷ))
        end

        # k=1 should perfectly fit training data
        knn1 = KNNRegressor(k=1)
        fit!(knn1, X, y)
        @test mse(y, predict(knn1, X)) ≈ 0.0 atol=1e-10

        # Weighted KNN
        if @isdefined(WeightedKNNRegressor)
            knn_w = WeightedKNNRegressor(k=5, weights=:distance)
            fit!(knn_w, X, y)
            ŷ = predict(knn_w, X)
            @test length(ŷ) == n
        end
    end
end

@testset "Adaptive KNN" begin
    n = 100
    X = randn(n, 3)
    y = [x > 0 ? 1 : 2 for x in X[:, 1]]

    if @isdefined(AdaptiveKNN)
        knn = AdaptiveKNN()
        fit!(knn, X, y)

        @test is_fitted(knn)

        ŷ = predict(knn, X)
        @test length(ŷ) == n
        @test accuracy(y, ŷ) > 0.7
    end
end

@testset "Optimal K Selection" begin
    n = 100
    X = randn(n, 2)
    y = [x > 0 ? 1 : 2 for x in X[:, 1]]

    if @isdefined(optimal_k_cv)
        k_best, scores = optimal_k_cv(X, y; k_values=[1, 3, 5, 7, 9])
        @test k_best ∈ [1, 3, 5, 7, 9]
        @test length(scores) == 5
    end
end

@testset "LVQ1" begin
    n = 100
    X = randn(n, 2)
    y = vcat(fill(1, n÷2), fill(2, n÷2))
    X[1:n÷2, :] .+= 2
    X[n÷2+1:end, :] .-= 2

    if @isdefined(LVQ1)
        model = LVQ1(n_prototypes=4, learning_rate=0.1, max_iter=100)
        fit!(model, X, y)

        @test is_fitted(model)
        @test size(model.prototypes) == (4, 2)
        @test length(model.prototype_labels) == 4

        ŷ = predict(model, X)
        @test length(ŷ) == n
        @test all(ŷ .∈ Ref([1, 2]))
        @test accuracy(y, ŷ) > 0.7
    end
end

@testset "LVQ2.1" begin
    n = 100
    X = randn(n, 2)
    y = vcat(fill(1, n÷2), fill(2, n÷2))
    X[1:n÷2, :] .+= 2

    if @isdefined(LVQ21)
        model = LVQ21(n_prototypes=4, learning_rate=0.1, window_width=0.3)
        fit!(model, X, y)

        @test is_fitted(model)
        ŷ = predict(model, X)
        @test accuracy(y, ŷ) > 0.6
    end
end

@testset "LVQ3" begin
    n = 100
    X = randn(n, 2)
    y = vcat(fill(1, n÷2), fill(2, n÷2))
    X[1:n÷2, :] .+= 2

    if @isdefined(LVQ3)
        model = LVQ3(n_prototypes=4, ε=0.1)
        fit!(model, X, y)

        @test is_fitted(model)
        ŷ = predict(model, X)
        @test accuracy(y, ŷ) > 0.6
    end
end

@testset "Neural Gas" begin
    n = 100
    X = randn(n, 3)

    if @isdefined(NeuralGas)
        model = NeuralGas(n_prototypes=10)
        fit!(model, X)

        @test is_fitted(model)
        @test size(model.prototypes) == (10, 3)

        # Quantization error
        if @isdefined(quantization_error)
            qe = quantization_error(model, X)
            @test qe >= 0
        end

        # Find nearest prototype
        if @isdefined(find_nearest_prototype)
            nearest = find_nearest_prototype(model, X[1, :])
            @test 1 <= nearest <= 10
        end
    end
end

@testset "KNN Edge Cases" begin
    # Small dataset
    X_small = [1.0 0.0; 2.0 0.0; 3.0 0.0]
    y_small = [1, 1, 2]

    if @isdefined(KNNClassifier)
        knn = KNNClassifier(k=1)
        fit!(knn, X_small, y_small)

        # Predict at training points
        @test predict(knn, reshape([1.0, 0.0], 1, 2))[1] == 1
        @test predict(knn, reshape([3.0, 0.0], 1, 2))[1] == 2

        # k larger than n
        knn_large = KNNClassifier(k=10)
        fit!(knn_large, X_small, y_small)
        ŷ = predict(knn_large, X_small)
        @test length(ŷ) == 3  # Should still work
    end
end

@testset "LVQ Prototype Initialization" begin
    n = 100
    X = randn(n, 4)
    y = rand(1:3, n)

    if @isdefined(LVQ1) && @isdefined(initialize_prototypes)
        # Random initialization
        protos, labels = initialize_prototypes(X, y, 6, :random)
        @test size(protos) == (6, 4)
        @test length(labels) == 6

        # Class-based initialization
        if @isdefined(initialize_prototypes)
            protos_class, labels_class = initialize_prototypes(X, y, 6, :class_based)
            @test size(protos_class) == (6, 4)
        end
    end
end

println("Prototype methods tests passed!")
