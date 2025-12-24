# ==============================================================================
# Tests for Linear Classification Methods (Chapter 4)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/linear/lda.jl")
include("../src/linear/qda.jl")
include("../src/linear/rda.jl")
include("../src/linear/logistic.jl")

Random.seed!(42)

@testset "LDA - Linear Discriminant Analysis" begin
    # Generate two-class problem with clear separation
    n = 100
    X1 = randn(n÷2, 2) .+ [2.0 0.0]
    X2 = randn(n÷2, 2) .+ [-2.0 0.0]
    X = vcat(X1, X2)
    y = vcat(fill(1, n÷2), fill(2, n÷2))

    model = LDA()
    @test !is_fitted(model)

    fit!(model, X, y)
    @test is_fitted(model)
    @test model.n_classes == 2

    # Predictions
    ŷ = predict(model, X)
    @test length(ŷ) == n
    @test all(ŷ .∈ Ref([1, 2]))

    # High accuracy expected for well-separated classes
    acc = accuracy(y, ŷ)
    @test acc > 0.9

    # Posterior probabilities
    probs = predict_proba(model, X)
    @test size(probs) == (n, 2)
    @test all(0 .<= probs .<= 1)
    @test all(sum(probs, dims=2) .≈ 1.0)

    # Test on new data
    X_new = randn(10, 2)
    ŷ_new = predict(model, X_new)
    @test length(ŷ_new) == 10
end

@testset "LDA - Multi-class" begin
    # Three-class problem
    n = 150
    X1 = randn(50, 2) .+ [0.0 3.0]
    X2 = randn(50, 2) .+ [-2.5 -1.5]
    X3 = randn(50, 2) .+ [2.5 -1.5]
    X = vcat(X1, X2, X3)
    y = vcat(fill(1, 50), fill(2, 50), fill(3, 50))

    model = LDA()
    fit!(model, X, y)

    @test model.n_classes == 3
    ŷ = predict(model, X)
    @test all(ŷ .∈ Ref([1, 2, 3]))
    @test accuracy(y, ŷ) > 0.85

    probs = predict_proba(model, X)
    @test size(probs) == (150, 3)
end

@testset "QDA - Quadratic Discriminant Analysis" begin
    n = 100
    # Different covariances for each class
    X1 = randn(n÷2, 2) * [1.0 0.0; 0.0 0.5] .+ [2.0 0.0]
    X2 = randn(n÷2, 2) * [0.5 0.0; 0.0 1.0] .+ [-2.0 0.0]
    X = vcat(X1, X2)
    y = vcat(fill(1, n÷2), fill(2, n÷2))

    model = QDA()
    fit!(model, X, y)

    @test is_fitted(model)
    @test model.n_classes == 2

    ŷ = predict(model, X)
    @test accuracy(y, ŷ) > 0.85

    probs = predict_proba(model, X)
    @test size(probs) == (n, 2)
end

@testset "RDA - Regularized Discriminant Analysis" begin
    n = 100
    X = randn(n, 3)
    y = [x > 0 ? 1 : 2 for x in X[:, 1]]

    # Test different alpha values
    for α in [0.0, 0.5, 1.0]
        model = RDA(α=α)
        fit!(model, X, y)
        @test is_fitted(model)

        ŷ = predict(model, X)
        @test all(ŷ .∈ Ref([1, 2]))
    end

    # α=0 should be like QDA, α=1 like LDA
    rda_0 = RDA(α=0.0)
    rda_1 = RDA(α=1.0)
    fit!(rda_0, X, y)
    fit!(rda_1, X, y)

    # Both should achieve reasonable accuracy
    @test accuracy(y, predict(rda_0, X)) > 0.7
    @test accuracy(y, predict(rda_1, X)) > 0.7
end

@testset "Logistic Regression - Binary" begin
    n = 100
    X = randn(n, 2)
    # Generate labels based on linear combination
    prob = 1.0 ./ (1.0 .+ exp.(-(2*X[:, 1] .- X[:, 2])))
    y = [p > 0.5 ? 1 : 0 for p in prob]

    model = LogisticRegression()
    fit!(model, X, y)

    @test is_fitted(model)
    @test length(model.β) == 2

    ŷ = predict(model, X)
    @test length(ŷ) == n
    @test all(ŷ .∈ Ref([0, 1]))
    @test accuracy(y, ŷ) > 0.8

    # Probabilities
    probs = predict_proba(model, X)
    @test all(0 .<= probs .<= 1)

    # With regularization
    model_reg = LogisticRegression(λ=1.0)
    fit!(model_reg, X, y)
    @test norm(model_reg.β) <= norm(model.β) + 0.5  # Regularization shrinks
end

@testset "Logistic Regression - Multi-class" begin
    n = 150
    X = randn(n, 3)
    y = [
        if X[i, 1] > 0.5
            1
        elseif X[i, 2] > 0
            2
        else
            3
        end
        for i in 1:n
    ]

    if @isdefined(MultinomialLogistic)
        model = MultinomialLogistic()
        fit!(model, X, y)

        @test is_fitted(model)
        ŷ = predict(model, X)
        @test all(ŷ .∈ Ref([1, 2, 3]))

        probs = predict_proba(model, X)
        @test size(probs) == (n, 3)
        @test all(sum(probs, dims=2) .≈ 1.0)
    end
end

@testset "Classification Error Handling" begin
    X = randn(10, 3)
    y_wrong = rand(1:2, 5)

    model = LDA()
    @test_throws DimensionMismatch fit!(model, X, y_wrong)

    # Predict before fitting
    @test_throws ErrorException predict(model, X)

    # Single class (degenerate case)
    y_single = fill(1, 10)
    @test_throws ArgumentError fit!(model, X, y_single)
end

println("Linear classification tests passed!")
