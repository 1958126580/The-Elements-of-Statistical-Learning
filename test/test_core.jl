# ==============================================================================
# Tests for Core Utilities and Types
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/core/preprocessing.jl")
include("../src/core/validation.jl")

Random.seed!(42)

@testset "Core Types" begin
    # Test abstract type hierarchy exists
    @test AbstractModel <: Any
    @test SupervisedModel <: AbstractModel
    @test UnsupervisedModel <: AbstractModel
    @test RegressionModel <: SupervisedModel
    @test ClassificationModel <: SupervisedModel
end

@testset "Metrics - Regression" begin
    # Test MSE
    y_true = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_pred = [1.1, 2.1, 2.9, 4.2, 4.8]

    mse_val = mse(y_true, y_pred)
    @test mse_val >= 0
    @test mse_val ≈ mean((y_true .- y_pred).^2)

    # Test RMSE
    rmse_val = rmse(y_true, y_pred)
    @test rmse_val ≈ sqrt(mse_val)

    # Test MAE
    mae_val = mae(y_true, y_pred)
    @test mae_val >= 0
    @test mae_val ≈ mean(abs.(y_true .- y_pred))

    # Test R²
    r2 = r2_score(y_true, y_pred)
    @test r2 <= 1.0  # Perfect = 1.0
    @test r2 > 0.9   # Should be high for close predictions

    # Perfect predictions
    @test r2_score(y_true, y_true) ≈ 1.0

    # Edge case: constant predictions
    y_const = fill(mean(y_true), length(y_true))
    @test r2_score(y_true, y_const) ≈ 0.0 atol=1e-10
end

@testset "Metrics - Classification" begin
    y_true = [1, 1, 1, 0, 0, 0, 1, 0]
    y_pred = [1, 1, 0, 0, 0, 1, 1, 0]

    # Accuracy
    acc = accuracy(y_true, y_pred)
    @test 0.0 <= acc <= 1.0
    @test acc ≈ 6/8

    # Perfect accuracy
    @test accuracy(y_true, y_true) ≈ 1.0

    # Precision
    prec = precision_score(y_true, y_pred)
    @test 0.0 <= prec <= 1.0

    # Recall
    rec = recall(y_true, y_pred)
    @test 0.0 <= rec <= 1.0

    # F1 Score
    f1 = f1_score(y_true, y_pred)
    @test 0.0 <= f1 <= 1.0
    # F1 is harmonic mean of precision and recall
    expected_f1 = 2 * prec * rec / (prec + rec)
    @test f1 ≈ expected_f1 atol=1e-10

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    @test size(cm) == (2, 2)
    @test sum(cm) == length(y_true)
end

@testset "Preprocessing - Standardization" begin
    X = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0]

    # Standardize
    X_std, μ, σ = standardize(X)

    # Check mean ≈ 0
    @test all(abs.(mean(X_std, dims=1)) .< 1e-10)

    # Check std ≈ 1
    @test all(abs.(std(X_std, dims=1) .- 1.0) .< 1e-10)

    # Check reversibility
    X_reconstructed = X_std .* σ' .+ μ'
    @test X_reconstructed ≈ X

    # With return_params=true
    X_std2, params = standardize(X; return_params=true)
    @test haskey(params, :mean)
    @test haskey(params, :std)
end

@testset "Preprocessing - Normalization" begin
    X = [1.0 10.0; 2.0 20.0; 3.0 30.0]

    # Min-max normalization
    X_norm = normalize(X; method=:minmax)
    @test minimum(X_norm) >= 0.0 - 1e-10
    @test maximum(X_norm) <= 1.0 + 1e-10

    # L2 normalization
    X_l2 = normalize(X; method=:l2)
    norms = sqrt.(sum(X_l2.^2, dims=2))
    @test all(abs.(norms .- 1.0) .< 1e-10)
end

@testset "Validation - Partition Indices" begin
    n = 100
    k = 5

    # Test k-fold partitioning
    folds = partition_indices(n, k)
    @test length(folds) == k

    # All indices covered exactly once
    all_indices = vcat(folds...)
    @test sort(all_indices) == collect(1:n)

    # Roughly equal fold sizes
    fold_sizes = [length(f) for f in folds]
    @test maximum(fold_sizes) - minimum(fold_sizes) <= 1
end

@testset "Validation - K-Fold CV" begin
    X = randn(50, 3)
    y = randn(50)

    # Simple model factory for testing
    mutable struct TestModel
        β::Vector{Float64}
        fitted::Bool
        TestModel() = new(Float64[], false)
    end

    function fit!(m::TestModel, X, y)
        m.β = X \ y
        m.fitted = true
        return m
    end

    function predict(m::TestModel, X)
        return X * m.β
    end

    # Test CV
    scores = kfold_cv(TestModel, X, y; k=5, metric=mse)
    @test length(scores) == 5
    @test all(scores .>= 0)

    # Leave-one-out CV
    loo_scores = loocv(TestModel, X, y; metric=mse)
    @test length(loo_scores) == 50
end

@testset "Utils - Safe Operations" begin
    # Test logsumexp for numerical stability
    x = [1000.0, 1001.0, 1002.0]
    lse = logsumexp(x)
    @test isfinite(lse)
    @test lse > maximum(x)

    # Test softmax
    s = softmax(x)
    @test all(s .>= 0)
    @test sum(s) ≈ 1.0

    # Test with extreme values
    x_extreme = [1e10, 1e10, 1e10]
    s_extreme = softmax(x_extreme)
    @test all(isfinite.(s_extreme))
    @test all(s_extreme .≈ 1/3)
end

println("Core tests passed!")
