# ==============================================================================
# Tests for Linear Regression Methods (Chapter 3)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/linear/ols.jl")
include("../src/linear/ridge.jl")
include("../src/linear/lasso.jl")
include("../src/linear/elastic_net.jl")
include("../src/linear/pcr.jl")
include("../src/linear/pls.jl")
include("../src/linear/subset_selection.jl")

Random.seed!(42)

@testset "OLS Regression" begin
    # Generate simple linear data
    n, p = 100, 3
    X = randn(n, p)
    β_true = [2.0, -1.0, 0.5]
    y = X * β_true + randn(n) * 0.1

    # Fit OLS
    model = OLS()
    @test !is_fitted(model)

    fit!(model, X, y)
    @test is_fitted(model)

    # Check coefficients are close to true values
    @test length(model.β) == p
    @test all(abs.(model.β .- β_true) .< 0.3)

    # Predictions
    ŷ = predict(model, X)
    @test length(ŷ) == n
    @test mse(y, ŷ) < 0.02  # Should be close to noise variance

    # With intercept
    model_int = OLS(fit_intercept=true)
    fit!(model_int, X, y)
    @test length(model_int.β) == p
    @test !isnothing(model_int.β₀) || model_int.intercept ≈ 0.0 atol=0.5

    # Test on new data
    X_new = randn(10, p)
    ŷ_new = predict(model, X_new)
    @test length(ŷ_new) == 10
end

@testset "Ridge Regression" begin
    n, p = 100, 10
    X = randn(n, p)
    β_true = randn(p)
    y = X * β_true + randn(n) * 0.5

    # Test different lambda values
    for λ in [0.01, 0.1, 1.0, 10.0]
        model = RidgeRegression(λ=λ)
        fit!(model, X, y)

        @test is_fitted(model)
        @test length(model.β) == p

        # Ridge should shrink coefficients
        if λ > 0.1
            @test norm(model.β) < norm(β_true)
        end

        ŷ = predict(model, X)
        @test length(ŷ) == n
    end

    # Higher lambda → smaller coefficients
    model_low = RidgeRegression(λ=0.1)
    model_high = RidgeRegression(λ=100.0)
    fit!(model_low, X, y)
    fit!(model_high, X, y)
    @test norm(model_high.β) < norm(model_low.β)

    # Cross-validation for lambda selection
    if @isdefined(ridge_cv)
        λ_best, cv_errors = ridge_cv(X, y; lambdas=[0.01, 0.1, 1.0, 10.0])
        @test λ_best > 0
        @test length(cv_errors) == 4
    end
end

@testset "LASSO Regression" begin
    n, p = 100, 20
    X = randn(n, p)
    # Sparse true coefficients
    β_true = zeros(p)
    β_true[1:3] = [2.0, -1.5, 1.0]
    y = X * β_true + randn(n) * 0.3

    # Fit LASSO
    model = LassoRegression(λ=0.1)
    fit!(model, X, y)

    @test is_fitted(model)
    @test length(model.β) == p

    # LASSO should produce sparse coefficients
    @test sum(abs.(model.β) .< 1e-6) > 0  # Some zeros

    # True non-zero coefficients should be larger
    @test abs(model.β[1]) > abs(model.β[end])

    # Different lambdas
    model_high = LassoRegression(λ=1.0)
    fit!(model_high, X, y)
    @test sum(abs.(model_high.β) .< 1e-6) >= sum(abs.(model.β) .< 1e-6)

    # Predictions
    ŷ = predict(model, X)
    @test length(ŷ) == n
end

@testset "Elastic Net" begin
    n, p = 100, 15
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = randn(5)
    y = X * β_true + randn(n) * 0.2

    # Fit Elastic Net
    model = ElasticNetRegression(λ=0.1, α=0.5)
    fit!(model, X, y)

    @test is_fitted(model)
    @test length(model.β) == p

    # Pure Ridge (α=0)
    model_ridge = ElasticNetRegression(λ=0.1, α=0.0)
    fit!(model_ridge, X, y)

    # Pure LASSO (α=1)
    model_lasso = ElasticNetRegression(λ=0.1, α=1.0)
    fit!(model_lasso, X, y)

    # LASSO should be sparser
    @test sum(abs.(model_lasso.β) .< 1e-6) >= sum(abs.(model_ridge.β) .< 1e-6)
end

@testset "PCR - Principal Components Regression" begin
    n, p = 100, 10
    X = randn(n, p)
    y = X[:, 1] + 0.5 * X[:, 2] + randn(n) * 0.1

    # Fit PCR with different number of components
    for n_components in [2, 5, 10]
        model = PCRegression(n_components=n_components)
        fit!(model, X, y)

        @test is_fitted(model)
        ŷ = predict(model, X)
        @test length(ŷ) == n
    end

    # More components should give better fit
    model_2 = PCRegression(n_components=2)
    model_10 = PCRegression(n_components=10)
    fit!(model_2, X, y)
    fit!(model_10, X, y)

    mse_2 = mse(y, predict(model_2, X))
    mse_10 = mse(y, predict(model_10, X))
    @test mse_10 <= mse_2
end

@testset "PLS - Partial Least Squares" begin
    n, p = 100, 10
    X = randn(n, p)
    y = X[:, 1] + X[:, 2] + randn(n) * 0.1

    model = PLSRegression(n_components=3)
    fit!(model, X, y)

    @test is_fitted(model)
    @test size(model.x_loadings, 2) == 3
    @test size(model.y_loadings, 2) == 3

    ŷ = predict(model, X)
    @test length(ŷ) == n
    @test mse(y, ŷ) < 0.5  # Should fit reasonably well
end

@testset "Subset Selection" begin
    n, p = 50, 5
    X = randn(n, p)
    β_true = [1.0, 2.0, 0.0, 0.0, 0.0]  # Only first 2 features matter
    y = X * β_true + randn(n) * 0.1

    # Best subset (exhaustive)
    if p <= 10 && @isdefined(BestSubsetSelection)
        model = BestSubsetSelection(max_features=p)
        fit!(model, X, y)
        @test is_fitted(model)
        @test sum(model.selected_features) >= 2
    end

    # Forward stepwise
    if @isdefined(ForwardStepwise)
        model_fwd = ForwardStepwise(max_features=3)
        fit!(model_fwd, X, y)
        @test is_fitted(model_fwd)
        @test sum(model_fwd.selected_features) <= 3
    end

    # Backward stepwise
    if @isdefined(BackwardStepwise)
        model_bwd = BackwardStepwise(min_features=2)
        fit!(model_bwd, X, y)
        @test is_fitted(model_bwd)
    end
end

@testset "Error Handling" begin
    X = randn(10, 3)
    y_wrong = randn(5)

    model = OLS()
    @test_throws DimensionMismatch fit!(model, X, y_wrong)

    # Prediction before fitting
    @test_throws ErrorException predict(model, X)
end

println("Linear regression tests passed!")
