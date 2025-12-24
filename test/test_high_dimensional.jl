# ==============================================================================
# Tests for High-Dimensional Methods (Chapter 18)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/high_dimensional/sparse_methods.jl")

Random.seed!(42)

@testset "Sure Independence Screening (SIS)" begin
    n, p = 100, 500  # p >> n
    X = randn(n, p)

    # Sparse true model: only first 5 features matter
    β_true = zeros(p)
    β_true[1:5] = [2.0, -1.5, 1.0, -0.8, 0.5]
    y = X * β_true + 0.3 .* randn(n)

    if @isdefined(SureIndependenceScreening)
        sis = SureIndependenceScreening(n_features=20)
        fit!(sis, X, y)

        @test is_fitted(sis)

        # Selected features
        selected = sis.selected_features
        @test length(selected) == 20
        @test all(1 .<= selected .<= p)

        # True features should be selected
        true_selected = sum(selected .<= 5)
        @test true_selected >= 3  # Most of true features selected

        # Reduced X
        X_reduced = transform(sis, X)
        @test size(X_reduced) == (n, 20)
    end
end

@testset "Iterative SIS" begin
    n, p = 100, 200
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = randn(5)
    y = X * β_true + 0.2 .* randn(n)

    if @isdefined(IterativeSIS)
        isis = IterativeSIS(n_features=15, n_iter=3)
        fit!(isis, X, y)

        @test is_fitted(isis)
        @test length(isis.selected_features) == 15

        # Coefficients
        β = isis.coefficients
        @test length(β) == 15
    end
end

@testset "SCAD Regression" begin
    n, p = 100, 50
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = [2.0, -1.5, 1.0, -0.5, 0.3]
    y = X * β_true + 0.2 .* randn(n)

    if @isdefined(SCADRegression)
        model = SCADRegression(λ=0.1, a=3.7)
        fit!(model, X, y)

        @test is_fitted(model)

        β = model.β
        @test length(β) == p

        # Should be sparse
        @test sum(abs.(β) .< 1e-6) > 0

        # True non-zero should be larger
        @test all(abs.(β[1:3]) .> abs.(β[end-2:end]) .- 0.5)

        # Predictions
        ŷ = predict(model, X)
        @test length(ŷ) == n
        @test mse(y, ŷ) < var(y)
    end
end

@testset "MCP Regression" begin
    n, p = 100, 50
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = [1.5, -1.0, 0.8, -0.6, 0.4]
    y = X * β_true + 0.2 .* randn(n)

    if @isdefined(MCPRegression)
        model = MCPRegression(λ=0.1, γ=3.0)
        fit!(model, X, y)

        @test is_fitted(model)

        β = model.β
        @test length(β) == p

        # Should be sparse
        @test sum(abs.(β) .< 1e-6) > 0

        ŷ = predict(model, X)
        @test length(ŷ) == n
    end
end

@testset "SCAD vs MCP vs LASSO" begin
    n, p = 100, 30
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = [3.0, -2.0, 1.5, -1.0, 0.5]
    y = X * β_true + 0.2 .* randn(n)

    λ = 0.1

    if @isdefined(SCADRegression) && @isdefined(MCPRegression) && @isdefined(LassoRegression)
        scad = SCADRegression(λ=λ)
        mcp = MCPRegression(λ=λ)
        lasso = LassoRegression(λ=λ)

        fit!(scad, X, y)
        fit!(mcp, X, y)
        fit!(lasso, X, y)

        # All should produce sparse solutions
        @test sum(abs.(scad.β) .< 1e-6) > 0
        @test sum(abs.(mcp.β) .< 1e-6) > 0
        @test sum(abs.(lasso.β) .< 1e-6) > 0

        # SCAD and MCP should have less bias for large coefficients
        # (This is the key advantage)
        @test abs(scad.β[1]) >= abs(lasso.β[1]) - 0.5
        @test abs(mcp.β[1]) >= abs(lasso.β[1]) - 0.5
    end
end

@testset "Dantzig Selector" begin
    n, p = 100, 50
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = [1.0, -0.8, 0.6, -0.4, 0.2]
    y = X * β_true + 0.1 .* randn(n)

    if @isdefined(DantzigSelector)
        model = DantzigSelector(λ=0.1)
        fit!(model, X, y)

        @test is_fitted(model)

        β = model.β
        @test length(β) == p

        # Should be sparse
        @test sum(abs.(β) .< 1e-6) > 0

        ŷ = predict(model, X)
        @test length(ŷ) == n
    end
end

@testset "Cross-Validation for Lambda" begin
    n, p = 100, 30
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:5] = randn(5)
    y = X * β_true + 0.2 .* randn(n)

    if @isdefined(SCADRegression) && @isdefined(cv_select_lambda)
        lambdas = [0.01, 0.05, 0.1, 0.2, 0.5]
        λ_best, cv_errors = cv_select_lambda(SCADRegression, X, y, lambdas; k=5)

        @test λ_best ∈ lambdas
        @test length(cv_errors) == length(lambdas)
        @test all(cv_errors .>= 0)
    end
end

@testset "Regularization Path" begin
    n, p = 100, 20
    X = randn(n, p)
    y = randn(n)

    if @isdefined(SCADRegression) && @isdefined(regularization_path)
        lambdas = range(0.01, 1.0, length=10)
        path = regularization_path(SCADRegression, X, y, collect(lambdas))

        @test size(path) == (p, 10)

        # Coefficients should shrink with increasing lambda
        norms = [norm(path[:, i]) for i in 1:10]
        @test norms[1] >= norms[end]
    end
end

@testset "High-Dimensional Inference" begin
    n, p = 100, 50
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1] = 3.0  # Strong signal
    y = X * β_true + 0.5 .* randn(n)

    if @isdefined(debiased_lasso)
        result = debiased_lasso(X, y; λ=0.1)

        @test haskey(result, :coefficients) || hasproperty(result, :coefficients)
        @test haskey(result, :standard_errors) || hasproperty(result, :standard_errors)

        # First coefficient should be significant
        β_debiased = result.coefficients
        se = result.standard_errors
        @test abs(β_debiased[1]) / se[1] > 2  # z-score > 2
    end
end

@testset "Screening Correlation" begin
    n, p = 50, 100
    X = randn(n, p)
    y = randn(n)

    if @isdefined(marginal_correlations)
        cors = marginal_correlations(X, y)
        @test length(cors) == p
        @test all(-1 .<= cors .<= 1)
    end

    if @isdefined(rank_by_correlation)
        ranks = rank_by_correlation(X, y)
        @test length(ranks) == p
        @test sort(ranks) == collect(1:p)  # Valid permutation
    end
end

@testset "Sparse Eigenvalue Methods" begin
    n, p = 100, 50
    X = randn(n, p)

    if @isdefined(sparse_pca_screening)
        result = sparse_pca_screening(X; n_components=3, sparsity=0.3)

        @test size(result.loadings) == (p, 3)
        @test size(result.scores) == (n, 3)

        # Check sparsity
        sparsity = sum(abs.(result.loadings) .< 1e-6) / length(result.loadings)
        @test sparsity > 0.2
    end
end

@testset "Error Handling" begin
    X = randn(10, 5)
    y_wrong = randn(8)

    if @isdefined(SCADRegression)
        model = SCADRegression()
        @test_throws DimensionMismatch fit!(model, X, y_wrong)

        # Invalid parameters
        @test_throws ArgumentError SCADRegression(λ=-0.1)
        @test_throws ArgumentError SCADRegression(a=1.5)  # a must be > 2
    end

    if @isdefined(MCPRegression)
        @test_throws ArgumentError MCPRegression(λ=-0.1)
        @test_throws ArgumentError MCPRegression(γ=0.5)  # γ must be > 1
    end
end

@testset "Ultra-High Dimensional" begin
    n, p = 50, 1000  # Very sparse
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:3] = [2.0, -1.5, 1.0]
    y = X * β_true + 0.1 .* randn(n)

    if @isdefined(SureIndependenceScreening)
        # First screen to reduce dimension
        sis = SureIndependenceScreening(n_features=30)
        fit!(sis, X, y)

        X_screened = transform(sis, X)
        @test size(X_screened) == (n, 30)

        # True features should be in screened set
        selected = sis.selected_features
        @test 1 ∈ selected || 2 ∈ selected  # At least one true feature
    end
end

println("High-dimensional methods tests passed!")
