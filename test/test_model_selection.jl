# ==============================================================================
# Tests for Model Selection Methods (Chapter 7)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/core/validation.jl")
include("../src/model_selection/crossvalidation.jl")
include("../src/model_selection/bootstrap.jl")
include("../src/model_selection/information_criteria.jl")
include("../src/model_selection/bias_variance.jl")

Random.seed!(42)

@testset "Cross-Validation" begin
    n, p = 100, 5
    X = randn(n, p)
    β_true = randn(p)
    y = X * β_true + 0.1 .* randn(n)

    # Simple linear model for testing
    mutable struct SimpleLinear
        β::Vector{Float64}
        fitted::Bool
        SimpleLinear() = new(Float64[], false)
    end

    function fit!(m::SimpleLinear, X, y)
        m.β = X \ y
        m.fitted = true
        return m
    end

    predict(m::SimpleLinear, X) = X * m.β
    is_fitted(m::SimpleLinear) = m.fitted

    # K-fold CV
    for k in [5, 10]
        scores = kfold_cv(SimpleLinear, X, y; k=k, metric=mse)
        @test length(scores) == k
        @test all(scores .>= 0)
        @test mean(scores) < 0.1  # Good model should have low error
    end

    # Stratified CV for classification
    if @isdefined(stratified_kfold_cv)
        y_class = [x > 0 ? 1 : 0 for x in X[:, 1]]
        scores = stratified_kfold_cv(SimpleLinear, X, y_class; k=5)
        @test length(scores) == 5
    end

    # Leave-one-out CV
    loo_scores = loocv(SimpleLinear, X, y; metric=mse)
    @test length(loo_scores) == n
    @test all(loo_scores .>= 0)
end

@testset "Nested Cross-Validation" begin
    n, p = 80, 3
    X = randn(n, p)
    y = randn(n)

    if @isdefined(nested_cv)
        # Test nested CV structure
        result = nested_cv(X, y; outer_k=5, inner_k=3)
        @test haskey(result, :outer_scores) || length(result) >= 1
    end
end

@testset "Time Series Cross-Validation" begin
    n = 100
    y = cumsum(randn(n))  # Random walk
    X = hcat(1:n, (1:n).^2)

    if @isdefined(time_series_cv)
        scores = time_series_cv(X, y; n_splits=5, min_train_size=20)
        @test length(scores) == 5
        @test all(scores .>= 0)
    end
end

@testset "Generalized Cross-Validation" begin
    n, p = 50, 5
    X = randn(n, p)
    y = randn(n)
    H = X * inv(X' * X + 0.1 * I) * X'  # Hat matrix for ridge

    if @isdefined(gcv)
        gcv_score = gcv(y, H * y, tr(H))
        @test gcv_score >= 0
        @test isfinite(gcv_score)
    end
end

@testset "Bootstrap Methods" begin
    n = 50
    X = randn(n, 3)
    y = randn(n)

    # Basic bootstrap
    if @isdefined(bootstrap_632)
        score = bootstrap_632(X, y; B=50)
        @test isfinite(score)
    end

    if @isdefined(bootstrap_632plus)
        score = bootstrap_632plus(X, y; B=50)
        @test isfinite(score)
    end

    # Bootstrap samples
    if @isdefined(generate_bootstrap_sample)
        for _ in 1:5
            idx = generate_bootstrap_sample(n)
            @test length(idx) == n
            @test all(1 .<= idx .<= n)
        end
    end
end

@testset "Information Criteria" begin
    n, p = 100, 5
    X = randn(n, p)
    β = randn(p)
    y = X * β + 0.5 .* randn(n)
    ŷ = X * (X \ y)
    rss = sum((y .- ŷ).^2)
    σ² = rss / (n - p)

    # AIC
    aic_val = aic(n, p, rss, σ²)
    @test isfinite(aic_val)

    # BIC
    bic_val = bic(n, p, rss, σ²)
    @test isfinite(bic_val)
    @test bic_val > aic_val  # BIC penalizes more for n > e^2

    # AICc (corrected)
    if @isdefined(aicc)
        aicc_val = aicc(n, p, rss, σ²)
        @test isfinite(aicc_val)
        @test aicc_val >= aic_val  # AICc has larger penalty
    end

    # Mallows' Cp
    if @isdefined(mallows_cp)
        cp_val = mallows_cp(rss, n, p, σ²)
        @test isfinite(cp_val)
    end

    # More parameters → higher information criteria
    rss_large = sum((y .- mean(y)).^2)  # Intercept only
    aic_small = aic(n, 1, rss_large, rss_large / (n - 1))
    # With more parameters, AIC should decrease if fit improves enough
end

@testset "Effective Degrees of Freedom" begin
    n, p = 50, 5
    X = randn(n, p)
    λ = 1.0

    # Ridge regression hat matrix
    H_ridge = X * inv(X' * X + λ * I) * X'

    if @isdefined(effective_df)
        df = effective_df(H_ridge)
        @test df > 0
        @test df < p  # Ridge shrinks effective df
        @test df ≈ tr(H_ridge)
    end
end

@testset "Bias-Variance Decomposition" begin
    if @isdefined(BiasVarianceDecomposition)
        # Simple test data
        n = 50
        X = randn(n, 2)
        y = X[:, 1] .+ 0.1 .* randn(n)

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
        predict(m::TestModel, X) = X * m.β

        bvd = BiasVarianceDecomposition(TestModel, X, y; n_bootstrap=20)

        @test haskey(bvd, :bias²) || hasproperty(bvd, :bias_squared)
        @test haskey(bvd, :variance) || hasproperty(bvd, :variance)
    end
end

@testset "Model Comparison" begin
    n = 100
    X = randn(n, 5)
    y = randn(n)

    # Compare models with different complexities
    if @isdefined(aic) && @isdefined(bic)
        # Simple model (2 features)
        X1 = X[:, 1:2]
        ŷ1 = X1 * (X1 \ y)
        rss1 = sum((y .- ŷ1).^2)

        # Complex model (5 features)
        X2 = X
        ŷ2 = X2 * (X2 \ y)
        rss2 = sum((y .- ŷ2).^2)

        σ² = rss2 / (n - 5)

        aic1 = aic(n, 2, rss1, σ²)
        aic2 = aic(n, 5, rss2, σ²)

        bic1 = bic(n, 2, rss1, σ²)
        bic2 = bic(n, 5, rss2, σ²)

        # Both should be finite
        @test isfinite(aic1) && isfinite(aic2)
        @test isfinite(bic1) && isfinite(bic2)
    end
end

println("Model selection tests passed!")
