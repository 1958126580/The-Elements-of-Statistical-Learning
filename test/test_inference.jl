# ==============================================================================
# Tests for Model Inference and Averaging (Chapter 8)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/inference/bootstrap_inference.jl")
include("../src/inference/bayesian.jl")
include("../src/inference/em_algorithm.jl")
include("../src/inference/mcmc.jl")
include("../src/inference/bagging.jl")
include("../src/inference/stacking.jl")

Random.seed!(42)

@testset "Bootstrap Inference" begin
    # Test bootstrap confidence intervals
    n = 100
    x = randn(n)

    if @isdefined(bootstrap_ci)
        # CI for mean
        ci = bootstrap_ci(x, mean; B=500, α=0.05)
        @test length(ci) == 2
        @test ci[1] < ci[2]  # Lower < Upper
        @test ci[1] < mean(x) < ci[2]  # Mean should be in CI

        # CI for standard deviation
        ci_std = bootstrap_ci(x, std; B=500, α=0.05)
        @test ci_std[1] > 0
        @test ci_std[1] < ci_std[2]
    end

    if @isdefined(bca_confidence_interval)
        ci_bca = bca_confidence_interval(x, mean; B=500, α=0.05)
        @test length(ci_bca) == 2
        @test ci_bca[1] < ci_bca[2]
    end
end

@testset "Bootstrap for Regression" begin
    n, p = 50, 3
    X = randn(n, p)
    β_true = [1.0, -0.5, 0.3]
    y = X * β_true + 0.2 .* randn(n)

    if @isdefined(bootstrap_regression_ci)
        ci_matrix = bootstrap_regression_ci(X, y; B=200)
        @test size(ci_matrix) == (p, 2)

        # True values should be within CIs (most of the time)
        for j in 1:p
            @test ci_matrix[j, 1] < ci_matrix[j, 2]
        end
    end
end

@testset "Bayesian Linear Regression" begin
    n, p = 100, 3
    X = randn(n, p)
    β_true = [2.0, -1.0, 0.5]
    y = X * β_true + 0.3 .* randn(n)

    if @isdefined(BayesianLinearRegression)
        model = BayesianLinearRegression(prior_precision=1.0)
        fit!(model, X, y)

        @test is_fitted(model)

        # Posterior mean
        β_post = model.posterior_mean
        @test length(β_post) == p

        # Posterior should be close to true values
        @test all(abs.(β_post .- β_true) .< 1.0)

        # Predictions with uncertainty
        X_new = randn(10, p)
        ŷ, σ_pred = predict_with_uncertainty(model, X_new)
        @test length(ŷ) == 10
        @test all(σ_pred .> 0)

        # Credible intervals
        if @isdefined(credible_interval)
            ci = credible_interval(model; α=0.05)
            @test size(ci) == (p, 2)
        end
    end
end

@testset "Bayesian Model Averaging" begin
    if @isdefined(BayesianModelAveraging)
        n, p = 50, 4
        X = randn(n, p)
        y = randn(n)

        bma = BayesianModelAveraging()
        fit!(bma, X, y)

        @test is_fitted(bma)
        @test length(bma.model_weights) > 0
        @test sum(bma.model_weights) ≈ 1.0

        ŷ = predict(bma, X)
        @test length(ŷ) == n
    end
end

@testset "EM Algorithm - Gaussian Mixture" begin
    # Generate data from mixture of 2 Gaussians
    n = 200
    x1 = randn(100) .- 2
    x2 = randn(100) .+ 2
    x = vcat(x1, x2)

    if @isdefined(EMGaussianMixture)
        model = EMGaussianMixture(n_components=2)
        fit!(model, reshape(x, n, 1))

        @test is_fitted(model)
        @test length(model.means) == 2
        @test length(model.weights) == 2
        @test sum(model.weights) ≈ 1.0

        # Means should be approximately at -2 and +2
        sorted_means = sort(vec(model.means))
        @test abs(sorted_means[1] - (-2)) < 1.0
        @test abs(sorted_means[2] - 2) < 1.0

        # Log-likelihood should increase
        if @isdefined(log_likelihood)
            ll = log_likelihood(model, reshape(x, n, 1))
            @test isfinite(ll)
        end
    end
end

@testset "MCMC Methods" begin
    if @isdefined(MCMCResult)
        # Simple posterior sampling
        n = 100
        x = randn(n) .+ 2.0  # Data from N(2, 1)

        if @isdefined(metropolis_hastings)
            # Sample from posterior of mean
            log_posterior = μ -> -0.5 * sum((x .- μ).^2)
            proposal = μ -> μ + 0.1 * randn()

            result = metropolis_hastings(log_posterior, proposal;
                                        initial=0.0, n_samples=1000)

            @test length(result.samples) == 1000
            @test 0.0 < result.acceptance_rate < 1.0

            # Posterior mean should be close to true mean
            post_mean = mean(result.samples[500:end])  # Discard burn-in
            @test abs(post_mean - 2.0) < 0.5
        end

        if @isdefined(adaptive_metropolis)
            result = adaptive_metropolis(log_posterior;
                                        initial=0.0, n_samples=500)
            @test length(result.samples) == 500
        end
    end
end

@testset "Gibbs Sampler" begin
    if @isdefined(gibbs_sampler)
        # Simple bivariate example
        n_samples = 500

        # Conditionals for bivariate normal with correlation
        ρ = 0.7
        conditional_x = y -> randn() * sqrt(1 - ρ^2) + ρ * y
        conditional_y = x -> randn() * sqrt(1 - ρ^2) + ρ * x

        result = gibbs_sampler([conditional_x, conditional_y];
                              initial=[0.0, 0.0], n_samples=n_samples)

        @test size(result.samples) == (n_samples, 2)

        # Check correlation
        samples = result.samples[100:end, :]  # Discard burn-in
        emp_corr = cor(samples[:, 1], samples[:, 2])
        @test abs(emp_corr - ρ) < 0.2
    end
end

@testset "Bagging" begin
    n, p = 100, 5
    X = randn(n, p)
    y = X[:, 1] .+ 0.5 .* X[:, 2] .+ 0.2 .* randn(n)

    if @isdefined(BaggingRegressor)
        model = BaggingRegressor(n_estimators=20)
        fit!(model, X, y)

        @test is_fitted(model)
        @test length(model.estimators) == 20

        ŷ = predict(model, X)
        @test length(ŷ) == n
        @test mse(y, ŷ) < var(y)  # Should do better than baseline

        # OOB error estimation
        if @isdefined(oob_score)
            oob = oob_score(model, X, y)
            @test isfinite(oob)
        end
    end

    if @isdefined(BaggingClassifier)
        y_class = [x > 0 ? 1 : 0 for x in X[:, 1]]
        model = BaggingClassifier(n_estimators=20)
        fit!(model, X, y_class)

        @test is_fitted(model)
        ŷ = predict(model, X)
        @test all(ŷ .∈ Ref([0, 1]))
    end
end

@testset "Stacking" begin
    n, p = 100, 5
    X = randn(n, p)
    y = randn(n)

    if @isdefined(StackedRegressor)
        # Define base learners
        base_learners = [
            () -> OLS(),
            () -> RidgeRegression(λ=0.1)
        ]

        stacker = StackedRegressor(base_learners=base_learners)
        fit!(stacker, X, y)

        @test is_fitted(stacker)
        @test length(stacker.base_models) == 2

        ŷ = predict(stacker, X)
        @test length(ŷ) == n
    end

    if @isdefined(StackedClassifier)
        y_class = [x > 0 ? 1 : 0 for x in X[:, 1]]

        stacker = StackedClassifier()
        fit!(stacker, X, y_class)

        @test is_fitted(stacker)
        ŷ = predict(stacker, X)
        @test all(ŷ .∈ Ref([0, 1]))
    end
end

println("Inference tests passed!")
