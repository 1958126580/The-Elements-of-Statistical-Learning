# ==============================================================================
# Tests for Kernel Smoothing Methods (Chapter 6)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/kernel_methods/kernels.jl")
include("../src/kernel_methods/nadaraya_watson.jl")
include("../src/kernel_methods/local_regression.jl")
include("../src/kernel_methods/local_polynomial.jl")
include("../src/kernel_methods/kernel_density.jl")

Random.seed!(42)

@testset "Kernel Functions" begin
    # Test Gaussian kernel
    gauss = GaussianKernel()
    @test kernel(gauss, 0.0) ≈ 1.0
    @test kernel(gauss, 1.0) < 1.0
    @test kernel(gauss, -1.0) == kernel(gauss, 1.0)  # Symmetric
    @test kernel(gauss, 10.0) ≈ 0.0 atol=1e-10

    # Test Epanechnikov kernel
    epan = EpanechnikovKernel()
    @test kernel(epan, 0.0) == 0.75
    @test kernel(epan, 0.5) > 0
    @test kernel(epan, 1.0) == 0.0  # Zero at boundary
    @test kernel(epan, 1.5) == 0.0  # Zero outside support

    # Test Tricube kernel
    tricube = TricubeKernel()
    @test kernel(tricube, 0.0) > 0
    @test kernel(tricube, 1.0) == 0.0
    @test kernel(tricube, 2.0) == 0.0

    # Test uniform kernel
    if @isdefined(UniformKernel)
        uniform = UniformKernel()
        @test kernel(uniform, 0.5) == 0.5
        @test kernel(uniform, 1.0) == 0.0
    end
end

@testset "Nadaraya-Watson Estimator" begin
    # Generate simple 1D regression data
    n = 100
    x = sort(randn(n))
    y = sin.(x) .+ 0.1 .* randn(n)

    if @isdefined(NadarayaWatson)
        for h in [0.1, 0.5, 1.0]
            model = NadarayaWatson(bandwidth=h)
            fit!(model, x, y)

            @test is_fitted(model)

            ŷ = predict(model, x)
            @test length(ŷ) == n
            @test all(isfinite.(ŷ))
        end

        # Smaller bandwidth → more flexible fit
        model_small = NadarayaWatson(bandwidth=0.1)
        model_large = NadarayaWatson(bandwidth=2.0)
        fit!(model_small, x, y)
        fit!(model_large, x, y)

        # Smaller bandwidth should fit training data better
        @test mse(y, predict(model_small, x)) <= mse(y, predict(model_large, x))

        # Predictions at new points
        x_new = range(minimum(x), maximum(x), length=20)
        ŷ_new = predict(model_small, collect(x_new))
        @test length(ŷ_new) == 20
    end
end

@testset "Local Linear Regression" begin
    n = 100
    x = sort(randn(n))
    y = x.^2 .+ 0.1 .* randn(n)

    if @isdefined(LocalLinearRegression)
        model = LocalLinearRegression(bandwidth=0.5)
        fit!(model, x, y)

        @test is_fitted(model)

        ŷ = predict(model, x)
        @test length(ŷ) == n
        @test mse(y, ŷ) < 0.2

        # Local linear should handle boundaries better than N-W
        # Test at boundary points
        x_boundary = [minimum(x), maximum(x)]
        ŷ_boundary = predict(model, x_boundary)
        @test all(isfinite.(ŷ_boundary))
    end
end

@testset "LOESS" begin
    n = 100
    x = sort(randn(n))
    y = sin.(2 .* x) .+ 0.2 .* randn(n)

    if @isdefined(LOESS)
        for span in [0.25, 0.5, 0.75]
            model = LOESS(span=span)
            fit!(model, x, y)

            @test is_fitted(model)
            ŷ = predict(model, x)
            @test length(ŷ) == n
            @test all(isfinite.(ŷ))
        end

        # Different degrees
        loess_1 = LOESS(span=0.5, degree=1)  # Local linear
        loess_2 = LOESS(span=0.5, degree=2)  # Local quadratic
        fit!(loess_1, x, y)
        fit!(loess_2, x, y)

        @test mse(y, predict(loess_1, x)) < 0.5
        @test mse(y, predict(loess_2, x)) < 0.5
    end
end

@testset "Local Polynomial Regression" begin
    n = 100
    x = sort(randn(n))
    y = x.^3 .- x .+ 0.1 .* randn(n)

    if @isdefined(LocalPolynomialRegression)
        for degree in [0, 1, 2]
            model = LocalPolynomialRegression(bandwidth=0.5, degree=degree)
            fit!(model, x, y)

            @test is_fitted(model)
            ŷ = predict(model, x)
            @test length(ŷ) == n
        end
    end
end

@testset "Kernel Density Estimation" begin
    # Generate samples from known distribution
    n = 500
    x = randn(n)  # Standard normal

    if @isdefined(KDE)
        kde = KDE(bandwidth=0.3)
        fit!(kde, x)

        @test is_fitted(kde)

        # Evaluate density
        x_grid = range(-3, 3, length=50)
        density = predict(kde, collect(x_grid))

        @test length(density) == 50
        @test all(density .>= 0)  # Non-negative

        # Should integrate to approximately 1
        dx = x_grid[2] - x_grid[1]
        integral = sum(density) * dx
        @test abs(integral - 1.0) < 0.1

        # Peak should be near 0 (mode of standard normal)
        peak_idx = argmax(density)
        @test abs(x_grid[peak_idx]) < 0.5
    end
end

@testset "Multivariate KDE" begin
    n = 200
    X = randn(n, 2)  # 2D standard normal

    if @isdefined(MultivariateKDE)
        kde = MultivariateKDE(bandwidth=0.5)
        fit!(kde, X)

        @test is_fitted(kde)

        # Evaluate at grid
        X_eval = randn(10, 2)
        density = predict(kde, X_eval)

        @test length(density) == 10
        @test all(density .>= 0)

        # Density should be higher near origin
        origin_density = predict(kde, zeros(1, 2))[1]
        far_density = predict(kde, [5.0 5.0])[1]
        @test origin_density > far_density
    end
end

@testset "Bandwidth Selection" begin
    n = 100
    x = randn(n)

    if @isdefined(silverman_bandwidth)
        h_silverman = silverman_bandwidth(x)
        @test h_silverman > 0
        @test isfinite(h_silverman)
    end

    if @isdefined(scott_bandwidth)
        h_scott = scott_bandwidth(x)
        @test h_scott > 0
    end

    if @isdefined(cv_bandwidth)
        # Cross-validation bandwidth selection
        y = sin.(x) .+ 0.1 .* randn(n)
        h_cv = cv_bandwidth(x, y; bandwidths=[0.1, 0.3, 0.5, 1.0])
        @test h_cv > 0
        @test h_cv ∈ [0.1, 0.3, 0.5, 1.0]
    end
end

@testset "Edge Cases" begin
    # Very small sample
    x_small = [1.0, 2.0, 3.0]
    y_small = [1.0, 2.0, 1.5]

    if @isdefined(NadarayaWatson)
        model = NadarayaWatson(bandwidth=1.0)
        fit!(model, x_small, y_small)
        ŷ = predict(model, x_small)
        @test length(ŷ) == 3
    end

    # Prediction at training point should be close to y
    if @isdefined(LocalLinearRegression)
        model = LocalLinearRegression(bandwidth=1.0)
        fit!(model, x_small, y_small)
        ŷ = predict(model, [2.0])
        @test abs(ŷ[1] - 2.0) < 0.5
    end
end

println("Kernel methods tests passed!")
