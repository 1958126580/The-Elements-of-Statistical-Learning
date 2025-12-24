# ==============================================================================
# Tests for Basis Expansions (Chapter 5)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/basis_expansions/polynomial.jl")
include("../src/basis_expansions/splines.jl")
include("../src/basis_expansions/natural_splines.jl")
include("../src/basis_expansions/smoothing_splines.jl")
include("../src/basis_expansions/bsplines.jl")

Random.seed!(42)

@testset "Polynomial Basis" begin
    n = 100
    x = range(-2, 2, length=n)
    X = reshape(x, n, 1)

    # Test different degrees
    for degree in [1, 2, 3, 5]
        basis = PolynomialBasis(degree=degree)

        # Transform
        X_poly = transform(basis, X)
        @test size(X_poly, 1) == n
        @test size(X_poly, 2) == degree + 1  # Including intercept

        # Check polynomial structure
        @test X_poly[:, 1] ≈ ones(n)  # Intercept
        @test X_poly[:, 2] ≈ x        # Linear term
    end

    # Fit polynomial regression
    y = x.^2 .+ 0.1 .* randn(n)  # Quadratic function

    basis = PolynomialBasis(degree=2)
    X_poly = transform(basis, X)

    # OLS fit
    β = X_poly \ y
    ŷ = X_poly * β
    @test mse(y, ŷ) < 0.05

    # Degree 1 shouldn't fit as well
    basis_1 = PolynomialBasis(degree=1)
    X_poly_1 = transform(basis_1, X)
    β_1 = X_poly_1 \ y
    ŷ_1 = X_poly_1 * β_1
    @test mse(y, ŷ_1) > mse(y, ŷ)
end

@testset "Regression Splines" begin
    n = 100
    x = sort(randn(n))
    X = reshape(x, n, 1)
    y = sin.(x) .+ 0.1 .* randn(n)

    # Cubic splines with knots
    knots = quantile(x, [0.25, 0.5, 0.75])

    if @isdefined(SplineBasis)
        basis = SplineBasis(knots=knots, degree=3)
        X_spline = transform(basis, X)

        @test size(X_spline, 1) == n
        # Number of basis functions: degree + 1 + length(knots)
        @test size(X_spline, 2) == 3 + 1 + length(knots)

        # Fit
        β = X_spline \ y
        ŷ = X_spline * β
        @test mse(y, ŷ) < 0.1
    end
end

@testset "Natural Cubic Splines" begin
    n = 100
    x = sort(randn(n))
    X = reshape(x, n, 1)
    y = x.^2 .+ 0.1 .* randn(n)

    if @isdefined(NaturalSplineBasis)
        knots = quantile(x, [0.2, 0.4, 0.6, 0.8])
        basis = NaturalSplineBasis(knots=knots)

        X_ns = transform(basis, X)
        @test size(X_ns, 1) == n

        # Natural splines are linear beyond boundary knots
        # Fit and check predictions
        β = X_ns \ y
        ŷ = X_ns * β
        @test isfinite(mse(y, ŷ))
    end
end

@testset "Smoothing Splines" begin
    n = 100
    x = sort(randn(n))
    y = sin.(x) .+ 0.1 .* randn(n)

    if @isdefined(SmoothingSpline)
        # Different smoothing parameters
        for λ in [0.001, 0.1, 1.0]
            model = SmoothingSpline(λ=λ)
            fit!(model, x, y)

            @test is_fitted(model)
            ŷ = predict(model, x)
            @test length(ŷ) == n
            @test all(isfinite.(ŷ))
        end

        # Higher λ → smoother fit
        model_low = SmoothingSpline(λ=0.001)
        model_high = SmoothingSpline(λ=10.0)
        fit!(model_low, x, y)
        fit!(model_high, x, y)

        # Low λ should fit better (potentially overfit)
        @test mse(y, predict(model_low, x)) <= mse(y, predict(model_high, x))

        # GCV selection
        if @isdefined(gcv_smoothing_spline)
            λ_gcv = gcv_smoothing_spline(x, y)
            @test λ_gcv > 0
        end
    end
end

@testset "B-Splines" begin
    n = 100
    x = sort(randn(n))
    X = reshape(x, n, 1)

    if @isdefined(BSplineBasis)
        knots = range(minimum(x), maximum(x), length=6)

        for degree in [1, 2, 3]
            basis = BSplineBasis(knots=collect(knots), degree=degree)
            X_bspline = transform(basis, X)

            @test size(X_bspline, 1) == n
            @test all(isfinite.(X_bspline))

            # B-splines should be non-negative
            @test all(X_bspline .>= -1e-10)

            # B-splines should sum to 1 (partition of unity)
            row_sums = sum(X_bspline, dims=2)
            @test all(abs.(row_sums .- 1.0) .< 0.1)  # Approximately
        end
    end
end

@testset "Multivariate Polynomial" begin
    n = 100
    X = randn(n, 2)
    y = X[:, 1].^2 .+ X[:, 1] .* X[:, 2] .+ X[:, 2].^2 .+ 0.1 .* randn(n)

    if @isdefined(PolynomialBasis)
        basis = PolynomialBasis(degree=2, include_interaction=true)
        X_poly = transform(basis, X)

        @test size(X_poly, 1) == n
        # For degree 2 with 2 variables: 1 + 2 + 3 = 6 terms
        # (1, x1, x2, x1^2, x1*x2, x2^2)

        β = X_poly \ y
        ŷ = X_poly * β
        @test mse(y, ŷ) < 0.1
    end
end

@testset "Basis Expansion Edge Cases" begin
    # Single point
    x = [1.0]
    X = reshape(x, 1, 1)

    basis = PolynomialBasis(degree=3)
    X_poly = transform(basis, X)
    @test size(X_poly) == (1, 4)

    # Empty input
    if @isdefined(validate_input)
        @test_throws ArgumentError transform(basis, reshape(Float64[], 0, 1))
    end
end

println("Basis expansions tests passed!")
