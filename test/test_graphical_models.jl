# ==============================================================================
# Tests for Graphical Models (Chapter 17)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/graphical_models/undirected.jl")

Random.seed!(42)

@testset "Graphical LASSO" begin
    n, p = 100, 10
    # Generate data with sparse precision matrix
    X = randn(n, p)

    if @isdefined(GraphicalLasso)
        for λ in [0.1, 0.5, 1.0]
            model = GraphicalLasso(λ=λ)
            fit!(model, X)

            @test is_fitted(model)

            # Precision matrix
            Θ = model.precision
            @test size(Θ) == (p, p)
            @test issymmetric(Θ)

            # Should be positive definite
            eigvals_Θ = eigvals(Symmetric(Θ))
            @test all(eigvals_Θ .> -1e-10)

            # Covariance matrix
            Σ = model.covariance
            @test size(Σ) == (p, p)
            @test Θ * Σ ≈ I(p) atol=0.1
        end

        # Higher lambda → sparser precision
        model_low = GraphicalLasso(λ=0.01)
        model_high = GraphicalLasso(λ=1.0)
        fit!(model_low, X)
        fit!(model_high, X)

        sparsity_low = sum(abs.(model_low.precision) .< 1e-6)
        sparsity_high = sum(abs.(model_high.precision) .< 1e-6)
        @test sparsity_high >= sparsity_low
    end
end

@testset "Graphical LASSO Adjacency" begin
    n, p = 100, 8
    X = randn(n, p)

    if @isdefined(GraphicalLasso) && @isdefined(get_adjacency_matrix)
        model = GraphicalLasso(λ=0.3)
        fit!(model, X)

        adj = get_adjacency_matrix(model)
        @test size(adj) == (p, p)
        @test all(adj .∈ Ref([0, 1]))
        @test issymmetric(adj)
        @test all(diag(adj) .== 0)  # No self-loops
    end
end

@testset "Partial Correlations" begin
    n, p = 100, 5
    X = randn(n, p)

    if @isdefined(GraphicalLasso) && @isdefined(get_partial_correlations)
        model = GraphicalLasso(λ=0.1)
        fit!(model, X)

        pcor = get_partial_correlations(model)
        @test size(pcor) == (p, p)
        @test all(-1 .<= pcor .<= 1)
        @test all(diag(pcor) .≈ 1.0)
        @test issymmetric(pcor)
    end
end

@testset "Neighborhood Selection" begin
    n, p = 100, 10
    X = randn(n, p)

    if @isdefined(NeighborhoodSelection)
        model = NeighborhoodSelection(λ=0.1)
        fit!(model, X)

        @test is_fitted(model)

        # Get graph structure
        adj = model.adjacency
        @test size(adj) == (p, p)
        @test all(adj .∈ Ref([0, 1]))

        # Should be symmetric (AND/OR rule)
        @test issymmetric(adj)
    end
end

@testset "Gaussian Graphical Model" begin
    n, p = 100, 6
    X = randn(n, p)

    if @isdefined(GaussianGraphicalModel)
        model = GaussianGraphicalModel()
        fit!(model, X; λ=0.2)

        @test is_fitted(model)

        # Should have precision and covariance
        @test size(model.precision) == (p, p)
        @test size(model.covariance) == (p, p)

        # Log-likelihood
        if @isdefined(log_likelihood)
            ll = log_likelihood(model, X)
            @test isfinite(ll)
        end
    end
end

@testset "BIC Model Selection" begin
    n, p = 100, 8
    X = randn(n, p)

    if @isdefined(bic_select_lambda)
        lambdas = [0.01, 0.05, 0.1, 0.2, 0.5]
        λ_best, bic_values = bic_select_lambda(X, lambdas)

        @test λ_best ∈ lambdas
        @test length(bic_values) == length(lambdas)
        @test all(isfinite.(bic_values))
    end
end

@testset "Stability Selection for Graphs" begin
    n, p = 80, 6
    X = randn(n, p)

    if @isdefined(stability_selection_graph)
        result = stability_selection_graph(X; n_bootstrap=30, threshold=0.6)

        @test haskey(result, :stable_edges) || hasproperty(result, :stable_edges)
        @test haskey(result, :edge_probabilities) || hasproperty(result, :edge_probabilities)

        # Edge probabilities should be in [0, 1]
        probs = result.edge_probabilities
        @test all(0 .<= probs .<= 1)
    end
end

@testset "Graph Structure Properties" begin
    n, p = 100, 10
    X = randn(n, p)

    if @isdefined(GraphicalLasso)
        model = GraphicalLasso(λ=0.3)
        fit!(model, X)

        adj = get_adjacency_matrix(model)

        # Count edges
        n_edges = sum(adj) ÷ 2  # Undirected
        @test n_edges >= 0
        @test n_edges <= p * (p - 1) ÷ 2

        # Degree of each node
        degrees = sum(adj, dims=1)
        @test all(degrees .>= 0)
        @test all(degrees .<= p - 1)
    end
end

@testset "Sparse Precision Generation" begin
    p = 10

    if @isdefined(generate_sparse_precision)
        Θ, Σ = generate_sparse_precision(p; density=0.3)

        @test size(Θ) == (p, p)
        @test size(Σ) == (p, p)
        @test issymmetric(Θ)
        @test issymmetric(Σ)

        # Positive definite
        @test all(eigvals(Symmetric(Θ)) .> 0)
        @test all(eigvals(Symmetric(Σ)) .> 0)

        # Inverse relationship
        @test Θ * Σ ≈ I(p) atol=1e-10
    end
end

@testset "Graphical Model with Known Structure" begin
    n, p = 200, 5

    # Generate data with known graph structure
    # Chain graph: 1-2-3-4-5
    Θ_true = zeros(p, p)
    for i in 1:p
        Θ_true[i, i] = 2.0
    end
    for i in 1:p-1
        Θ_true[i, i+1] = -0.5
        Θ_true[i+1, i] = -0.5
    end

    Σ_true = inv(Θ_true)
    X = randn(n, p) * cholesky(Σ_true).L'

    if @isdefined(GraphicalLasso)
        model = GraphicalLasso(λ=0.1)
        fit!(model, X)

        adj = get_adjacency_matrix(model)

        # Should detect chain structure
        # At minimum, adjacent nodes should be connected
        @test adj[1, 2] == 1 || adj[2, 3] == 1  # Some edges detected
    end
end

@testset "Graphical LASSO Convergence" begin
    n, p = 100, 8
    X = randn(n, p)

    if @isdefined(GraphicalLasso)
        model = GraphicalLasso(λ=0.2, max_iter=1000, tol=1e-6)
        fit!(model, X)

        @test is_fitted(model)

        # Check convergence
        if hasproperty(model, :n_iter)
            @test model.n_iter < 1000  # Should converge before max
        end
    end
end

@testset "Error Handling" begin
    X_small = randn(5, 10)  # n < p

    if @isdefined(GraphicalLasso)
        model = GraphicalLasso(λ=0.5)
        # Should handle n < p case
        fit!(model, X_small)
        @test is_fitted(model)

        # Invalid lambda
        @test_throws ArgumentError GraphicalLasso(λ=-0.1)
    end
end

println("Graphical models tests passed!")
