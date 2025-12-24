# ==============================================================================
# Main Test Runner for ElementsOfStatisticalLearning
# ==============================================================================
#
# Run all tests with: julia --project=. test/runtests.jl
# Or use Pkg.test() from the package directory
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Set random seed for reproducibility
Random.seed!(42)

# Define the test directory
const TEST_DIR = @__DIR__

println("="^80)
println("ElementsOfStatisticalLearning.jl - Comprehensive Test Suite")
println("="^80)
println()

# ==============================================================================
# Core Tests
# ==============================================================================
@testset "ElementsOfStatisticalLearning Tests" begin

    # Core utilities and types
    @testset "Core" begin
        include("test_core.jl")
    end

    # Chapter 3: Linear Regression Methods
    @testset "Linear Regression (Ch 3)" begin
        include("test_linear_regression.jl")
    end

    # Chapter 4: Linear Classification Methods
    @testset "Linear Classification (Ch 4)" begin
        include("test_linear_classification.jl")
    end

    # Chapter 5: Basis Expansions
    @testset "Basis Expansions (Ch 5)" begin
        include("test_basis_expansions.jl")
    end

    # Chapter 6: Kernel Methods
    @testset "Kernel Methods (Ch 6)" begin
        include("test_kernel_methods.jl")
    end

    # Chapter 7: Model Selection
    @testset "Model Selection (Ch 7)" begin
        include("test_model_selection.jl")
    end

    # Chapter 8: Inference
    @testset "Inference (Ch 8)" begin
        include("test_inference.jl")
    end

    # Chapter 9-10: Trees and Boosting
    @testset "Trees and Boosting (Ch 9-10)" begin
        include("test_cart.jl")
        include("test_gradient_boosting.jl")
    end

    # Chapter 11: Neural Networks
    @testset "Neural Networks (Ch 11)" begin
        include("test_neural_networks.jl")
    end

    # Chapter 12: Support Vector Machines
    @testset "SVMs (Ch 12)" begin
        include("test_svm.jl")
    end

    # Chapter 13: Prototype Methods
    @testset "Prototype Methods (Ch 13)" begin
        include("test_prototype_methods.jl")
    end

    # Chapter 14: Unsupervised Learning
    @testset "Unsupervised Learning (Ch 14)" begin
        include("test_unsupervised.jl")
    end

    # Chapter 15-16: Ensemble Methods
    @testset "Ensemble Methods (Ch 15-16)" begin
        include("test_ensemble.jl")
    end

    # Chapter 17: Graphical Models
    @testset "Graphical Models (Ch 17)" begin
        include("test_graphical_models.jl")
    end

    # Chapter 18: High-Dimensional Methods
    @testset "High-Dimensional (Ch 18)" begin
        include("test_high_dimensional.jl")
    end

end

println()
println("="^80)
println("All tests completed!")
println("="^80)
