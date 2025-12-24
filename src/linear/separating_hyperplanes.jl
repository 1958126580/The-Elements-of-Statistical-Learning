# ==============================================================================
# Separating Hyperplanes (ESL Section 4.5)
# ==============================================================================

"""
    Perceptron <: ClassificationModel{Int}

Rosenblatt's perceptron learning algorithm.

From ESL Section 4.5.1: Find a separating hyperplane by updating:
    β ← β + ρyᵢxᵢ  for misclassified points

Only converges if data is linearly separable.
"""
mutable struct Perceptron <: ClassificationModel{Int}
    β::Vector{Float64}
    β₀::Float64
    classes::Vector{Int}
    fitted::Bool
    learning_rate::Float64
    max_iter::Int
    n_iter::Int
    converged::Bool

    function Perceptron(; learning_rate::Real=1.0, max_iter::Int=1000)
        new(Float64[], 0.0, Int[], false, Float64(learning_rate),
            max_iter, 0, false)
    end
end

function fit!(model::Perceptron, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    model.classes = sort(unique(y))
    length(model.classes) == 2 || throw(ArgumentError("Binary classification only"))

    X_f = Float64.(X)
    # Map to -1, +1
    y_signed = [yi == model.classes[2] ? 1.0 : -1.0 for yi in y]

    model.β = zeros(p)
    model.β₀ = 0.0

    model.converged = false
    for iter in 1:model.max_iter
        misclassified = false

        for i in 1:n
            ŷ = sign(dot(X_f[i, :], model.β) + model.β₀)
            if ŷ != y_signed[i]
                model.β .+= model.learning_rate * y_signed[i] * X_f[i, :]
                model.β₀ += model.learning_rate * y_signed[i]
                misclassified = true
            end
        end

        model.n_iter = iter
        if !misclassified
            model.converged = true
            break
        end
    end

    model.fitted = true
    return model
end

function predict(model::Perceptron, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    scores = Float64.(X) * model.β .+ model.β₀
    return [scores[i] >= 0 ? model.classes[2] : model.classes[1]
            for i in 1:size(X, 1)]
end

is_fitted(model::Perceptron) = model.fitted

"""
    OptimalSeparatingHyperplane <: ClassificationModel{Int}

Find the hyperplane that maximizes margin (hard-margin SVM).

From ESL Section 4.5.2: Solve:
    max M s.t. yᵢ(xᵢ'β + β₀) ≥ M, ||β|| = 1

Equivalent to minimizing ||β||² s.t. yᵢ(xᵢ'β + β₀) ≥ 1.
"""
mutable struct OptimalSeparatingHyperplane <: ClassificationModel{Int}
    β::Vector{Float64}
    β₀::Float64
    margin::Float64
    support_vectors::Vector{Int}
    classes::Vector{Int}
    fitted::Bool

    OptimalSeparatingHyperplane() = new(Float64[], 0.0, 0.0, Int[], Int[], false)
end

function fit!(model::OptimalSeparatingHyperplane, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    model.classes = sort(unique(y))
    length(model.classes) == 2 || throw(ArgumentError("Binary classification only"))

    X_f = Float64.(X)
    y_signed = [yi == model.classes[2] ? 1.0 : -1.0 for yi in y]

    # Solve using simple gradient descent on primal problem
    # min 0.5||β||² s.t. yᵢ(xᵢ'β + β₀) ≥ 1

    # Use soft-margin approximation with large C
    C = 1e6
    max_iter = 1000
    lr = 0.01

    β = zeros(p)
    β₀ = 0.0

    for _ in 1:max_iter
        grad_β = copy(β)
        grad_β₀ = 0.0

        for i in 1:n
            margin = y_signed[i] * (dot(X_f[i, :], β) + β₀)
            if margin < 1
                grad_β .-= C * y_signed[i] * X_f[i, :]
                grad_β₀ -= C * y_signed[i]
            end
        end

        β .-= lr * grad_β
        β₀ -= lr * grad_β₀
    end

    model.β = β
    model.β₀ = β₀
    model.margin = 1.0 / norm(β)

    # Find support vectors
    model.support_vectors = Int[]
    for i in 1:n
        margin = y_signed[i] * (dot(X_f[i, :], β) + β₀)
        if abs(margin - 1.0) < 0.1
            push!(model.support_vectors, i)
        end
    end

    model.fitted = true
    return model
end

function predict(model::OptimalSeparatingHyperplane, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    scores = Float64.(X) * model.β .+ model.β₀
    return [scores[i] >= 0 ? model.classes[2] : model.classes[1]
            for i in 1:size(X, 1)]
end

is_fitted(model::OptimalSeparatingHyperplane) = model.fitted
