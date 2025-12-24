# ==============================================================================
# Feedforward Neural Networks (ESL Chapter 11)
# ==============================================================================
#
# Multi-layer perceptron (MLP) neural networks with backpropagation.
#
# Reference: ESL Chapter 11 - Neural Networks
# ==============================================================================

"""
    AbstractActivation

Abstract type for activation functions.
"""
abstract type AbstractActivation end

"""
    SigmoidActivation <: AbstractActivation

Sigmoid (logistic) activation: σ(x) = 1 / (1 + exp(-x))

From ESL Section 11.3: The classic "squashing" function that maps
ℝ to (0, 1). Smooth and differentiable everywhere.

# Properties
- Output range: (0, 1)
- Saturates for large |x| (vanishing gradients)
- Used traditionally for hidden layers
"""
struct SigmoidActivation <: AbstractActivation end

function (::SigmoidActivation)(x::Real)
    return 1.0 / (1.0 + exp(-x))
end

function (act::SigmoidActivation)(x::AbstractArray)
    return 1.0 ./ (1.0 .+ exp.(-x))
end

function derivative(::SigmoidActivation, z::Real)
    σ = 1.0 / (1.0 + exp(-z))
    return σ * (1.0 - σ)
end

function derivative(act::SigmoidActivation, z::AbstractArray)
    σ = act(z)
    return σ .* (1.0 .- σ)
end

"""
    TanhActivation <: AbstractActivation

Hyperbolic tangent: tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))

# Properties
- Output range: (-1, 1)
- Zero-centered (unlike sigmoid)
- Stronger gradients than sigmoid
"""
struct TanhActivation <: AbstractActivation end

function (::TanhActivation)(x::Real)
    return tanh(x)
end

function (::TanhActivation)(x::AbstractArray)
    return tanh.(x)
end

function derivative(::TanhActivation, z::Real)
    return 1.0 - tanh(z)^2
end

function derivative(::TanhActivation, z::AbstractArray)
    return 1.0 .- tanh.(z).^2
end

"""
    ReLUActivation <: AbstractActivation

Rectified Linear Unit: ReLU(x) = max(0, x)

# Properties
- Computationally efficient
- Non-saturating for positive values
- Sparse activation (helps with overfitting)
- Can cause "dead neurons" if input always negative
"""
struct ReLUActivation <: AbstractActivation end

function (::ReLUActivation)(x::Real)
    return max(0.0, x)
end

function (::ReLUActivation)(x::AbstractArray)
    return max.(0.0, x)
end

function derivative(::ReLUActivation, z::Real)
    return z > 0 ? 1.0 : 0.0
end

function derivative(::ReLUActivation, z::AbstractArray)
    return Float64.(z .> 0)
end

"""
    LeakyReLUActivation <: AbstractActivation

Leaky ReLU: f(x) = x if x > 0, else αx

Addresses "dead neuron" problem of ReLU.
"""
struct LeakyReLUActivation <: AbstractActivation
    α::Float64

    LeakyReLUActivation(α::Float64=0.01) = new(α)
end

function (act::LeakyReLUActivation)(x::Real)
    return x > 0 ? x : act.α * x
end

function (act::LeakyReLUActivation)(x::AbstractArray)
    return [xi > 0 ? xi : act.α * xi for xi in x]
end

function derivative(act::LeakyReLUActivation, z::Real)
    return z > 0 ? 1.0 : act.α
end

function derivative(act::LeakyReLUActivation, z::AbstractArray)
    return [zi > 0 ? 1.0 : act.α for zi in z]
end

"""
    LinearActivation <: AbstractActivation

Identity activation: f(x) = x

Used for regression output layers.
"""
struct LinearActivation <: AbstractActivation end

function (::LinearActivation)(x)
    return x
end

function derivative(::LinearActivation, z)
    return ones(size(z))
end

"""
    SoftmaxActivation <: AbstractActivation

Softmax activation for multi-class classification.

softmax(x)ᵢ = exp(xᵢ) / ∑ⱼ exp(xⱼ)
"""
struct SoftmaxActivation <: AbstractActivation end

function (::SoftmaxActivation)(x::AbstractVector)
    x_shifted = x .- maximum(x)  # Numerical stability
    exp_x = exp.(x_shifted)
    return exp_x ./ sum(exp_x)
end

function (::SoftmaxActivation)(x::AbstractMatrix)
    # Apply softmax to each row
    result = similar(x)
    for i in 1:size(x, 1)
        result[i, :] = SoftmaxActivation()(x[i, :])
    end
    return result
end

# ==============================================================================
# Neural Network Layer
# ==============================================================================

"""
    DenseLayer

Fully connected (dense) layer.

# Fields
- `W`: Weight matrix (n_out × n_in)
- `b`: Bias vector (n_out)
- `activation`: Activation function
- `z`: Pre-activation values (for backprop)
- `a`: Post-activation values (for backprop)
"""
mutable struct DenseLayer
    W::Matrix{Float64}
    b::Vector{Float64}
    activation::AbstractActivation
    z::Matrix{Float64}  # Pre-activation
    a::Matrix{Float64}  # Post-activation
    dW::Matrix{Float64}  # Weight gradients
    db::Vector{Float64}  # Bias gradients

    function DenseLayer(n_in::Int, n_out::Int,
                       activation::AbstractActivation=SigmoidActivation();
                       rng::AbstractRNG=Random.GLOBAL_RNG)
        # Xavier/Glorot initialization
        scale = sqrt(2.0 / (n_in + n_out))
        W = randn(rng, n_out, n_in) * scale
        b = zeros(n_out)
        new(W, b, activation, zeros(0, 0), zeros(0, 0),
            zeros(n_out, n_in), zeros(n_out))
    end
end

function forward!(layer::DenseLayer, X::Matrix{Float64})
    # X: batch_size × n_in
    # z = X * W' + b'
    layer.z = X * layer.W' .+ layer.b'
    layer.a = layer.activation(layer.z)
    return layer.a
end

function backward!(layer::DenseLayer, δ_next::Matrix{Float64},
                  a_prev::Matrix{Float64})
    # δ_next: batch_size × n_out (gradient from next layer)
    # a_prev: batch_size × n_in (activation from previous layer)

    batch_size = size(a_prev, 1)

    # Element-wise gradient through activation
    if isa(layer.activation, SoftmaxActivation)
        # Softmax + cross-entropy: δ = output - target (handled externally)
        δ = δ_next
    else
        δ = δ_next .* derivative(layer.activation, layer.z)
    end

    # Gradients
    layer.dW = δ' * a_prev ./ batch_size
    layer.db = vec(mean(δ, dims=1))

    # Gradient to pass to previous layer
    return δ * layer.W
end

# ==============================================================================
# Neural Network Model
# ==============================================================================

"""
    NeuralNetwork <: SupervisedModel

Feedforward neural network (Multi-Layer Perceptron).

From ESL Section 11.3: A neural network consists of layers of neurons,
where each neuron computes:
    zₖ = σ(αₖ₀ + ∑ⱼ αₖⱼ xⱼ)

The network is trained by minimizing a loss function using backpropagation
and gradient descent.

# Fields
- `layers`: Vector of DenseLayer
- `loss_fn`: Loss function (:mse, :cross_entropy)
- `task`: :regression or :classification
"""
mutable struct NeuralNetwork <: SupervisedModel
    layers::Vector{DenseLayer}
    loss_fn::Symbol
    task::Symbol
    fitted::Bool
    training_loss::Vector{Float64}
    classes::Union{Nothing, Vector}

    function NeuralNetwork(layer_sizes::Vector{Int};
                          activations::Vector{<:AbstractActivation}=AbstractActivation[],
                          task::Symbol=:regression,
                          rng::AbstractRNG=Random.GLOBAL_RNG)
        n_layers = length(layer_sizes) - 1
        layers = DenseLayer[]

        # Default activations
        if isempty(activations)
            if task == :regression
                activations = [ReLUActivation() for _ in 1:n_layers-1]
                push!(activations, LinearActivation())
            else
                activations = [ReLUActivation() for _ in 1:n_layers-1]
                push!(activations, SoftmaxActivation())
            end
        end

        length(activations) == n_layers ||
            throw(ArgumentError("Number of activations must match number of layers"))

        for i in 1:n_layers
            push!(layers, DenseLayer(layer_sizes[i], layer_sizes[i+1],
                                     activations[i]; rng=rng))
        end

        loss_fn = task == :regression ? :mse : :cross_entropy
        new(layers, loss_fn, task, false, Float64[], nothing)
    end
end

"""
    forward(model::NeuralNetwork, X::Matrix{Float64})

Forward pass through the network.
"""
function forward(model::NeuralNetwork, X::Matrix{Float64})
    a = X
    for layer in model.layers
        a = forward!(layer, a)
    end
    return a
end

"""
    backward!(model::NeuralNetwork, X::Matrix{Float64}, y::Matrix{Float64})

Backpropagation: compute gradients for all layers.
"""
function backward!(model::NeuralNetwork, X::Matrix{Float64}, y::Matrix{Float64})
    # Output layer gradient
    output = forward(model, X)

    if model.loss_fn == :cross_entropy
        # Cross-entropy with softmax: δ = ŷ - y
        δ = output .- y
    else
        # MSE: δ = 2(ŷ - y) * σ'(z) (but we scale by 2 in loss)
        δ = (output .- y) .* derivative(model.layers[end].activation,
                                         model.layers[end].z)
    end

    # Backward through layers
    for i in length(model.layers):-1:1
        if i == 1
            a_prev = X
        else
            a_prev = model.layers[i-1].a
        end
        δ = backward!(model.layers[i], δ, a_prev)
    end
end

"""
    compute_loss(model::NeuralNetwork, output::Matrix{Float64}, y::Matrix{Float64})

Compute loss value.
"""
function compute_loss(model::NeuralNetwork, output::Matrix{Float64},
                     y::Matrix{Float64})
    if model.loss_fn == :mse
        return mean((output .- y).^2)
    else  # Cross-entropy
        ε = 1e-10
        return -mean(sum(y .* log.(output .+ ε), dims=2))
    end
end

"""
    fit!(model::NeuralNetwork, X::AbstractMatrix, y::AbstractVector;
        epochs=100, learning_rate=0.01, batch_size=32, verbose=false)

Train the neural network using mini-batch gradient descent.

From ESL Section 11.4: Training uses backpropagation to compute gradients
and updates weights using:
    θ ← θ - η∇L(θ)
"""
function fit!(model::NeuralNetwork, X::AbstractMatrix{<:Real},
             y::AbstractVector; epochs::Int=100, learning_rate::Float64=0.01,
             batch_size::Int=32, verbose::Bool=false,
             momentum::Float64=0.0, weight_decay::Float64=0.0,
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Format target
    if model.task == :classification
        model.classes = sort(unique(y))
        n_classes = length(model.classes)
        # One-hot encode
        y_mat = zeros(n, n_classes)
        for (i, yi) in enumerate(y)
            class_idx = findfirst(model.classes .== yi)
            y_mat[i, class_idx] = 1.0
        end
    else
        y_mat = reshape(Float64.(y), n, 1)
    end

    model.training_loss = Float64[]

    # Initialize momentum
    velocity = [[zeros(size(layer.W)), zeros(size(layer.b))]
                for layer in model.layers]

    for epoch in 1:epochs
        # Shuffle data
        perm = randperm(rng, n)
        epoch_loss = 0.0
        n_batches = 0

        for batch_start in 1:batch_size:n
            batch_end = min(batch_start + batch_size - 1, n)
            batch_idx = perm[batch_start:batch_end]

            X_batch = X_f[batch_idx, :]
            y_batch = y_mat[batch_idx, :]

            # Forward and backward
            output = forward(model, X_batch)
            epoch_loss += compute_loss(model, output, y_batch)
            n_batches += 1

            backward!(model, X_batch, y_batch)

            # Update weights
            for (i, layer) in enumerate(model.layers)
                # Weight decay (L2 regularization)
                layer.dW .+= weight_decay .* layer.W

                # Momentum update
                velocity[i][1] = momentum .* velocity[i][1] .- learning_rate .* layer.dW
                velocity[i][2] = momentum .* velocity[i][2] .- learning_rate .* layer.db

                layer.W .+= velocity[i][1]
                layer.b .+= velocity[i][2]
            end
        end

        push!(model.training_loss, epoch_loss / n_batches)

        if verbose && epoch % 10 == 0
            println("Epoch $epoch: loss = $(round(model.training_loss[end], digits=6))")
        end
    end

    model.fitted = true
    return model
end

function fit!(model::NeuralNetwork, X::AbstractMatrix{<:Real},
             y::AbstractMatrix{<:Real}; kwargs...)
    # For pre-formatted matrix targets
    return fit!(model, X, vec(y[:, 1]); kwargs...)
end

function predict(model::NeuralNetwork, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    output = forward(model, X_f)

    if model.task == :classification
        # Return class labels
        class_idx = [argmax(output[i, :]) for i in 1:size(output, 1)]
        return [model.classes[idx] for idx in class_idx]
    else
        return vec(output)
    end
end

function predict_proba(model::NeuralNetwork, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    model.task == :classification ||
        throw(ArgumentError("predict_proba only for classification"))

    X_f = Float64.(X_new)
    return forward(model, X_f)
end

# ==============================================================================
# Regularization Techniques
# ==============================================================================

"""
    apply_dropout!(layer::DenseLayer, rate::Float64; rng)

Apply dropout regularization during training.

From ESL Section 11.5.1: Dropout randomly sets neurons to zero during
training, preventing co-adaptation and reducing overfitting.
"""
function apply_dropout!(layer::DenseLayer, rate::Float64;
                       rng::AbstractRNG=Random.GLOBAL_RNG)
    mask = rand(rng, size(layer.a)...) .> rate
    layer.a .*= mask ./ (1.0 - rate)  # Inverted dropout
end

"""
    apply_batch_norm!(X::Matrix{Float64}; γ=1.0, β=0.0)

Apply batch normalization.

Normalizes activations to zero mean and unit variance, then scales and shifts.
"""
function apply_batch_norm!(X::Matrix{Float64}; γ::Float64=1.0, β::Float64=0.0,
                          ε::Float64=1e-8)
    μ = mean(X, dims=1)
    σ² = var(X, dims=1)
    X_norm = (X .- μ) ./ sqrt.(σ² .+ ε)
    return γ .* X_norm .+ β
end

# ==============================================================================
# Convenience Constructors
# ==============================================================================

"""
    mlp_regressor(n_features; hidden_layers=[64, 32], kwargs...)

Create MLP for regression.
"""
function mlp_regressor(n_features::Int; hidden_layers::Vector{Int}=[64, 32],
                      activation::AbstractActivation=ReLUActivation(),
                      rng::AbstractRNG=Random.GLOBAL_RNG)
    layer_sizes = [n_features; hidden_layers; 1]
    activations = [fill(activation, length(hidden_layers)); LinearActivation()]
    return NeuralNetwork(layer_sizes; activations=activations, task=:regression, rng=rng)
end

"""
    mlp_classifier(n_features, n_classes; hidden_layers=[64, 32], kwargs...)

Create MLP for classification.
"""
function mlp_classifier(n_features::Int, n_classes::Int;
                       hidden_layers::Vector{Int}=[64, 32],
                       activation::AbstractActivation=ReLUActivation(),
                       rng::AbstractRNG=Random.GLOBAL_RNG)
    layer_sizes = [n_features; hidden_layers; n_classes]
    activations = [fill(activation, length(hidden_layers)); SoftmaxActivation()]
    return NeuralNetwork(layer_sizes; activations=activations,
                        task=:classification, rng=rng)
end

is_fitted(model::NeuralNetwork) = model.fitted

function Base.show(io::IO, model::NeuralNetwork)
    layer_sizes = [size(model.layers[1].W, 2)]
    for layer in model.layers
        push!(layer_sizes, size(layer.W, 1))
    end
    if model.fitted
        print(io, "NeuralNetwork($(join(layer_sizes, "→")), $(model.task), fitted)")
    else
        print(io, "NeuralNetwork($(join(layer_sizes, "→")), $(model.task))")
    end
end

export AbstractActivation, SigmoidActivation, TanhActivation
export ReLUActivation, LeakyReLUActivation, LinearActivation, SoftmaxActivation
export DenseLayer, NeuralNetwork
export forward, backward!, compute_loss
export apply_dropout!, apply_batch_norm!
export mlp_regressor, mlp_classifier
