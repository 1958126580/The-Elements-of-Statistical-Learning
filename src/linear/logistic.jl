# ==============================================================================
# Logistic Regression (ESL Section 4.4)
# ==============================================================================
#
# Logistic regression models class probabilities directly using linear
# functions of the features, ensuring predictions are valid probabilities.
#
# Reference: ESL Section 4.4 - Logistic Regression
# ==============================================================================

"""
    LogisticRegression <: ClassificationModel{Int}

Binary and multinomial logistic regression.

From ESL Section 4.4: The model specifies the posterior probabilities via
linear functions in x, while ensuring they sum to one and remain in [0,1]:

    log(P(G=k|X=x)/P(G=K|X=x)) = βₖ₀ + βₖ'x,  k = 1,...,K-1

Solving for probabilities:
    P(G=k|X=x) = exp(βₖ₀ + βₖ'x) / (1 + ∑ₗexp(βₗ₀ + βₗ'x))
    P(G=K|X=x) = 1 / (1 + ∑ₗexp(βₗ₀ + βₗ'x))

For binary classification (K=2):
    P(G=1|X=x) = 1 / (1 + exp(-(β₀ + β'x))) = σ(β₀ + β'x)

# Estimation
Maximum likelihood via Newton-Raphson (IRLS):
    β^{new} = (X'WX)⁻¹X'Wz
where W = diag(p̂ᵢ(1-p̂ᵢ)) and z is the working response.

# Fields
- `β::Matrix{Float64}`: Coefficient matrix (K-1 × p) for multinomial
- `β₀::Vector{Float64}`: Intercept vector
- `classes::Vector{Int}`: Class labels
- `regularization::Symbol`: None, :l1, :l2
- `λ::Float64`: Regularization strength
"""
mutable struct LogisticRegression <: ClassificationModel{Int}
    β::Matrix{Float64}
    β₀::Vector{Float64}
    classes::Vector{Int}
    regularization::Symbol
    λ::Float64
    fitted::Bool

    # Algorithm settings
    max_iter::Int
    tol::Float64

    # Diagnostics
    n_iter::Int
    converged::Bool
    log_likelihood::Float64

    n_samples::Int
    n_features::Int
    n_classes::Int

    function LogisticRegression(; regularization::Symbol=:none,
                               λ::Real=0.0, max_iter::Int=100,
                               tol::Float64=1e-6)
        regularization in (:none, :l1, :l2) ||
            throw(ArgumentError("regularization must be :none, :l1, or :l2"))
        new(Matrix{Float64}(undef, 0, 0), Float64[], Int[],
            regularization, Float64(λ), false, max_iter, tol,
            0, false, 0.0, 0, 0, 0)
    end
end

"""
    fit!(model::LogisticRegression, X::AbstractMatrix, y::AbstractVector)

Fit logistic regression using IRLS (Newton-Raphson).
"""
function fit!(model::LogisticRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_int = Int.(y)

    model.classes = sort(unique(y_int))
    K = length(model.classes)
    model.n_classes = K

    # Map classes to 0, 1, ..., K-1
    class_to_idx = Dict(c => i - 1 for (i, c) in enumerate(model.classes))
    y_encoded = [class_to_idx[yi] for yi in y_int]

    if K == 2
        _fit_binary!(model, X_f, y_encoded)
    else
        _fit_multinomial!(model, X_f, y_encoded, K)
    end

    model.fitted = true
    return model
end

"""
    _fit_binary!(model, X, y)

Fit binary logistic regression using IRLS.

# Algorithm (ESL Algorithm 4.1)
1. Initialize β = 0
2. Repeat until convergence:
   a. p̂ᵢ = σ(xᵢ'β)
   b. wᵢ = p̂ᵢ(1 - p̂ᵢ)
   c. zᵢ = xᵢ'β + (yᵢ - p̂ᵢ)/wᵢ
   d. β = (X'WX + λI)⁻¹X'Wz (with regularization)
"""
function _fit_binary!(model::LogisticRegression, X::Matrix{Float64},
                     y::Vector{Int})
    n, p = size(X)

    # Add intercept
    X_design = hcat(ones(n), X)
    p_aug = p + 1

    # Initialize
    β = zeros(p_aug)

    model.converged = false
    for iter in 1:model.max_iter
        β_old = copy(β)

        # Linear predictor
        η = X_design * β

        # Probabilities (with numerical stability)
        p_hat = sigmoid.(η)
        p_hat = clamp.(p_hat, 1e-10, 1 - 1e-10)

        # Weights
        w = p_hat .* (1 .- p_hat)

        # Working response
        z = η .+ (y .- p_hat) ./ w

        # Weighted least squares update
        W = Diagonal(w)
        XtWX = X_design' * W * X_design

        # Add regularization
        if model.regularization == :l2 && model.λ > 0
            # Don't regularize intercept
            reg = model.λ * I
            reg[1, 1] = 0
            XtWX += reg
        end

        XtWz = X_design' * W * z

        try
            β = cholesky(Hermitian(XtWX)) \ XtWz
        catch
            β = XtWX \ XtWz  # Fall back if not positive definite
        end

        # Check convergence
        if norm(β - β_old) < model.tol
            model.converged = true
            model.n_iter = iter
            break
        end

        model.n_iter = iter
    end

    # Store coefficients
    model.β₀ = [β[1]]
    model.β = reshape(β[2:end], 1, :)

    # Compute log-likelihood
    η = X_design * vcat(model.β₀, vec(model.β))
    p_hat = sigmoid.(η)
    model.log_likelihood = sum(y .* log.(p_hat .+ 1e-10) .+
                               (1 .- y) .* log.(1 .- p_hat .+ 1e-10))
end

"""
    _fit_multinomial!(model, X, y, K)

Fit multinomial logistic regression.
"""
function _fit_multinomial!(model::LogisticRegression, X::Matrix{Float64},
                          y::Vector{Int}, K::Int)
    n, p = size(X)

    # Add intercept
    X_design = hcat(ones(n), X)
    p_aug = p + 1

    # Initialize coefficients for K-1 classes
    β = zeros(p_aug, K - 1)

    model.converged = false
    for iter in 1:model.max_iter
        β_old = copy(β)

        # Compute probabilities for all classes
        # η[k] = X * β[:,k] for k = 1,...,K-1
        # P(k) = exp(η[k]) / (1 + sum(exp(η)))

        P = zeros(n, K)
        for k in 1:(K-1)
            P[:, k] = exp.(X_design * β[:, k])
        end
        P[:, K] .= 1.0
        P ./= sum(P, dims=2)
        P = clamp.(P, 1e-10, 1 - 1e-10)

        # Update each β[:,k] separately (block coordinate)
        for k in 1:(K-1)
            y_k = Float64.(y .== k)
            p_k = P[:, k]

            w = p_k .* (1 .- p_k)
            z = X_design * β[:, k] .+ (y_k .- p_k) ./ (w .+ 1e-10)

            W = Diagonal(w)
            XtWX = X_design' * W * X_design

            if model.regularization == :l2 && model.λ > 0
                reg = model.λ * I
                reg[1, 1] = 0
                XtWX += reg
            end

            XtWz = X_design' * W * z
            β[:, k] = safe_inverse(XtWX) * XtWz
        end

        if norm(β - β_old) < model.tol
            model.converged = true
            model.n_iter = iter
            break
        end

        model.n_iter = iter
    end

    model.β₀ = β[1, :]
    model.β = β[2:end, :]'  # (K-1) × p
end

function predict(model::LogisticRegression, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    proba = predict_proba(model, X)
    return [model.classes[argmax(proba[i, :])] for i in 1:size(X, 1)]
end

function predict_proba(model::LogisticRegression, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    n = size(X, 1)
    X_f = Float64.(X)
    K = model.n_classes

    if K == 2
        η = X_f * vec(model.β) .+ model.β₀[1]
        p1 = sigmoid.(η)
        return hcat(1 .- p1, p1)
    else
        P = zeros(n, K)
        for k in 1:(K-1)
            P[:, k] = exp.(X_f * model.β[k, :] .+ model.β₀[k])
        end
        P[:, K] .= 1.0
        P ./= sum(P, dims=2)
        return P
    end
end

"""
    predict_log_odds(model::LogisticRegression, X::AbstractMatrix)

Return log-odds (linear predictor) for binary logistic regression.
"""
function predict_log_odds(model::LogisticRegression, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    model.n_classes == 2 || throw(ArgumentError("log_odds only for binary"))
    return Float64.(X) * vec(model.β) .+ model.β₀[1]
end

# ==============================================================================
# L1-Regularized (LASSO) Logistic Regression
# ==============================================================================

"""
    LassoLogistic <: ClassificationModel{Int}

L1-regularized logistic regression using coordinate descent.

Minimizes:
    -1/n ∑[yᵢlog(pᵢ) + (1-yᵢ)log(1-pᵢ)] + λ∑|βⱼ|
"""
mutable struct LassoLogistic <: ClassificationModel{Int}
    λ::Float64
    β::Vector{Float64}
    β₀::Float64
    classes::Vector{Int}
    active_set::Vector{Int}
    fitted::Bool
    max_iter::Int
    tol::Float64
    n_iter::Int
    converged::Bool

    function LassoLogistic(; λ::Real=0.1, max_iter::Int=100, tol::Float64=1e-6)
        new(Float64(λ), Float64[], 0.0, Int[], Int[], false,
            max_iter, tol, 0, false)
    end
end

function fit!(model::LassoLogistic, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    X_f = Float64.(X)
    y_int = Int.(y)

    model.classes = sort(unique(y_int))
    length(model.classes) == 2 || throw(ArgumentError("Binary classification only"))

    # Map to 0/1
    y_binary = Float64.(y_int .== model.classes[2])

    # Initialize
    β = zeros(p)
    β₀ = log(mean(y_binary) / (1 - mean(y_binary)))

    model.converged = false
    for iter in 1:model.max_iter
        β_old = copy(β)
        β₀_old = β₀

        # Linear predictor
        η = X_f * β .+ β₀
        p_hat = sigmoid.(η)
        p_hat = clamp.(p_hat, 1e-10, 1 - 1e-10)

        # Update intercept (no penalty)
        r = y_binary .- p_hat
        β₀ += sum(r) / n

        # Coordinate descent for coefficients
        for j in 1:p
            # Partial residual
            r_j = y_binary .- sigmoid.(X_f * β .- X_f[:, j] * β[j] .+ β₀)

            # Gradient and Hessian
            g = dot(X_f[:, j], r_j) / n
            h = mean(p_hat .* (1 .- p_hat) .* X_f[:, j].^2)

            # Soft threshold update
            β[j] = soft_threshold(β[j] + g / max(h, 1e-10), model.λ / max(h, 1e-10))
        end

        if norm(vcat(β, β₀) - vcat(β_old, β₀_old)) < model.tol
            model.converged = true
            model.n_iter = iter
            break
        end

        model.n_iter = iter
    end

    model.β = β
    model.β₀ = β₀
    model.active_set = findall(!=(0), β)
    model.fitted = true
    return model
end

function predict(model::LassoLogistic, X::AbstractMatrix{<:Real})
    proba = predict_proba(model, X)
    return [model.classes[argmax(proba[i, :])] for i in 1:size(X, 1)]
end

function predict_proba(model::LassoLogistic, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    η = Float64.(X) * model.β .+ model.β₀
    p1 = sigmoid.(η)
    return hcat(1 .- p1, p1)
end

# Accessor functions
coef(model::LogisticRegression) = model.β
coef(model::LassoLogistic) = model.β
intercept(model::LogisticRegression) = model.β₀
intercept(model::LassoLogistic) = model.β₀
is_fitted(model::LogisticRegression) = model.fitted
is_fitted(model::LassoLogistic) = model.fitted
n_classes(model::LogisticRegression) = model.n_classes
n_classes(model::LassoLogistic) = 2

function Base.show(io::IO, model::LogisticRegression)
    if model.fitted
        print(io, "LogisticRegression(K=$(model.n_classes))")
    else
        print(io, "LogisticRegression(not fitted)")
    end
end
