# ==============================================================================
# One-Class SVM and Anomaly Detection (ESL Section 12.3.7)
# ==============================================================================
#
# One-class SVM for novelty/anomaly detection.
#
# Reference: ESL Section 14.2.4 - One-Class Classification
# ==============================================================================

"""
    OneClassSVM <: UnsupervisedModel

One-Class SVM (Schölkopf et al., 2001).

Learns a decision boundary that encompasses "normal" data points.
New points outside this boundary are considered anomalies.

# Algorithm
Finds a hyperplane in feature space that:
1. Separates data from the origin with maximum margin
2. Allows a fraction ν of points to be outliers

# Optimization Problem
    minimize    ½||w||² - ρ + (1/νn) ∑ᵢ ξᵢ
    subject to  ⟨w, φ(xᵢ)⟩ ≥ ρ - ξᵢ,  ξᵢ ≥ 0

# Fields
- `ν`: Expected fraction of outliers (and support vectors)
- `kernel`: Kernel function
"""
mutable struct OneClassSVM
    ν::Float64
    kernel::AbstractSVMKernel
    tol::Float64
    max_iter::Int

    support_vectors::Matrix{Float64}
    dual_coef::Vector{Float64}
    ρ::Float64  # Offset
    n_support::Int

    X_train::Matrix{Float64}
    fitted::Bool

    function OneClassSVM(; ν::Float64=0.1, kernel::AbstractSVMKernel=RBFKernel(),
                        tol::Float64=1e-3, max_iter::Int=10000)
        0 < ν <= 1 || throw(ArgumentError("ν must be in (0, 1]"))
        new(ν, kernel, tol, max_iter,
            zeros(0, 0), Float64[], 0.0, 0,
            zeros(0, 0), false)
    end
end

"""
    fit!(model::OneClassSVM, X::AbstractMatrix)

Fit one-class SVM (unsupervised).
"""
function fit!(model::OneClassSVM, X::AbstractMatrix{<:Real})
    n, p = size(X)
    model.X_train = Float64.(X)

    # Compute kernel matrix
    K = compute_kernel_matrix(model.kernel, model.X_train)

    # Solve QP: maximize ∑ᵢαᵢK(xᵢ,xᵢ) - ½∑ᵢⱼαᵢαⱼK(xᵢ,xⱼ)
    # subject to 0 ≤ αᵢ ≤ 1/(νn), ∑αᵢ = 1

    α = _solve_one_class_svm(K, model.ν, model.tol, model.max_iter)

    # Compute ρ
    ρ = _compute_rho(K, α, n, model.ν)

    # Extract support vectors
    sv_idx = findall(α .> 1e-8)
    model.support_vectors = model.X_train[sv_idx, :]
    model.dual_coef = α[sv_idx]
    model.ρ = ρ
    model.n_support = length(sv_idx)

    model.fitted = true
    return model
end

function _solve_one_class_svm(K::Matrix{Float64}, ν::Float64,
                              tol::Float64, max_iter::Int)
    n = size(K, 1)
    upper_bound = 1.0 / (ν * n)

    # Initialize uniformly
    α = fill(1.0 / n, n)

    for iter in 1:max_iter
        num_changed = 0

        for i in 1:n
            # Gradient
            grad_i = sum(α[j] * K[i, j] for j in 1:n)

            # Find j with different gradient
            j = rand(setdiff(1:n, [i]))
            grad_j = sum(α[k] * K[j, k] for k in 1:n)

            # Optimize αᵢ, αⱼ
            diff = grad_i - grad_j
            η = K[i, i] + K[j, j] - 2 * K[i, j]

            if η < 1e-10
                continue
            end

            # Compute optimal step
            δ = diff / η

            # Bounds to maintain ∑α = 1 and 0 ≤ α ≤ upper_bound
            if δ > 0
                max_δ = min(upper_bound - α[i], α[j])
            else
                max_δ = min(α[i], upper_bound - α[j])
            end

            δ = sign(δ) * min(abs(δ), abs(max_δ))

            if abs(δ) > tol
                α[i] += δ
                α[j] -= δ
                num_changed += 1
            end
        end

        if num_changed == 0
            break
        end
    end

    return α
end

function _compute_rho(K::Matrix{Float64}, α::Vector{Float64},
                     n::Int, ν::Float64)
    upper_bound = 1.0 / (ν * n)
    ρ_values = Float64[]

    for i in 1:n
        if 1e-8 < α[i] < upper_bound - 1e-8
            ρ_i = sum(α[j] * K[i, j] for j in 1:n)
            push!(ρ_values, ρ_i)
        end
    end

    if isempty(ρ_values)
        # Use all support vectors
        for i in 1:n
            if α[i] > 1e-8
                ρ_i = sum(α[j] * K[i, j] for j in 1:n)
                push!(ρ_values, ρ_i)
            end
        end
    end

    return isempty(ρ_values) ? 0.0 : median(ρ_values)
end

"""
    predict(model::OneClassSVM, X_new::AbstractMatrix)

Predict if points are inliers (+1) or outliers (-1).
"""
function predict(model::OneClassSVM, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    scores = decision_function(model, X_new)
    return [s >= 0 ? 1 : -1 for s in scores]
end

"""
    decision_function(model::OneClassSVM, X_new::AbstractMatrix)

Compute signed distance to the decision boundary.

Positive values indicate inliers, negative indicate outliers.
"""
function decision_function(model::OneClassSVM, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    scores = zeros(m)

    for i in 1:m
        for j in 1:model.n_support
            k_val = model.kernel(X_f[i, :], model.support_vectors[j, :])
            scores[i] += model.dual_coef[j] * k_val
        end
        scores[i] -= model.ρ
    end

    return scores
end

"""
    score_samples(model::OneClassSVM, X::AbstractMatrix)

Compute anomaly scores (lower = more anomalous).
"""
function score_samples(model::OneClassSVM, X::AbstractMatrix{<:Real})
    return decision_function(model, X)
end

"""
    SVDD

Support Vector Data Description (Tax & Duin, 2004).

Finds the smallest hypersphere in feature space that contains
most of the data.

# Optimization Problem
    minimize    R² + C ∑ᵢ ξᵢ
    subject to  ||φ(xᵢ) - c||² ≤ R² + ξᵢ,  ξᵢ ≥ 0

where c is the center and R is the radius of the hypersphere.
"""
mutable struct SVDD
    C::Float64
    kernel::AbstractSVMKernel
    tol::Float64
    max_iter::Int

    support_vectors::Matrix{Float64}
    dual_coef::Vector{Float64}
    R_squared::Float64
    n_support::Int

    X_train::Matrix{Float64}
    fitted::Bool

    function SVDD(; C::Float64=0.1, kernel::AbstractSVMKernel=RBFKernel(),
                 tol::Float64=1e-3, max_iter::Int=10000)
        C > 0 || throw(ArgumentError("C must be positive"))
        new(C, kernel, tol, max_iter,
            zeros(0, 0), Float64[], 0.0, 0,
            zeros(0, 0), false)
    end
end

function fit!(model::SVDD, X::AbstractMatrix{<:Real})
    n, p = size(X)
    model.X_train = Float64.(X)

    K = compute_kernel_matrix(model.kernel, model.X_train)

    # Solve dual: maximize ∑ᵢαᵢK(xᵢ,xᵢ) - ∑ᵢⱼαᵢαⱼK(xᵢ,xⱼ)
    # subject to 0 ≤ αᵢ ≤ C, ∑αᵢ = 1

    α = _solve_svdd(K, model.C, model.tol, model.max_iter)

    # Compute R²
    # R² = K(xₛ,xₛ) - 2∑ⱼαⱼK(xₛ,xⱼ) + ∑ᵢⱼαᵢαⱼK(xᵢ,xⱼ)
    # where xₛ is a support vector on the boundary

    sv_idx = findall(α .> 1e-8)
    model.support_vectors = model.X_train[sv_idx, :]
    model.dual_coef = α[sv_idx]
    model.n_support = length(sv_idx)

    # Find R² using a boundary support vector
    boundary_idx = findfirst(i -> 1e-8 < α[i] < model.C - 1e-8, 1:n)
    if boundary_idx === nothing
        boundary_idx = sv_idx[1]
    end

    sum_αK = sum(α[j] * K[boundary_idx, j] for j in 1:n)
    sum_ααK = sum(α[i] * α[j] * K[i, j] for i in 1:n, j in 1:n)

    model.R_squared = K[boundary_idx, boundary_idx] - 2 * sum_αK + sum_ααK

    model.fitted = true
    return model
end

function _solve_svdd(K::Matrix{Float64}, C::Float64, tol::Float64, max_iter::Int)
    n = size(K, 1)

    # Initialize
    α = fill(1.0 / n, n)

    for iter in 1:max_iter
        num_changed = 0

        for i in 1:n
            # Gradient: K(xᵢ,xᵢ) - 2∑ⱼαⱼK(xᵢ,xⱼ)
            grad_i = K[i, i] - 2 * sum(α[j] * K[i, j] for j in 1:n)

            j = rand(setdiff(1:n, [i]))
            grad_j = K[j, j] - 2 * sum(α[k] * K[j, k] for k in 1:n)

            # Optimize
            η = K[i, i] + K[j, j] - 2 * K[i, j]
            if η < 1e-10
                continue
            end

            δ = (grad_i - grad_j) / (2 * η)

            # Bounds
            max_δ = min(C - α[i], α[j])
            min_δ = max(-α[i], α[j] - C)

            δ = clamp(δ, min_δ, max_δ)

            if abs(δ) > tol
                α[i] += δ
                α[j] -= δ
                num_changed += 1
            end
        end

        if num_changed == 0
            break
        end
    end

    return α
end

function predict(model::SVDD, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    scores = decision_function(model, X_new)
    return [s <= 0 ? 1 : -1 for s in scores]
end

function decision_function(model::SVDD, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    # Distance to center: d² = K(x,x) - 2∑ⱼαⱼK(x,xⱼ) + ∑ᵢⱼαᵢαⱼK(xᵢ,xⱼ)
    sum_ααK = sum(model.dual_coef[i] * model.dual_coef[j] *
                  model.kernel(model.support_vectors[i, :], model.support_vectors[j, :])
                  for i in 1:model.n_support, j in 1:model.n_support)

    scores = zeros(m)

    for i in 1:m
        k_xx = model.kernel(X_f[i, :], X_f[i, :])
        sum_αK = sum(model.dual_coef[j] * model.kernel(X_f[i, :], model.support_vectors[j, :])
                     for j in 1:model.n_support)

        d_squared = k_xx - 2 * sum_αK + sum_ααK
        scores[i] = d_squared - model.R_squared  # Positive = outside
    end

    return scores
end

"""
    IsolationForest

Isolation Forest for anomaly detection.

Uses random trees to isolate anomalies. Anomalies are isolated
in fewer splits on average.
"""
mutable struct IsolationForest
    n_estimators::Int
    max_samples::Int
    contamination::Float64
    trees::Vector{Any}
    threshold::Float64
    fitted::Bool

    function IsolationForest(; n_estimators::Int=100, max_samples::Int=256,
                            contamination::Float64=0.1)
        new(n_estimators, max_samples, contamination, Any[], 0.0, false)
    end
end

mutable struct IsolationTreeNode
    feature::Int
    threshold::Float64
    left::Union{IsolationTreeNode, Nothing}
    right::Union{IsolationTreeNode, Nothing}
    size::Int
    is_external::Bool

    IsolationTreeNode() = new(0, 0.0, nothing, nothing, 0, true)
end

function fit!(model::IsolationForest, X::AbstractMatrix{<:Real})
    n, p = size(X)
    X_f = Float64.(X)

    sample_size = min(model.max_samples, n)
    height_limit = ceil(Int, log2(sample_size))

    model.trees = Any[]

    for t in 1:model.n_estimators
        # Sample data
        idx = randperm(n)[1:sample_size]
        X_sample = X_f[idx, :]

        # Build tree
        tree = _build_isolation_tree(X_sample, 0, height_limit)
        push!(model.trees, tree)
    end

    # Set threshold based on contamination
    scores = anomaly_score(model, X_f)
    model.threshold = quantile(scores, 1 - model.contamination)

    model.fitted = true
    return model
end

function _build_isolation_tree(X::Matrix{Float64}, depth::Int, height_limit::Int)
    n, p = size(X)
    node = IsolationTreeNode()
    node.size = n

    if depth >= height_limit || n <= 1
        node.is_external = true
        return node
    end

    # Random feature and split
    feature = rand(1:p)
    min_val = minimum(X[:, feature])
    max_val = maximum(X[:, feature])

    if min_val >= max_val
        node.is_external = true
        return node
    end

    node.is_external = false
    node.feature = feature
    node.threshold = rand() * (max_val - min_val) + min_val

    left_mask = X[:, feature] .< node.threshold
    right_mask = .!left_mask

    if sum(left_mask) == 0 || sum(right_mask) == 0
        node.is_external = true
        return node
    end

    node.left = _build_isolation_tree(X[left_mask, :], depth + 1, height_limit)
    node.right = _build_isolation_tree(X[right_mask, :], depth + 1, height_limit)

    return node
end

function _path_length(node::IsolationTreeNode, x::AbstractVector, depth::Int)
    if node.is_external
        return depth + _average_path_length(node.size)
    end

    if x[node.feature] < node.threshold
        return _path_length(node.left, x, depth + 1)
    else
        return _path_length(node.right, x, depth + 1)
    end
end

function _average_path_length(n::Int)
    if n <= 1
        return 0.0
    end
    return 2 * (log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
end

function anomaly_score(model::IsolationForest, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X, 1)
    X_f = Float64.(X)

    scores = zeros(m)

    for i in 1:m
        avg_path = mean(_path_length(tree, X_f[i, :], 0) for tree in model.trees)
        c_n = _average_path_length(model.max_samples)
        scores[i] = 2^(-avg_path / c_n)
    end

    return scores
end

function predict(model::IsolationForest, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    scores = anomaly_score(model, X_new)
    return [s >= model.threshold ? -1 : 1 for s in scores]
end

is_fitted(model::OneClassSVM) = model.fitted
is_fitted(model::SVDD) = model.fitted
is_fitted(model::IsolationForest) = model.fitted

export OneClassSVM, SVDD, IsolationForest
export decision_function, score_samples, anomaly_score
