# ==============================================================================
# Utility Functions
# ==============================================================================
#
# This file provides common utility functions used throughout the package,
# including matrix operations, numerical helpers, and data manipulation tools.
#
# These utilities support the implementation of various statistical learning
# algorithms from ESL while maintaining numerical stability and efficiency.
# ==============================================================================

"""
    safe_log(x::Real; ε=1e-15)

Compute log(x) with protection against numerical underflow.
Returns log(max(x, ε)) to avoid -Inf or NaN.

This is essential for numerical stability in likelihood calculations,
particularly in logistic regression (ESL Section 4.4) and boosting
algorithms (ESL Chapter 10).

# Arguments
- `x`: Value to take logarithm of
- `ε`: Small positive constant to prevent log(0)

# Returns
- `log(max(x, ε))`
"""
safe_log(x::Real; ε=1e-15) = log(max(x, ε))

"""
    safe_div(a::Real, b::Real; ε=1e-15)

Compute a/b with protection against division by zero.
Returns a / max(abs(b), ε) * sign(b).

# Arguments
- `a`: Numerator
- `b`: Denominator
- `ε`: Small positive constant to prevent division by zero

# Returns
- Safe division result
"""
function safe_div(a::Real, b::Real; ε=1e-15)
    abs_b = abs(b)
    if abs_b < ε
        return a / (ε * sign(b + ε))
    end
    return a / b
end

"""
    logsumexp(x::AbstractVector)

Compute log(∑exp(xᵢ)) in a numerically stable way using the log-sum-exp trick.

This is critical for computing log-likelihoods in mixture models
(ESL Section 8.5) and softmax probabilities (ESL Section 4.4).

From ESL Section 8.5: The log-sum-exp trick prevents numerical overflow
when computing log(∑exp(xᵢ)) for large values of xᵢ.

# Algorithm
Let m = max(x). Then:
    log(∑exp(xᵢ)) = m + log(∑exp(xᵢ - m))

Since xᵢ - m ≤ 0, the exponentials don't overflow.

# Arguments
- `x`: Vector of values

# Returns
- `log(sum(exp.(x)))` computed stably
"""
function logsumexp(x::AbstractVector{T}) where T<:Real
    isempty(x) && return -T(Inf)
    m = maximum(x)
    isinf(m) && return m
    return m + log(sum(exp.(x .- m)))
end

"""
    logsumexp(X::AbstractMatrix; dims=1)

Compute log-sum-exp along a dimension of a matrix.

# Arguments
- `X`: Matrix of values
- `dims`: Dimension to reduce (1 for columns, 2 for rows)

# Returns
- Vector of log-sum-exp values
"""
function logsumexp(X::AbstractMatrix{T}; dims=1) where T<:Real
    m = maximum(X, dims=dims)
    return m .+ log.(sum(exp.(X .- m), dims=dims))
end

"""
    softmax(x::AbstractVector)

Compute the softmax function: softmax(x)ᵢ = exp(xᵢ) / ∑exp(xⱼ)

From ESL Section 4.4: The softmax function is used in multinomial
logistic regression to transform linear scores to probabilities.

Uses the log-sum-exp trick for numerical stability.

# Arguments
- `x`: Vector of scores

# Returns
- Vector of probabilities that sum to 1
"""
function softmax(x::AbstractVector{T}) where T<:Real
    m = maximum(x)
    exp_x = exp.(x .- m)
    return exp_x ./ sum(exp_x)
end

"""
    softmax(X::AbstractMatrix; dims=2)

Compute softmax along a dimension of a matrix.

# Arguments
- `X`: Matrix of scores
- `dims`: Dimension to apply softmax (2 for row-wise, 1 for column-wise)

# Returns
- Matrix of probabilities
"""
function softmax(X::AbstractMatrix{T}; dims=2) where T<:Real
    m = maximum(X, dims=dims)
    exp_X = exp.(X .- m)
    return exp_X ./ sum(exp_X, dims=dims)
end

"""
    sigmoid(x::Real)

Compute the logistic sigmoid function: σ(x) = 1 / (1 + exp(-x))

From ESL Section 4.4.1: The sigmoid function transforms the log-odds
to a probability in logistic regression.

Numerically stable implementation that handles large positive and
negative values without overflow.

# Arguments
- `x`: Input value

# Returns
- Sigmoid of x, in (0, 1)
"""
function sigmoid(x::Real)
    if x >= 0
        z = exp(-x)
        return 1 / (1 + z)
    else
        z = exp(x)
        return z / (1 + z)
    end
end

"""
    sigmoid(x::AbstractArray)

Vectorized sigmoid function.
"""
sigmoid(x::AbstractArray) = sigmoid.(x)

"""
    logit(p::Real)

Compute the logit (log-odds) function: logit(p) = log(p / (1-p))

The inverse of the sigmoid function.

# Arguments
- `p`: Probability in (0, 1)

# Returns
- Log-odds
"""
function logit(p::Real)
    0 < p < 1 || throw(DomainError(p, "p must be in (0, 1)"))
    return log(p / (1 - p))
end

"""
    clamp_prob(p::Real; ε=1e-15)

Clamp a probability to [ε, 1-ε] to avoid numerical issues with log(0).

# Arguments
- `p`: Probability value
- `ε`: Small margin from 0 and 1

# Returns
- Clamped probability
"""
clamp_prob(p::Real; ε=1e-15) = clamp(p, ε, 1 - ε)

# ==============================================================================
# Matrix Operations
# ==============================================================================

"""
    center(X::AbstractMatrix; dims=1)

Center a matrix by subtracting the mean along the specified dimension.

From ESL Section 3.2: Centering is often the first step in regression,
allowing us to ignore the intercept term in derivations.

# Arguments
- `X`: Data matrix
- `dims`: Dimension to center (1 for column means, 2 for row means)

# Returns
- Centered matrix
"""
function center(X::AbstractMatrix; dims=1)
    return X .- mean(X, dims=dims)
end

"""
    center!(X::AbstractMatrix; dims=1)

In-place centering of a matrix.
"""
function center!(X::AbstractMatrix; dims=1)
    X .-= mean(X, dims=dims)
    return X
end

"""
    add_intercept(X::AbstractMatrix)

Add a column of ones (intercept term) to the left of the feature matrix.

From ESL Equation 3.1: The linear model is f(X) = β₀ + ∑βⱼXⱼ.
By adding a column of ones, we can write this as f(X) = X̃β where X̃
includes the intercept column.

# Arguments
- `X`: Feature matrix of size (n, p)

# Returns
- Augmented matrix of size (n, p+1) with first column all ones
"""
function add_intercept(X::AbstractMatrix{T}) where T
    n = size(X, 1)
    return hcat(ones(T, n), X)
end

"""
    design_matrix(X::AbstractMatrix; intercept=true)

Create a design matrix from features, optionally with intercept.

# Arguments
- `X`: Feature matrix
- `intercept`: Whether to add intercept column

# Returns
- Design matrix for regression
"""
function design_matrix(X::AbstractMatrix; intercept=true)
    return intercept ? add_intercept(X) : X
end

"""
    ensure_matrix(X::AbstractVector)

Convert a vector to a column matrix.

# Arguments
- `X`: Input vector or matrix

# Returns
- Matrix (unchanged if already a matrix)
"""
ensure_matrix(X::AbstractVector) = reshape(X, length(X), 1)
ensure_matrix(X::AbstractMatrix) = X

"""
    gram_matrix(X::AbstractMatrix)

Compute the Gram matrix X'X.

From ESL Section 3.2: The Gram matrix appears in the normal equations
for least squares: (X'X)β̂ = X'y

# Arguments
- `X`: Data matrix (n × p)

# Returns
- Gram matrix (p × p)
"""
gram_matrix(X::AbstractMatrix) = X' * X

"""
    hat_matrix(X::AbstractMatrix)

Compute the hat matrix H = X(X'X)⁻¹X'.

From ESL Section 3.2: The hat matrix projects y onto the column space
of X. The fitted values are ŷ = Hy. The diagonal elements hᵢᵢ measure
the leverage of each observation.

# Arguments
- `X`: Design matrix (n × p), should include intercept if desired

# Returns
- Hat matrix (n × n)
"""
function hat_matrix(X::AbstractMatrix)
    # Use QR decomposition for numerical stability
    Q, R = qr(X)
    return Matrix(Q) * Matrix(Q)'
end

"""
    leverage(X::AbstractMatrix)

Compute leverage values (diagonal of hat matrix).

From ESL Section 3.2.3: Leverage values hᵢᵢ measure how far each
observation xᵢ is from the center of the data. High leverage points
have outsized influence on the fit.

# Arguments
- `X`: Design matrix (n × p)

# Returns
- Vector of leverage values
"""
function leverage(X::AbstractMatrix)
    Q, _ = qr(X)
    return vec(sum(Matrix(Q) .^ 2, dims=2))
end

"""
    regularized_inverse(A::AbstractMatrix, λ::Real)

Compute (A + λI)⁻¹ in a numerically stable way.

From ESL Section 3.4.1: This appears in ridge regression where
we solve (X'X + λI)β = X'y.

Uses Cholesky decomposition when A is positive definite.

# Arguments
- `A`: Symmetric positive semi-definite matrix
- `λ`: Regularization parameter (λ > 0 ensures positive definiteness)

# Returns
- Regularized inverse matrix
"""
function regularized_inverse(A::AbstractMatrix{T}, λ::Real) where T
    n = size(A, 1)
    λ ≥ 0 || throw(ArgumentError("λ must be non-negative"))
    A_reg = A + T(λ) * I
    return inv(cholesky(Hermitian(A_reg)))
end

"""
    woodbury_update(A_inv::AbstractMatrix, U::AbstractMatrix,
                    C::AbstractMatrix, V::AbstractMatrix)

Compute (A + UCV)⁻¹ using the Woodbury matrix identity.

(A + UCV)⁻¹ = A⁻¹ - A⁻¹U(C⁻¹ + VA⁻¹U)⁻¹VA⁻¹

Useful when A⁻¹ is known and we need to update with a low-rank modification.
This is efficient when the rank of U, V is much smaller than size of A.

# Arguments
- `A_inv`: Already computed inverse of A
- `U, V`: Low-rank update matrices
- `C`: Connecting matrix

# Returns
- Updated inverse matrix
"""
function woodbury_update(A_inv::AbstractMatrix, U::AbstractMatrix,
                         C::AbstractMatrix, V::AbstractMatrix)
    # Compute intermediate products
    A_inv_U = A_inv * U
    V_A_inv = V * A_inv
    # Compute the small matrix inverse
    middle = inv(inv(C) + V_A_inv * U)
    # Apply Woodbury formula
    return A_inv - A_inv_U * middle * V_A_inv
end

# ==============================================================================
# Statistical Helpers
# ==============================================================================

"""
    weighted_mean(x::AbstractVector, w::AbstractVector)

Compute weighted mean: ∑wᵢxᵢ / ∑wᵢ

# Arguments
- `x`: Data vector
- `w`: Weight vector (must be same length as x)

# Returns
- Weighted mean
"""
function weighted_mean(x::AbstractVector, w::AbstractVector)
    length(x) == length(w) || throw(DimensionMismatch(
        "x and w must have same length"))
    return sum(w .* x) / sum(w)
end

"""
    weighted_var(x::AbstractVector, w::AbstractVector; corrected=true)

Compute weighted variance.

# Arguments
- `x`: Data vector
- `w`: Weight vector
- `corrected`: Use Bessel's correction

# Returns
- Weighted variance
"""
function weighted_var(x::AbstractVector, w::AbstractVector; corrected=true)
    μ = weighted_mean(x, w)
    n = sum(w)
    ssq = sum(w .* (x .- μ).^2)
    if corrected
        # Reliability weights correction
        n_eff = n - sum(w.^2) / n
        return ssq / n_eff
    else
        return ssq / n
    end
end

"""
    weighted_cov(X::AbstractMatrix, w::AbstractVector)

Compute weighted covariance matrix.

# Arguments
- `X`: Data matrix (n × p)
- `w`: Weight vector of length n

# Returns
- Weighted covariance matrix (p × p)
"""
function weighted_cov(X::AbstractMatrix, w::AbstractVector)
    n, p = size(X)
    length(w) == n || throw(DimensionMismatch(
        "Number of weights must match number of rows"))

    # Normalize weights
    w_norm = w ./ sum(w)

    # Compute weighted mean
    μ = vec(sum(w_norm .* X, dims=1))

    # Center the data
    X_centered = X .- μ'

    # Compute weighted covariance
    Σ = (X_centered' * Diagonal(w_norm) * X_centered) * n / (n - 1)
    return Σ
end

"""
    correlation_matrix(Σ::AbstractMatrix)

Convert covariance matrix to correlation matrix.

# Arguments
- `Σ`: Covariance matrix

# Returns
- Correlation matrix
"""
function correlation_matrix(Σ::AbstractMatrix)
    D = Diagonal(1 ./ sqrt.(diag(Σ)))
    return D * Σ * D
end

# ==============================================================================
# Indexing and Subsetting
# ==============================================================================

"""
    subsample_indices(n::Int, k::Int; replace=false, rng=Random.GLOBAL_RNG)

Generate k random indices from 1:n.

# Arguments
- `n`: Total number of items
- `k`: Number of indices to sample
- `replace`: Sample with replacement
- `rng`: Random number generator

# Returns
- Vector of k indices
"""
function subsample_indices(n::Int, k::Int; replace=false,
                          rng::AbstractRNG=Random.GLOBAL_RNG)
    if replace
        return rand(rng, 1:n, k)
    else
        k ≤ n || throw(ArgumentError(
            "Cannot sample $k items from $n without replacement"))
        return shuffle(rng, 1:n)[1:k]
    end
end

"""
    stratified_split(y::AbstractVector, train_ratio::Real;
                    rng=Random.GLOBAL_RNG)

Split data into train/test sets while preserving class proportions.

# Arguments
- `y`: Class labels
- `train_ratio`: Proportion for training set
- `rng`: Random number generator

# Returns
- `(train_indices, test_indices)`
"""
function stratified_split(y::AbstractVector, train_ratio::Real;
                         rng::AbstractRNG=Random.GLOBAL_RNG)
    0 < train_ratio < 1 || throw(ArgumentError(
        "train_ratio must be in (0, 1)"))

    n = length(y)
    classes = unique(y)
    train_idx = Int[]
    test_idx = Int[]

    for c in classes
        c_idx = findall(==(c), y)
        n_c = length(c_idx)
        n_train = round(Int, n_c * train_ratio)

        shuffled = shuffle(rng, c_idx)
        append!(train_idx, shuffled[1:n_train])
        append!(test_idx, shuffled[n_train+1:end])
    end

    return sort(train_idx), sort(test_idx)
end

"""
    partition_indices(n::Int, k::Int; shuffle=true, rng=Random.GLOBAL_RNG)

Partition indices 1:n into k roughly equal groups (for k-fold CV).

# Arguments
- `n`: Total number of items
- `k`: Number of partitions
- `shuffle`: Whether to shuffle before partitioning
- `rng`: Random number generator

# Returns
- Vector of k vectors containing the indices for each fold
"""
function partition_indices(n::Int, k::Int; shuffle_data=true,
                          rng::AbstractRNG=Random.GLOBAL_RNG)
    k ≤ n || throw(ArgumentError("Cannot create $k folds from $n samples"))

    indices = shuffle_data ? shuffle(rng, 1:n) : collect(1:n)
    folds = Vector{Vector{Int}}(undef, k)

    base_size = n ÷ k
    remainder = n % k

    start_idx = 1
    for i in 1:k
        fold_size = base_size + (i ≤ remainder ? 1 : 0)
        folds[i] = indices[start_idx:start_idx+fold_size-1]
        start_idx += fold_size
    end

    return folds
end

# ==============================================================================
# Numerical Stability Helpers
# ==============================================================================

"""
    safe_cholesky(A::AbstractMatrix; ε=1e-10)

Compute Cholesky decomposition with regularization for near-singular matrices.

Adds small diagonal perturbation if standard Cholesky fails.

# Arguments
- `A`: Symmetric positive semi-definite matrix
- `ε`: Initial regularization to try if needed

# Returns
- Cholesky factorization
"""
function safe_cholesky(A::AbstractMatrix{T}; ε=1e-10) where T
    try
        return cholesky(Hermitian(A))
    catch e
        if e isa PosDefException
            # Add regularization and retry
            n = size(A, 1)
            for scale in [1, 10, 100, 1000]
                try
                    A_reg = A + T(ε * scale) * I
                    return cholesky(Hermitian(A_reg))
                catch
                    continue
                end
            end
            throw(e)  # Give up
        end
        rethrow(e)
    end
end

"""
    safe_inverse(A::AbstractMatrix; ε=1e-10)

Compute matrix inverse with regularization for near-singular matrices.

# Arguments
- `A`: Matrix to invert
- `ε`: Regularization parameter

# Returns
- (Regularized) inverse matrix
"""
function safe_inverse(A::AbstractMatrix{T}; ε=1e-10) where T
    try
        return inv(A)
    catch e
        if e isa SingularException
            n = size(A, 1)
            return inv(A + T(ε) * I)
        end
        rethrow(e)
    end
end

"""
    pinv_truncated(A::AbstractMatrix; rtol=1e-10)

Compute truncated pseudoinverse using SVD.

Small singular values (σ < rtol * σ_max) are treated as zero.
This provides numerical stability for ill-conditioned matrices.

# Arguments
- `A`: Matrix to pseudoinvert
- `rtol`: Relative tolerance for singular values

# Returns
- Pseudoinverse matrix
"""
function pinv_truncated(A::AbstractMatrix; rtol=1e-10)
    U, S, V = svd(A)
    tol = rtol * maximum(S)
    S_inv = [s > tol ? 1/s : 0.0 for s in S]
    return V * Diagonal(S_inv) * U'
end

# ==============================================================================
# Progress and Logging
# ==============================================================================

"""
    ConvergenceInfo

Track convergence information during iterative optimization.

# Fields
- `converged::Bool`: Whether algorithm converged
- `iterations::Int`: Number of iterations performed
- `loss_history::Vector{Float64}`: Loss at each iteration
- `tolerance::Float64`: Convergence tolerance used
"""
mutable struct ConvergenceInfo
    converged::Bool
    iterations::Int
    loss_history::Vector{Float64}
    tolerance::Float64

    ConvergenceInfo(tol::Float64=1e-6) = new(false, 0, Float64[], tol)
end

"""
    check_convergence!(info::ConvergenceInfo, loss::Real;
                       rel_tol=true, max_iter=1000)

Check if optimization has converged and update info.

# Arguments
- `info`: ConvergenceInfo to update
- `loss`: Current loss value
- `rel_tol`: Use relative tolerance (vs absolute)
- `max_iter`: Maximum iterations allowed

# Returns
- `true` if converged or max iterations reached
"""
function check_convergence!(info::ConvergenceInfo, loss::Real;
                           rel_tol=true, max_iter=1000)
    info.iterations += 1
    push!(info.loss_history, Float64(loss))

    if info.iterations >= max_iter
        return true
    end

    if length(info.loss_history) < 2
        return false
    end

    prev_loss = info.loss_history[end-1]
    if rel_tol
        diff = abs(loss - prev_loss) / max(abs(prev_loss), 1e-10)
    else
        diff = abs(loss - prev_loss)
    end

    if diff < info.tolerance
        info.converged = true
        return true
    end

    return false
end

# ==============================================================================
# Data Type Conversions
# ==============================================================================

"""
    to_float64(X::AbstractArray)

Convert array to Float64, handling various input types.
"""
to_float64(X::AbstractArray{<:Real}) = convert(Array{Float64}, X)
to_float64(X::AbstractArray{Float64}) = X

"""
    encode_classes(y::AbstractVector)

Convert class labels to integer encoding (1, 2, ..., K).

# Arguments
- `y`: Vector of class labels (any type)

# Returns
- `(encoded, classes)`: Integer-encoded labels and unique class values
"""
function encode_classes(y::AbstractVector)
    classes = sort(unique(y))
    class_to_idx = Dict(c => i for (i, c) in enumerate(classes))
    encoded = [class_to_idx[yi] for yi in y]
    return encoded, classes
end

"""
    decode_classes(encoded::AbstractVector{Int}, classes::AbstractVector)

Convert integer-encoded labels back to original class labels.

# Arguments
- `encoded`: Integer-encoded labels
- `classes`: Original class values

# Returns
- Vector of original class labels
"""
function decode_classes(encoded::AbstractVector{Int}, classes::AbstractVector)
    return [classes[i] for i in encoded]
end

"""
    onehot_encode(y::AbstractVector{Int}, K::Int)

One-hot encode integer class labels.

From ESL Section 4.2: The indicator response matrix Y is used in
linear discriminant analysis and other classification methods.

# Arguments
- `y`: Integer-encoded class labels (1 to K)
- `K`: Number of classes

# Returns
- One-hot encoded matrix (n × K)
"""
function onehot_encode(y::AbstractVector{Int}, K::Int)
    n = length(y)
    Y = zeros(Float64, n, K)
    for i in 1:n
        Y[i, y[i]] = 1.0
    end
    return Y
end

"""
    onehot_decode(Y::AbstractMatrix)

Decode one-hot encoded matrix to class labels.

# Arguments
- `Y`: One-hot encoded matrix (n × K)

# Returns
- Vector of class labels (1 to K)
"""
function onehot_decode(Y::AbstractMatrix)
    return vec(argmax(Y, dims=2))
end
