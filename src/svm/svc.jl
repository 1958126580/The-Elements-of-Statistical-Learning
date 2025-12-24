# ==============================================================================
# Support Vector Classification (ESL Section 12.2)
# ==============================================================================
#
# Support Vector Machine for classification.
#
# Reference: ESL Section 12.2 - The Support Vector Classifier
# ==============================================================================

"""
    SVC <: ClassificationModel{Int}

Support Vector Classifier.

From ESL Section 12.2: The SVM finds the hyperplane that maximizes the
margin between classes, subject to allowing some misclassifications
(soft margin).

# Optimization Problem (Soft Margin)
    minimize    ½||w||² + C ∑ᵢ ξᵢ
    subject to  yᵢ(w'xᵢ + b) ≥ 1 - ξᵢ,  ξᵢ ≥ 0

where C controls the trade-off between margin maximization and
misclassification penalty.

# Dual Problem (what we actually solve)
    maximize    ∑ᵢ αᵢ - ½ ∑ᵢⱼ αᵢαⱼyᵢyⱼK(xᵢ, xⱼ)
    subject to  0 ≤ αᵢ ≤ C,  ∑ᵢ αᵢyᵢ = 0

# Fields
- `C`: Regularization parameter
- `kernel`: Kernel function
- `support_vectors_`: Support vector indices and values
- `dual_coef_`: α values times y values for support vectors
- `intercept_`: Bias term b
"""
mutable struct SVC <: ClassificationModel{Int}
    C::Float64
    kernel::AbstractSVMKernel
    tol::Float64
    max_iter::Int

    # Fitted parameters
    support_vectors::Matrix{Float64}
    support_vector_indices::Vector{Int}
    dual_coef::Vector{Float64}  # αᵢyᵢ for support vectors
    intercept::Float64
    n_support::Int

    # Training data info
    X_train::Matrix{Float64}
    y_train::Vector{Int}
    classes::Vector

    fitted::Bool

    function SVC(; C::Float64=1.0, kernel::AbstractSVMKernel=RBFKernel(),
                tol::Float64=1e-3, max_iter::Int=10000)
        C > 0 || throw(ArgumentError("C must be positive"))
        new(C, kernel, tol, max_iter,
            zeros(0, 0), Int[], Float64[], 0.0, 0,
            zeros(0, 0), Int[], [], false)
    end
end

"""
    fit!(model::SVC, X::AbstractMatrix, y::AbstractVector)

Fit the SVC using Sequential Minimal Optimization (SMO).

SMO (Platt, 1998) solves the quadratic programming problem by
repeatedly selecting pairs of αᵢ to optimize jointly.
"""
function fit!(model::SVC, X::AbstractMatrix{<:Real}, y::AbstractVector)
    n, p = size(X)
    model.X_train = Float64.(X)

    # Convert labels to ±1
    model.classes = sort(unique(y))
    length(model.classes) == 2 ||
        throw(ArgumentError("SVC requires exactly 2 classes for binary classification"))

    model.y_train = [yi == model.classes[2] ? 1 : -1 for yi in y]

    # Compute kernel matrix
    K = compute_kernel_matrix(model.kernel, model.X_train)

    # Initialize
    α = zeros(n)
    b = 0.0

    # SMO algorithm
    α, b = _smo_solver(K, model.y_train, model.C, model.tol, model.max_iter)

    # Extract support vectors
    sv_idx = findall(α .> 1e-8)
    model.support_vector_indices = sv_idx
    model.support_vectors = model.X_train[sv_idx, :]
    model.dual_coef = α[sv_idx] .* model.y_train[sv_idx]
    model.intercept = b
    model.n_support = length(sv_idx)

    model.fitted = true
    return model
end

"""
    _smo_solver(K, y, C, tol, max_iter)

Sequential Minimal Optimization solver.

At each step:
1. Select two αᵢ, αⱼ that violate KKT conditions
2. Optimize αᵢ, αⱼ jointly while fixing others
3. Update threshold b
"""
function _smo_solver(K::Matrix{Float64}, y::Vector{Int},
                    C::Float64, tol::Float64, max_iter::Int)
    n = length(y)
    α = zeros(n)
    b = 0.0

    # Cache for error values
    E = -Float64.(y)

    for iter in 1:max_iter
        num_changed = 0

        for i in 1:n
            Ei = _compute_error(K, y, α, b, i)
            yi = y[i]

            # Check KKT conditions
            if (yi * Ei < -tol && α[i] < C) || (yi * Ei > tol && α[i] > 0)
                # Select j using maximum step heuristic
                j = _select_second_alpha(i, Ei, E, n)
                Ej = _compute_error(K, y, α, b, j)

                α_i_old = α[i]
                α_j_old = α[j]

                # Compute bounds
                if y[i] != y[j]
                    L = max(0.0, α[j] - α[i])
                    H = min(C, C + α[j] - α[i])
                else
                    L = max(0.0, α[i] + α[j] - C)
                    H = min(C, α[i] + α[j])
                end

                if L >= H - 1e-10
                    continue
                end

                # Compute eta
                η = 2 * K[i, j] - K[i, i] - K[j, j]
                if η >= 0
                    continue
                end

                # Update αⱼ
                α[j] = α_j_old - y[j] * (Ei - Ej) / η
                α[j] = clamp(α[j], L, H)

                if abs(α[j] - α_j_old) < 1e-5
                    continue
                end

                # Update αᵢ
                α[i] = α_i_old + y[i] * y[j] * (α_j_old - α[j])

                # Update threshold b
                b1 = b - Ei - y[i] * (α[i] - α_i_old) * K[i, i] -
                     y[j] * (α[j] - α_j_old) * K[i, j]
                b2 = b - Ej - y[i] * (α[i] - α_i_old) * K[i, j] -
                     y[j] * (α[j] - α_j_old) * K[j, j]

                if 0 < α[i] < C
                    b = b1
                elseif 0 < α[j] < C
                    b = b2
                else
                    b = (b1 + b2) / 2
                end

                # Update error cache
                E[i] = _compute_error(K, y, α, b, i)
                E[j] = _compute_error(K, y, α, b, j)

                num_changed += 1
            end
        end

        if num_changed == 0
            break
        end
    end

    return α, b
end

function _compute_error(K::Matrix{Float64}, y::Vector{Int},
                       α::Vector{Float64}, b::Float64, i::Int)
    n = length(y)
    f_i = sum(α[k] * y[k] * K[k, i] for k in 1:n if α[k] > 0) + b
    return f_i - y[i]
end

function _select_second_alpha(i::Int, Ei::Float64, E::Vector{Float64}, n::Int)
    # Select j that maximizes |Ei - Ej|
    max_diff = 0.0
    j = i

    for k in 1:n
        if k != i
            diff = abs(Ei - E[k])
            if diff > max_diff
                max_diff = diff
                j = k
            end
        end
    end

    # If no good choice, pick randomly
    if j == i
        j = rand(setdiff(1:n, [i]))
    end

    return j
end

function predict(model::SVC, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    predictions = zeros(Int, m)

    for i in 1:m
        # Compute decision function
        decision = model.intercept
        for j in 1:model.n_support
            k_val = model.kernel(X_f[i, :], model.support_vectors[j, :])
            decision += model.dual_coef[j] * k_val
        end

        predictions[i] = decision >= 0 ? 1 : -1
    end

    # Convert back to original labels
    return [p == 1 ? model.classes[2] : model.classes[1] for p in predictions]
end

"""
    decision_function(model::SVC, X_new::AbstractMatrix)

Compute the signed distance to the decision boundary.

Positive values indicate class 2, negative indicate class 1.
"""
function decision_function(model::SVC, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    X_f = Float64.(X_new)

    decisions = zeros(m)

    for i in 1:m
        decisions[i] = model.intercept
        for j in 1:model.n_support
            k_val = model.kernel(X_f[i, :], model.support_vectors[j, :])
            decisions[i] += model.dual_coef[j] * k_val
        end
    end

    return decisions
end

"""
    predict_proba(model::SVC, X_new::AbstractMatrix)

Predict class probabilities using Platt scaling.

Fits a sigmoid to the decision function values:
P(y=1|x) = 1 / (1 + exp(A*f(x) + B))
"""
function predict_proba(model::SVC, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    decisions = decision_function(model, X_new)

    # Simple Platt scaling (A=-1, B=0 approximation)
    # For proper calibration, fit A, B on validation data
    proba_positive = 1.0 ./ (1.0 .+ exp.(-decisions))

    proba = hcat(1.0 .- proba_positive, proba_positive)
    return proba
end

"""
    margin(model::SVC, X::AbstractMatrix, y::AbstractVector)

Compute margin (signed distance to decision boundary) for each point.

Points with margin > 1 are correctly classified with margin.
Points with 0 < margin < 1 are correctly classified but within margin.
Points with margin < 0 are misclassified.
"""
function margin(model::SVC, X::AbstractMatrix{<:Real}, y::AbstractVector)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    y_signed = [yi == model.classes[2] ? 1 : -1 for yi in y]
    decisions = decision_function(model, X)

    return y_signed .* decisions
end

"""
    MultiClassSVC

One-vs-One multi-class SVC.

Trains K(K-1)/2 binary classifiers and uses voting for prediction.
"""
mutable struct MultiClassSVC <: ClassificationModel{Int}
    C::Float64
    kernel::AbstractSVMKernel
    classifiers::Vector{SVC}
    class_pairs::Vector{Tuple{Any, Any}}
    classes::Vector
    fitted::Bool

    function MultiClassSVC(; C::Float64=1.0, kernel::AbstractSVMKernel=RBFKernel())
        new(C, kernel, SVC[], Tuple{Any,Any}[], [], false)
    end
end

function fit!(model::MultiClassSVC, X::AbstractMatrix{<:Real}, y::AbstractVector)
    model.classes = sort(unique(y))
    K = length(model.classes)

    model.classifiers = SVC[]
    model.class_pairs = Tuple{Any,Any}[]

    X_f = Float64.(X)

    # Train one classifier for each pair of classes
    for i in 1:K-1
        for j in i+1:K
            class_i = model.classes[i]
            class_j = model.classes[j]

            # Extract samples for these two classes
            mask = (y .== class_i) .| (y .== class_j)
            X_pair = X_f[mask, :]
            y_pair = y[mask]

            # Train binary SVC
            svc = SVC(C=model.C, kernel=model.kernel)
            fit!(svc, X_pair, y_pair)

            push!(model.classifiers, svc)
            push!(model.class_pairs, (class_i, class_j))
        end
    end

    model.fitted = true
    return model
end

function predict(model::MultiClassSVC, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    n_classifiers = length(model.classifiers)

    # Voting
    votes = zeros(Int, m, length(model.classes))

    for (k, svc) in enumerate(model.classifiers)
        preds = predict(svc, X_new)
        class_i, class_j = model.class_pairs[k]

        for i in 1:m
            if preds[i] == class_i
                idx = findfirst(model.classes .== class_i)
                votes[i, idx] += 1
            else
                idx = findfirst(model.classes .== class_j)
                votes[i, idx] += 1
            end
        end
    end

    return [model.classes[argmax(votes[i, :])] for i in 1:m]
end

is_fitted(model::SVC) = model.fitted
is_fitted(model::MultiClassSVC) = model.fitted

function Base.show(io::IO, model::SVC)
    kernel_name = typeof(model.kernel).name.name
    if model.fitted
        print(io, "SVC($kernel_name, C=$(model.C), $(model.n_support) SVs)")
    else
        print(io, "SVC($kernel_name, C=$(model.C))")
    end
end

export SVC, MultiClassSVC
export decision_function, margin
