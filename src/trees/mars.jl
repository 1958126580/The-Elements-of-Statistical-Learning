# ==============================================================================
# MARS - Multivariate Adaptive Regression Splines (ESL Section 9.4)
# ==============================================================================
#
# MARS uses piecewise linear basis functions with automatic knot selection
# for flexible regression modeling.
#
# Reference: ESL Section 9.4 - MARS: Multivariate Adaptive Regression Splines
# ==============================================================================

"""
    MARS <: RegressionModel{Float64}

Multivariate Adaptive Regression Splines.

From ESL Section 9.4: MARS builds a regression model using hinge functions:
    (x - t)₊ = max(0, x - t)
    (t - x)₊ = max(0, t - x)

The model is:
    f(x) = β₀ + ∑ₘ βₘ hₘ(X)

where each hₘ is a product of one or more hinge functions.

# Algorithm (Forward Pass)
1. Start with just the constant (intercept)
2. Consider adding pairs of hinge functions (x - t)₊ and (t - x)₊
   for each variable and candidate knot
3. Add the pair that most decreases RSS
4. Repeat until maximum number of terms

# Algorithm (Backward Pass - Pruning)
Use GCV to remove terms that don't improve generalization.

# Fields
- `max_terms`: Maximum number of basis functions
- `max_degree`: Maximum interaction degree (1 = additive)
- `penalty`: GCV penalty factor (d in Equation 9.18)
"""
mutable struct MARS <: RegressionModel{Float64}
    max_terms::Int
    max_degree::Int
    penalty::Float64
    basis_functions::Vector{Any}
    coefficients::Vector{Float64}
    intercept::Float64
    gcv::Float64
    fitted::Bool
    n_features::Int

    function MARS(; max_terms::Int=50, max_degree::Int=1, penalty::Float64=3.0)
        max_terms ≥ 1 || throw(ArgumentError("max_terms must be at least 1"))
        max_degree ≥ 1 || throw(ArgumentError("max_degree must be at least 1"))

        new(max_terms, max_degree, penalty, Any[], Float64[], 0.0, 0.0, false, 0)
    end
end

"""
    MARSBasisFunction

A MARS basis function (product of hinge functions).
"""
struct MARSBasisFunction
    terms::Vector{Tuple{Int, Float64, Int}}  # (variable, knot, direction)
    # direction: +1 for (x-t)₊, -1 for (t-x)₊
end

function Base.show(io::IO, bf::MARSBasisFunction)
    parts = String[]
    for (var, knot, dir) in bf.terms
        if dir == 1
            push!(parts, "(x$var - $(round(knot, digits=2)))₊")
        else
            push!(parts, "($(round(knot, digits=2)) - x$var)₊")
        end
    end
    print(io, join(parts, " × "))
end

function evaluate_basis(bf::MARSBasisFunction, X::AbstractMatrix)
    n = size(X, 1)
    result = ones(n)

    for (var, knot, dir) in bf.terms
        if dir == 1
            result .*= max.(0, X[:, var] .- knot)
        else
            result .*= max.(0, knot .- X[:, var])
        end
    end

    return result
end

"""
    fit!(model::MARS, X::AbstractMatrix, y::AbstractVector)

Fit MARS model using forward/backward algorithm.
"""
function fit!(model::MARS, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_features = p

    # Forward pass: grow the model
    basis_functions, coeffs, intercept = _mars_forward_pass(X, y, model.max_terms,
                                                           model.max_degree)

    # Backward pass: prune using GCV
    model.basis_functions, model.coefficients, model.intercept, model.gcv =
        _mars_backward_pass(X, y, basis_functions, coeffs, intercept, model.penalty)

    model.fitted = true
    return model
end

function _mars_forward_pass(X::AbstractMatrix, y::AbstractVector,
                           max_terms::Int, max_degree::Int)
    n, p = size(X)

    # Start with just the constant
    basis_functions = MARSBasisFunction[]
    B = ones(n, 1)  # Design matrix

    # Candidate knots for each variable (data points)
    candidate_knots = [unique(sort(X[:, j]))[2:end-1] for j in 1:p]

    for m in 1:(max_terms-1) ÷ 2
        best_rss = Inf
        best_new_pair = nothing

        # Try adding each pair of hinge functions
        for j in 1:p
            for knot in candidate_knots[j]
                for parent_idx in 0:size(B, 2)-1  # 0 = add to constant
                    # Determine degree of potential new term
                    if parent_idx == 0
                        new_degree = 1
                    else
                        parent_bf = basis_functions[parent_idx]
                        new_degree = length(parent_bf.terms) + 1
                    end

                    if new_degree > max_degree
                        continue
                    end

                    # Check if variable j already used in parent
                    if parent_idx > 0
                        parent_bf = basis_functions[parent_idx]
                        if any(t[1] == j for t in parent_bf.terms)
                            continue
                        end
                    end

                    # Create new basis functions
                    if parent_idx == 0
                        bf_plus = MARSBasisFunction([(j, knot, 1)])
                        bf_minus = MARSBasisFunction([(j, knot, -1)])
                    else
                        parent_terms = basis_functions[parent_idx].terms
                        bf_plus = MARSBasisFunction(vcat(parent_terms, [(j, knot, 1)]))
                        bf_minus = MARSBasisFunction(vcat(parent_terms, [(j, knot, -1)]))
                    end

                    # Evaluate new basis functions
                    b_plus = evaluate_basis(bf_plus, X)
                    b_minus = evaluate_basis(bf_minus, X)

                    # Only add if basis functions are not trivial
                    if sum(b_plus .> 0) < 5 || sum(b_minus .> 0) < 5
                        continue
                    end

                    # Fit with new terms
                    B_new = hcat(B, b_plus, b_minus)

                    try
                        θ = B_new \ y
                        ŷ = B_new * θ
                        rss = sum((y .- ŷ).^2)

                        if rss < best_rss
                            best_rss = rss
                            best_new_pair = (bf_plus, bf_minus, b_plus, b_minus)
                        end
                    catch
                        continue
                    end
                end
            end
        end

        # Add best pair
        if best_new_pair !== nothing
            push!(basis_functions, best_new_pair[1])
            push!(basis_functions, best_new_pair[2])
            B = hcat(B, best_new_pair[3], best_new_pair[4])
        else
            break
        end
    end

    # Fit final coefficients
    θ = B \ y
    intercept = θ[1]
    coeffs = θ[2:end]

    return basis_functions, coeffs, intercept
end

function _mars_backward_pass(X::AbstractMatrix, y::AbstractVector,
                            basis_functions::Vector{MARSBasisFunction},
                            coeffs::Vector{Float64}, intercept::Float64,
                            penalty::Float64)
    n = length(y)
    M = length(basis_functions)

    if M == 0
        return basis_functions, coeffs, intercept, var(y)
    end

    # Current model
    current_bf = copy(basis_functions)
    current_idx = collect(1:M)

    best_gcv = Inf
    best_bf = current_bf
    best_coeffs = coeffs
    best_intercept = intercept

    while !isempty(current_idx)
        # Build design matrix for current model
        B = ones(n, 1 + length(current_idx))
        for (i, idx) in enumerate(current_idx)
            B[:, i+1] = evaluate_basis(current_bf[idx], X)
        end

        # Fit and compute GCV
        try
            θ = B \ y
            ŷ = B * θ
            rss = sum((y .- ŷ).^2)

            # Effective number of parameters
            M_curr = length(current_idx)
            C_M = 1 + penalty * M_curr

            # GCV (Equation 9.18)
            gcv = rss / (n * (1 - C_M/n)^2)

            if gcv < best_gcv
                best_gcv = gcv
                best_bf = [current_bf[idx] for idx in current_idx]
                best_intercept = θ[1]
                best_coeffs = θ[2:end]
            end
        catch
        end

        # Try removing each term
        if length(current_idx) == 1
            break
        end

        worst_removal_gcv = Inf
        worst_idx = 1

        for (i, idx_to_remove) in enumerate(current_idx)
            trial_idx = [current_idx[j] for j in 1:length(current_idx) if j != i]

            B_trial = ones(n, 1 + length(trial_idx))
            for (k, idx) in enumerate(trial_idx)
                B_trial[:, k+1] = evaluate_basis(current_bf[idx], X)
            end

            try
                θ_trial = B_trial \ y
                ŷ_trial = B_trial * θ_trial
                rss_trial = sum((y .- ŷ_trial).^2)

                M_trial = length(trial_idx)
                C_M_trial = 1 + penalty * M_trial
                gcv_trial = rss_trial / (n * (1 - C_M_trial/n)^2)

                if gcv_trial < worst_removal_gcv
                    worst_removal_gcv = gcv_trial
                    worst_idx = i
                end
            catch
            end
        end

        # Remove the term that improves GCV most (or hurts least)
        deleteat!(current_idx, worst_idx)
    end

    return best_bf, best_coeffs, best_intercept, best_gcv
end

function predict(model::MARS, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X_new, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    m = size(X_new, 1)
    ŷ = fill(model.intercept, m)

    for (i, bf) in enumerate(model.basis_functions)
        ŷ .+= model.coefficients[i] .* evaluate_basis(bf, X_new)
    end

    return ŷ
end

"""
    variable_importance(model::MARS)

Compute variable importance for MARS.

Importance is based on GCV decrease when removing terms involving each variable.
"""
function variable_importance(model::MARS)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    importance = zeros(model.n_features)

    for (i, bf) in enumerate(model.basis_functions)
        coef_sq = model.coefficients[i]^2
        for (var, _, _) in bf.terms
            importance[var] += coef_sq
        end
    end

    # Normalize
    if sum(importance) > 0
        importance ./= sum(importance)
    end

    return importance
end

"""
    get_formula(model::MARS; feature_names=nothing)

Get a human-readable formula for the MARS model.
"""
function get_formula(model::MARS; feature_names::Union{Nothing, AbstractVector}=nothing)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    if feature_names === nothing
        feature_names = ["x$j" for j in 1:model.n_features]
    end

    terms = ["$(round(model.intercept, digits=4))"]

    for (i, bf) in enumerate(model.basis_functions)
        coef = model.coefficients[i]
        if abs(coef) < 1e-10
            continue
        end

        parts = String[]
        for (var, knot, dir) in bf.terms
            name = feature_names[var]
            if dir == 1
                push!(parts, "max(0, $name - $(round(knot, digits=2)))")
            else
                push!(parts, "max(0, $(round(knot, digits=2)) - $name)")
            end
        end

        term_str = join(parts, " × ")
        if coef > 0
            push!(terms, "+ $(round(coef, digits=4)) × $term_str")
        else
            push!(terms, "- $(round(abs(coef), digits=4)) × $term_str")
        end
    end

    return join(terms, " ")
end

# Accessor functions
is_fitted(model::MARS) = model.fitted

function Base.show(io::IO, model::MARS)
    if model.fitted
        n_terms = length(model.basis_functions) + 1
        print(io, "MARS($n_terms terms, GCV=$(round(model.gcv, digits=4)))")
    else
        print(io, "MARS(max_terms=$(model.max_terms), not fitted)")
    end
end

export MARS, MARSBasisFunction, variable_importance, get_formula
