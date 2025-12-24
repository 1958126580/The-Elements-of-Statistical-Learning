# ==============================================================================
# B-Splines (ESL Section 5.2)
# ==============================================================================
#
# B-splines provide an efficient, numerically stable basis for spline
# representation with local support.
#
# Reference: ESL Section 5.2 - Piecewise Polynomials and Splines
# ==============================================================================

"""
    BSplineBasis

B-spline basis functions with specified order and knots.

From ESL Section 5.2: B-splines are an alternative to the truncated power
basis that have better numerical properties:
- Compact support (non-zero only over at most (order+1) intervals)
- Partition of unity (∑ⱼBⱼ(x) = 1)
- Non-negative
- Efficient recursive evaluation via de Boor algorithm

# Definition
B-splines of order m (degree m-1) are defined recursively:
    Bⱼ,₁(x) = 1 if tⱼ ≤ x < tⱼ₊₁, 0 otherwise
    Bⱼ,ₘ(x) = [(x - tⱼ)/(tⱼ₊ₘ₋₁ - tⱼ)]Bⱼ,ₘ₋₁(x) + [(tⱼ₊ₘ - x)/(tⱼ₊ₘ - tⱼ₊₁)]Bⱼ₊₁,ₘ₋₁(x)

# Fields
- `order::Int`: Spline order (degree + 1), typically 4 for cubic
- `knots::Vector{Float64}`: Internal knots
- `augmented_knots::Vector{Float64}`: Full knot sequence with boundary repeats
- `intercept::Bool`: Whether to include intercept (constant term)
"""
struct BSplineBasis
    order::Int
    knots::Vector{Float64}
    augmented_knots::Vector{Float64}
    boundary::Tuple{Float64, Float64}
    intercept::Bool

    function BSplineBasis(knots::AbstractVector{<:Real};
                         order::Int=4,
                         boundary::Union{Tuple, Nothing}=nothing,
                         intercept::Bool=true)
        order ≥ 1 || throw(ArgumentError("order must be at least 1"))

        sorted_knots = sort(Float64.(knots))

        if boundary === nothing
            if isempty(sorted_knots)
                bound = (0.0, 1.0)
            else
                bound = (sorted_knots[1], sorted_knots[end])
            end
        else
            bound = boundary
        end

        # Augment knots with boundary repeats
        aug_knots = vcat(
            fill(bound[1], order),
            sorted_knots,
            fill(bound[2], order)
        )

        new(order, sorted_knots, aug_knots, bound, intercept)
    end
end

"""
    bspline_eval(t::Vector{Float64}, x::Real, j::Int, order::Int)

Evaluate single B-spline basis function using de Boor recursion.

The de Boor algorithm provides numerically stable evaluation of
B-spline basis functions.
"""
function bspline_eval(t::Vector{Float64}, x::Real, j::Int, order::Int)
    if order == 1
        # Order 1: indicator function
        if j < length(t)
            return (t[j] ≤ x < t[j+1]) ? 1.0 : 0.0
        else
            return 0.0
        end
    end

    # Recursive definition with 0/0 = 0 convention
    val = 0.0

    if j + order - 1 ≤ length(t) && j ≥ 1
        denom1 = t[j + order - 1] - t[j]
        if denom1 > 0
            val += (x - t[j]) / denom1 * bspline_eval(t, x, j, order - 1)
        end

        if j + order ≤ length(t)
            denom2 = t[j + order] - t[j + 1]
            if denom2 > 0
                val += (t[j + order] - x) / denom2 * bspline_eval(t, x, j + 1, order - 1)
            end
        end
    end

    return val
end

"""
    basis_matrix(x::AbstractVector, basis::BSplineBasis)

Construct B-spline basis matrix.

Returns a matrix where element (i, j) is the value of the j-th
B-spline basis function at x[i].
"""
function basis_matrix(x::AbstractVector{<:Real}, basis::BSplineBasis)
    n = length(x)
    t = basis.augmented_knots
    K = length(basis.knots)
    m = basis.order

    # Number of basis functions
    n_basis = K + m

    B = zeros(n, n_basis)

    for i in 1:n
        xi = x[i]
        # Handle right boundary
        if xi == basis.boundary[2]
            xi = xi - 1e-10
        end

        for j in 1:n_basis
            B[i, j] = bspline_eval(t, xi, j, m)
        end
    end

    if !basis.intercept
        # Remove first basis function (typically absorbed into intercept)
        B = B[:, 2:end]
    end

    return B
end

"""
    bspline_derivative(t::Vector{Float64}, x::Real, j::Int, order::Int, deriv::Int)

Evaluate derivative of B-spline.

The k-th derivative of a B-spline of order m is a combination of
B-splines of order m-k.
"""
function bspline_derivative(t::Vector{Float64}, x::Real, j::Int,
                           order::Int, deriv::Int)
    if deriv == 0
        return bspline_eval(t, x, j, order)
    end

    if deriv >= order
        return 0.0
    end

    val = 0.0

    if j + order - 1 ≤ length(t) && j ≥ 1
        denom1 = t[j + order - 1] - t[j]
        if denom1 > 0
            val += (order - 1) / denom1 * bspline_derivative(t, x, j, order - 1, deriv - 1)
        end

        if j + order ≤ length(t)
            denom2 = t[j + order] - t[j + 1]
            if denom2 > 0
                val -= (order - 1) / denom2 * bspline_derivative(t, x, j + 1, order - 1, deriv - 1)
            end
        end
    end

    return val
end

"""
    derivative_matrix(x::AbstractVector, basis::BSplineBasis, deriv::Int=1)

Construct matrix of B-spline derivatives.
"""
function derivative_matrix(x::AbstractVector{<:Real}, basis::BSplineBasis, deriv::Int=1)
    n = length(x)
    t = basis.augmented_knots
    K = length(basis.knots)
    m = basis.order

    n_basis = K + m
    D = zeros(n, n_basis)

    for i in 1:n
        xi = x[i]
        if xi == basis.boundary[2]
            xi = xi - 1e-10
        end

        for j in 1:n_basis
            D[i, j] = bspline_derivative(t, xi, j, m, deriv)
        end
    end

    if !basis.intercept
        D = D[:, 2:end]
    end

    return D
end

"""
    penalty_matrix(basis::BSplineBasis, deriv::Int=2)

Compute roughness penalty matrix ∫B''(x)B''(x)'dx.

This matrix is used for penalized spline regression where we minimize:
    ||y - Bθ||² + λθ'Ωθ

where Ω is the penalty matrix.
"""
function penalty_matrix(basis::BSplineBasis, deriv::Int=2)
    t = basis.augmented_knots
    K = length(basis.knots)
    m = basis.order
    n_basis = K + m

    # Use Gaussian quadrature for integration
    n_quad = 20
    Ω = zeros(n_basis, n_basis)

    for interval in 1:(length(t) - 1)
        a, b = t[interval], t[interval + 1]
        if a == b
            continue
        end

        # Gauss-Legendre points and weights on [-1, 1]
        # Simplified: use uniform grid
        x_quad = range(a, b, length=n_quad)
        w_quad = fill((b - a) / n_quad, n_quad)

        for (x, w) in zip(x_quad, w_quad)
            if x == basis.boundary[2]
                x = x - 1e-10
            end

            d_vec = [bspline_derivative(t, x, j, m, deriv) for j in 1:n_basis]
            Ω .+= w .* (d_vec * d_vec')
        end
    end

    if !basis.intercept
        Ω = Ω[2:end, 2:end]
    end

    return Ω
end

"""
    BSplineRegression

B-spline regression with optional roughness penalty.

Minimizes:
    ||y - Bθ||² + λ θ'Ωθ

where B is the B-spline basis matrix and Ω is the roughness penalty matrix.
"""
mutable struct BSplineRegression <: RegressionModel{Float64}
    basis::BSplineBasis
    λ::Float64
    penalty_order::Int
    coefficients::Vector{Float64}
    fitted_values::Vector{Float64}
    effective_df::Float64
    fitted::Bool

    function BSplineRegression(basis::BSplineBasis; λ::Float64=0.0, penalty_order::Int=2)
        new(basis, λ, penalty_order, Float64[], Float64[], 0.0, false)
    end
end

function fit!(model::BSplineRegression, x::AbstractVector{<:Real},
             y::AbstractVector{<:Real})
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x and y must have same length"))

    B = basis_matrix(x, model.basis)
    p = size(B, 2)

    if model.λ > 0
        Ω = penalty_matrix(model.basis, model.penalty_order)

        # Penalized least squares
        A = B' * B + model.λ * Ω
        model.coefficients = A \ (B' * y)

        # Effective degrees of freedom
        S = B * (A \ B')
        model.effective_df = tr(S)
    else
        # Ordinary least squares
        model.coefficients = B \ y
        model.effective_df = Float64(p)
    end

    model.fitted_values = B * model.coefficients
    model.fitted = true
    return model
end

function predict(model::BSplineRegression, x_new::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    B_new = basis_matrix(x_new, model.basis)
    return B_new * model.coefficients
end

"""
    cv_bspline(x::AbstractVector, y::AbstractVector;
              n_knots_range=2:10, lambdas=[0.0], order=4, k=10)

Cross-validate to select number of knots and penalty parameter.
"""
function cv_bspline(x::AbstractVector, y::AbstractVector;
                   n_knots_range::AbstractRange=2:10,
                   lambdas::AbstractVector=[0.0],
                   order::Int=4, k::Int=10,
                   rng::AbstractRNG=Random.GLOBAL_RNG)
    n = length(x)
    folds = partition_indices(n, k; rng=rng)

    best_n_knots = first(n_knots_range)
    best_λ = lambdas[1]
    best_error = Inf
    results = Dict{Tuple{Int, Float64}, Float64}()

    for n_knots in n_knots_range
        # Place knots at quantiles
        probs = range(0, 1, length=n_knots + 2)[2:end-1]
        knots = quantile(x, probs)

        for λ in lambdas
            fold_errors = Float64[]

            for (fold, test_idx) in enumerate(folds)
                train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

                basis = BSplineBasis(knots, order=order)
                model = BSplineRegression(basis, λ=λ)

                try
                    fit!(model, x[train_idx], y[train_idx])
                    ŷ = predict(model, x[test_idx])
                    push!(fold_errors, mean((y[test_idx] .- ŷ).^2))
                catch
                    push!(fold_errors, Inf)
                end
            end

            cv_error = mean(fold_errors)
            results[(n_knots, λ)] = cv_error

            if cv_error < best_error
                best_error = cv_error
                best_n_knots = n_knots
                best_λ = λ
            end
        end
    end

    return (n_knots=best_n_knots, λ=best_λ, cv_error=best_error, all_results=results)
end

# Accessor functions
is_fitted(model::BSplineRegression) = model.fitted

function Base.show(io::IO, model::BSplineRegression)
    K = length(model.basis.knots)
    if model.fitted
        df = round(model.effective_df, digits=1)
        print(io, "BSplineRegression(knots=$K, λ=$(model.λ), df=$df)")
    else
        print(io, "BSplineRegression(knots=$K, λ=$(model.λ), not fitted)")
    end
end

export BSplineBasis, BSplineRegression
export basis_matrix, derivative_matrix, penalty_matrix, cv_bspline
