# ==============================================================================
# Spline Basis Expansions (ESL Section 5.2)
# ==============================================================================
#
# Implements cubic splines and natural cubic splines for regression.
#
# Reference: ESL Section 5.2 - Piecewise Polynomials and Splines
# ==============================================================================

"""
    SplineBasis

Cubic spline basis with specified knots.

From ESL Section 5.2: A cubic spline with K knots has K+4 degrees of freedom.
The truncated power basis representation is:
    h₁(x) = 1, h₂(x) = x, h₃(x) = x², h₄(x) = x³
    hⱼ₊₄(x) = (x - ξⱼ)₊³ for j = 1,...,K
"""
struct SplineBasis
    knots::Vector{Float64}
    boundary::Tuple{Float64, Float64}
    degree::Int
    intercept::Bool

    function SplineBasis(knots::Vector{Float64};
                        boundary::Union{Tuple, Nothing}=nothing,
                        degree::Int=3, intercept::Bool=true)
        sorted_knots = sort(knots)
        bound = boundary === nothing ?
                (minimum(sorted_knots) - 1, maximum(sorted_knots) + 1) :
                boundary
        new(sorted_knots, bound, degree, intercept)
    end
end

"""
    basis_matrix(x::AbstractVector, basis::SplineBasis)

Construct cubic spline basis matrix using truncated power basis.
"""
function basis_matrix(x::AbstractVector, basis::SplineBasis)
    n = length(x)
    K = length(basis.knots)
    num_bases = K + basis.degree + 1

    B = zeros(n, num_bases)

    # Polynomial terms
    for j in 0:basis.degree
        B[:, j + 1] = x .^ j
    end

    # Truncated power basis
    for (k, knot) in enumerate(basis.knots)
        B[:, basis.degree + 1 + k] = max.(0, x .- knot) .^ basis.degree
    end

    if !basis.intercept
        B = B[:, 2:end]
    end

    return B
end

"""
    NaturalSplineBasis

Natural cubic spline basis with linear boundary constraints.

From ESL Section 5.2.1: Natural cubic splines are linear beyond the boundary knots,
reducing degrees of freedom from K+4 to K.
"""
struct NaturalSplineBasis
    knots::Vector{Float64}
    boundary::Tuple{Float64, Float64}
    intercept::Bool

    function NaturalSplineBasis(knots::Vector{Float64};
                               boundary::Union{Tuple, Nothing}=nothing,
                               intercept::Bool=true)
        sorted_knots = sort(knots)
        bound = boundary === nothing ?
                (minimum(sorted_knots), maximum(sorted_knots)) :
                boundary
        new(sorted_knots, bound, intercept)
    end
end

"""
    basis_matrix(x::AbstractVector, basis::NaturalSplineBasis)

Construct natural cubic spline basis matrix.
"""
function basis_matrix(x::AbstractVector, basis::NaturalSplineBasis)
    n = length(x)
    K = length(basis.knots)

    if K == 0
        return basis.intercept ? hcat(ones(n), x) : reshape(x, n, 1)
    end

    ξ = basis.knots
    ξ_K = ξ[end]

    # Helper function
    function d_k(x_val, k)
        num = max(0, x_val - ξ[k])^3 - max(0, x_val - ξ_K)^3
        den = ξ_K - ξ[k]
        return den > 0 ? num / den : 0.0
    end

    B = zeros(n, K)
    B[:, 1] .= 1.0
    B[:, 2] = x

    if K > 2
        for k in 1:(K-2)
            for i in 1:n
                B[i, k+2] = d_k(x[i], k) - d_k(x[i], K-1)
            end
        end
    end

    if !basis.intercept
        B = B[:, 2:end]
    end

    return B
end

"""
    SplineModel

Fitted spline regression model.
"""
struct SplineModel
    basis::Union{SplineBasis, NaturalSplineBasis}
    coefficients::Vector{Float64}
    fitted_values::Vector{Float64}
    residuals::Vector{Float64}
    rss::Float64
    df::Int
end

"""
    fit_spline(x::AbstractVector, y::AbstractVector,
              basis::Union{SplineBasis, NaturalSplineBasis})

Fit spline regression by least squares.
"""
function fit_spline(x::AbstractVector, y::AbstractVector,
                   basis::Union{SplineBasis, NaturalSplineBasis})
    B = basis_matrix(x, basis)
    θ = B \ y
    ŷ = B * θ
    residuals = y - ŷ
    rss = sum(residuals .^ 2)

    return SplineModel(basis, θ, ŷ, residuals, rss, size(B, 2))
end

"""
    predict_spline(model::SplineModel, x_new::AbstractVector)

Predict using fitted spline model.
"""
function predict_spline(model::SplineModel, x_new::AbstractVector)
    B_new = basis_matrix(x_new, model.basis)
    return B_new * model.coefficients
end

"""
    select_knots_quantile(x::AbstractVector, num_knots::Int)

Select knot locations at quantiles of x.
"""
function select_knots_quantile(x::AbstractVector, num_knots::Int)
    num_knots == 0 && return Float64[]
    probs = range(0, 1, length=num_knots + 2)[2:end-1]
    return quantile(x, probs)
end

export SplineBasis, NaturalSplineBasis, SplineModel
export basis_matrix, fit_spline, predict_spline, select_knots_quantile
