# ==============================================================================
# Polynomial Basis Expansions (ESL Section 5.1)
# ==============================================================================

"""
    PolynomialBasis

Polynomial basis functions for regression.

From ESL Section 5.1: A polynomial representation using powers of x up to degree M.
"""
struct PolynomialBasis
    degree::Int
    include_intercept::Bool

    PolynomialBasis(degree::Int; include_intercept::Bool=true) =
        new(degree, include_intercept)
end

"""
    transform(basis::PolynomialBasis, x::AbstractVector)

Create polynomial basis matrix.
"""
function transform(basis::PolynomialBasis, x::AbstractVector)
    n = length(x)
    start_deg = basis.include_intercept ? 0 : 1
    num_cols = basis.degree - start_deg + 1

    B = zeros(n, num_cols)
    for (col, d) in enumerate(start_deg:basis.degree)
        B[:, col] = x .^ d
    end
    return B
end

"""
    fit_polynomial(x::AbstractVector, y::AbstractVector, degree::Int)

Fit polynomial regression.
"""
function fit_polynomial(x::AbstractVector, y::AbstractVector, degree::Int)
    basis = PolynomialBasis(degree)
    B = transform(basis, x)
    coeffs = B \ y
    return (basis=basis, coefficients=coeffs)
end

export PolynomialBasis, transform, fit_polynomial
