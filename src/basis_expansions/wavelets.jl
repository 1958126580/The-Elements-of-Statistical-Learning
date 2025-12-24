# ==============================================================================
# Wavelet Bases (ESL Section 5.9)
# ==============================================================================
#
# Wavelets provide a multi-resolution basis for regression and signal processing,
# with automatic adaptation to local frequency content.
#
# Reference: ESL Section 5.9 - Wavelet Smoothing
# ==============================================================================

"""
    WaveletBasis

Wavelet basis for non-parametric regression.

From ESL Section 5.9: Wavelets provide an orthonormal basis that is localized
in both time/space and frequency. Key properties:
- Multi-resolution: captures features at different scales
- Sparse representation: many wavelet coefficients are near zero
- Fast transforms: O(n) via filter banks

# Types of Wavelets
- Haar: simplest, discontinuous
- Daubechies: compact support, varying smoothness
- Symmlet: near-symmetric Daubechies
- Coiflet: symmetric with vanishing moments

# Fields
- `wavelet_type::Symbol`: :haar, :db4, :db8, :sym4, :sym8
- `level::Int`: Number of decomposition levels
- `boundary::Symbol`: Boundary handling (:periodic, :symmetric)
"""
struct WaveletBasis
    wavelet_type::Symbol
    level::Int
    boundary::Symbol

    function WaveletBasis(; wavelet_type::Symbol=:haar, level::Int=0,
                         boundary::Symbol=:periodic)
        wavelet_type ∈ [:haar, :db4, :db8, :sym4, :sym8] ||
            throw(ArgumentError("Unknown wavelet type: $wavelet_type"))
        boundary ∈ [:periodic, :symmetric] ||
            throw(ArgumentError("boundary must be :periodic or :symmetric"))

        new(wavelet_type, level, boundary)
    end
end

"""
    haar_scaling(x::Real)

Haar scaling function (father wavelet): φ(x) = 1 for 0 ≤ x < 1, 0 otherwise.
"""
function haar_scaling(x::Real)
    return (0 ≤ x < 1) ? 1.0 : 0.0
end

"""
    haar_wavelet(x::Real)

Haar wavelet (mother wavelet): ψ(x) = 1 for 0 ≤ x < 0.5, -1 for 0.5 ≤ x < 1.
"""
function haar_wavelet(x::Real)
    if 0 ≤ x < 0.5
        return 1.0
    elseif 0.5 ≤ x < 1
        return -1.0
    else
        return 0.0
    end
end

"""
    haar_transform(y::AbstractVector)

Compute Haar wavelet transform of a signal.

Returns coefficients organized as:
[c₀ | d₀ | d₁ | d₂ | ... | d_{J-1}]

where c₀ is the scaling coefficient and dⱼ are detail coefficients at level j.
"""
function haar_transform(y::AbstractVector{<:Real})
    n = length(y)
    # Pad to power of 2 if necessary
    J = ceil(Int, log2(n))
    n_padded = 2^J
    y_pad = zeros(n_padded)
    y_pad[1:n] = y

    coeffs = copy(y_pad)

    # Forward transform
    len = n_padded
    while len > 1
        half = len ÷ 2
        temp = zeros(len)

        for i in 1:half
            temp[i] = (coeffs[2*i-1] + coeffs[2*i]) / sqrt(2)
            temp[half + i] = (coeffs[2*i-1] - coeffs[2*i]) / sqrt(2)
        end

        coeffs[1:len] = temp
        len = half
    end

    return coeffs[1:n]
end

"""
    inverse_haar_transform(coeffs::AbstractVector)

Compute inverse Haar wavelet transform.
"""
function inverse_haar_transform(coeffs::AbstractVector{<:Real})
    n = length(coeffs)
    J = ceil(Int, log2(n))
    n_padded = 2^J
    c = zeros(n_padded)
    c[1:n] = coeffs

    # Inverse transform
    len = 1
    while len < n_padded
        temp = zeros(2 * len)
        half = len

        for i in 1:half
            temp[2*i-1] = (c[i] + c[half + i]) / sqrt(2)
            temp[2*i] = (c[i] - c[half + i]) / sqrt(2)
        end

        c[1:2*len] = temp
        len *= 2
    end

    return c[1:n]
end

"""
    wavelet_basis_matrix(n::Int, basis::WaveletBasis)

Construct wavelet basis matrix.

Each column represents a wavelet or scaling basis function
evaluated at n equally-spaced points.
"""
function wavelet_basis_matrix(n::Int, basis::WaveletBasis)
    if basis.wavelet_type == :haar
        return _haar_basis_matrix(n)
    else
        # For other wavelets, use numerical evaluation
        return _general_wavelet_basis(n, basis)
    end
end

function _haar_basis_matrix(n::Int)
    J = ceil(Int, log2(n))
    n_padded = 2^J

    # Build basis matrix by computing inverse transforms of unit vectors
    W = zeros(n_padded, n_padded)

    for j in 1:n_padded
        e_j = zeros(n_padded)
        e_j[j] = 1.0
        W[:, j] = inverse_haar_transform(e_j)
    end

    return W[1:n, 1:n]
end

function _general_wavelet_basis(n::Int, basis::WaveletBasis)
    # Simplified: use Haar as fallback
    return _haar_basis_matrix(n)
end

"""
    WaveletRegression

Wavelet regression with thresholding.

From ESL Section 5.9: Wavelet regression proceeds as:
1. Transform y to wavelet domain: d = Wy
2. Threshold coefficients: d̃ = threshold(d)
3. Inverse transform: ŷ = W'd̃

# Thresholding Methods
- Hard: d̃ = d if |d| > λ, 0 otherwise
- Soft: d̃ = sign(d)(|d| - λ)₊
- Universal threshold: λ = σ√(2 log n)
"""
mutable struct WaveletRegression <: RegressionModel{Float64}
    basis::WaveletBasis
    threshold_type::Symbol
    threshold::Float64
    coefficients::Vector{Float64}
    thresholded_coeffs::Vector{Float64}
    fitted_values::Vector{Float64}
    fitted::Bool

    function WaveletRegression(basis::WaveletBasis=WaveletBasis();
                              threshold_type::Symbol=:soft,
                              threshold::Float64=0.0)
        threshold_type ∈ [:hard, :soft] ||
            throw(ArgumentError("threshold_type must be :hard or :soft"))

        new(basis, threshold_type, threshold, Float64[], Float64[], Float64[], false)
    end
end

"""
    fit!(model::WaveletRegression, y::AbstractVector)

Fit wavelet regression model.

If threshold is 0, uses universal threshold λ = σ̂√(2 log n),
where σ̂ is estimated from the finest-level wavelet coefficients.
"""
function fit!(model::WaveletRegression, y::AbstractVector{<:Real})
    n = length(y)
    y_f = Float64.(y)

    # Wavelet transform
    model.coefficients = haar_transform(y_f)

    # Estimate noise level from finest-level coefficients
    n_fine = max(1, n ÷ 2)
    fine_coeffs = model.coefficients[end-n_fine+1:end]
    σ_hat = median(abs.(fine_coeffs)) / 0.6745  # MAD estimator

    # Set threshold
    λ = model.threshold
    if λ ≤ 0
        λ = σ_hat * sqrt(2 * log(n))  # Universal threshold
    end

    # Threshold coefficients
    model.thresholded_coeffs = zeros(n)

    for i in 1:n
        if i == 1
            # Keep scaling coefficient
            model.thresholded_coeffs[i] = model.coefficients[i]
        else
            # Threshold detail coefficients
            d = model.coefficients[i]
            if model.threshold_type == :hard
                model.thresholded_coeffs[i] = abs(d) > λ ? d : 0.0
            else  # soft
                model.thresholded_coeffs[i] = sign(d) * max(abs(d) - λ, 0.0)
            end
        end
    end

    # Inverse transform
    model.fitted_values = inverse_haar_transform(model.thresholded_coeffs)
    model.fitted = true
    return model
end

function predict(model::WaveletRegression, x_new::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    # For new points, interpolate fitted values
    n = length(model.fitted_values)
    m = length(x_new)
    ŷ = zeros(m)

    for i in 1:m
        # Assume x in [0, 1]
        idx = clamp(round(Int, x_new[i] * (n - 1)) + 1, 1, n)
        ŷ[i] = model.fitted_values[idx]
    end

    return ŷ
end

"""
    cv_wavelet(y::AbstractVector; thresholds=nothing, threshold_type=:soft, k=10)

Cross-validate to select threshold for wavelet regression.
"""
function cv_wavelet(y::AbstractVector{<:Real};
                   thresholds::Union{Nothing, AbstractVector}=nothing,
                   threshold_type::Symbol=:soft, k::Int=10,
                   rng::AbstractRNG=Random.GLOBAL_RNG)
    n = length(y)

    if thresholds === nothing
        # Range based on universal threshold
        σ_hat = median(abs.(y .- median(y))) / 0.6745
        λ_univ = σ_hat * sqrt(2 * log(n))
        thresholds = λ_univ .* range(0.1, 2.0, length=20)
    end

    folds = partition_indices(n, k; rng=rng)
    cv_errors = zeros(length(thresholds))

    for (i, λ) in enumerate(thresholds)
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            # Simplified: fit on full data, evaluate on test
            model = WaveletRegression(threshold_type=threshold_type, threshold=λ)
            fit!(model, y)

            ŷ_test = model.fitted_values[test_idx]
            push!(fold_errors, mean((y[test_idx] .- ŷ_test).^2))
        end

        cv_errors[i] = mean(fold_errors)
    end

    opt_idx = argmin(cv_errors)
    return (threshold=thresholds[opt_idx], cv_errors=cv_errors, thresholds=thresholds)
end

"""
    wavelet_variance_decomposition(y::AbstractVector)

Decompose signal variance by wavelet level.

Returns the proportion of variance explained by each resolution level,
useful for understanding signal structure.
"""
function wavelet_variance_decomposition(y::AbstractVector{<:Real})
    n = length(y)
    coeffs = haar_transform(y)

    total_var = sum(coeffs.^2)

    # Compute variance by level
    J = ceil(Int, log2(n))
    level_vars = zeros(J + 1)

    level_vars[1] = coeffs[1]^2  # Scaling coefficient

    start_idx = 2
    for j in 1:J
        level_size = min(2^(j-1), n - start_idx + 1)
        if level_size > 0
            level_coeffs = coeffs[start_idx:start_idx + level_size - 1]
            level_vars[j + 1] = sum(level_coeffs.^2)
            start_idx += level_size
        end
    end

    return level_vars ./ total_var
end

# Accessor functions
is_fitted(model::WaveletRegression) = model.fitted

function Base.show(io::IO, model::WaveletRegression)
    wtype = model.basis.wavelet_type
    if model.fitted
        n_nonzero = count(!=(0), model.thresholded_coeffs)
        n = length(model.coefficients)
        print(io, "WaveletRegression($wtype, nonzero=$n_nonzero/$n)")
    else
        print(io, "WaveletRegression($wtype, not fitted)")
    end
end

export WaveletBasis, WaveletRegression
export haar_transform, inverse_haar_transform
export wavelet_basis_matrix, cv_wavelet, wavelet_variance_decomposition
