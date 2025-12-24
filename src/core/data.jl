# ==============================================================================
# Data Loading and Generation Utilities
# ==============================================================================
#
# This file provides functions to load classic datasets used in ESL and to
# generate synthetic data for experiments.
#
# Many examples in ESL use specific datasets that are available from the
# textbook's website. This module provides synthetic versions and utilities
# to load real data when available.
#
# Reference: ESL uses numerous datasets throughout, including prostate cancer,
# spam, handwritten digits (zip), vowel recognition, and various simulated data.
# ==============================================================================

"""
    DataSet

Container for a dataset with features, targets, and metadata.

# Fields
- `X::Matrix{Float64}`: Feature matrix (n × p)
- `y::Vector`: Target vector
- `feature_names::Vector{String}`: Names of features
- `target_name::String`: Name of target variable
- `description::String`: Dataset description
"""
struct DataSet{T}
    X::Matrix{Float64}
    y::Vector{T}
    feature_names::Vector{String}
    target_name::String
    description::String
end

# ==============================================================================
# Synthetic Data Generators
# ==============================================================================

"""
    generate_regression_data(n::Int, p::Int; noise=1.0, sparsity=0.5,
                            rng=Random.GLOBAL_RNG)

Generate synthetic regression data: y = Xβ + ε

From ESL Section 3.2: This is the standard linear model assumed in
much of the regression theory.

# Arguments
- `n`: Number of samples
- `p`: Number of features
- `noise`: Standard deviation of Gaussian noise
- `sparsity`: Proportion of non-zero coefficients
- `rng`: Random number generator

# Returns
- `(X, y, β)`: Feature matrix, targets, and true coefficients
"""
function generate_regression_data(n::Int, p::Int; noise=1.0, sparsity=0.5,
                                 rng::AbstractRNG=Random.GLOBAL_RNG)
    # Generate features from standard normal
    X = randn(rng, n, p)

    # Generate sparse coefficient vector
    β = zeros(p)
    n_nonzero = max(1, round(Int, p * sparsity))
    nonzero_idx = randperm(rng, p)[1:n_nonzero]
    β[nonzero_idx] = randn(rng, n_nonzero)

    # Generate response
    y = X * β + noise * randn(rng, n)

    return X, y, β
end

"""
    generate_classification_data(n::Int, p::Int, K::Int=2;
                                separation=2.0, rng=Random.GLOBAL_RNG)

Generate synthetic classification data with K Gaussian clusters.

From ESL Section 2.3: The Bayes optimal classifier for Gaussian
class-conditional densities is discussed.

# Arguments
- `n`: Number of samples
- `p`: Number of features
- `K`: Number of classes
- `separation`: Distance between class means
- `rng`: Random number generator

# Returns
- `(X, y, means)`: Feature matrix, class labels, and true class means
"""
function generate_classification_data(n::Int, p::Int, K::Int=2;
                                      separation=2.0,
                                      rng::AbstractRNG=Random.GLOBAL_RNG)
    n_per_class = n ÷ K
    X = zeros(n, p)
    y = zeros(Int, n)

    # Generate class means evenly spread
    means = zeros(K, p)
    for k in 1:K
        angle = 2π * (k-1) / K
        means[k, 1] = separation * cos(angle)
        if p > 1
            means[k, 2] = separation * sin(angle)
        end
    end

    # Generate samples for each class
    idx = 1
    for k in 1:K
        n_k = (k == K) ? (n - (K-1) * n_per_class) : n_per_class
        X[idx:idx+n_k-1, :] = randn(rng, n_k, p) .+ means[k:k, :]
        y[idx:idx+n_k-1] .= k
        idx += n_k
    end

    # Shuffle the data
    perm = randperm(rng, n)
    return X[perm, :], y[perm], means
end

"""
    generate_mixture_data(n::Int; scenario=:simple, rng=Random.GLOBAL_RNG)

Generate the two-class mixture data from ESL Figure 2.1.

From ESL Section 2.3.3: This dataset has two classes, each a mixture
of Gaussians, making linear boundaries suboptimal.

# Arguments
- `n`: Number of samples
- `scenario`: Data complexity (:simple, :moderate, :complex)
- `rng`: Random number generator

# Returns
- `(X, y)`: Feature matrix (n × 2) and class labels (0 or 1)
"""
function generate_mixture_data(n::Int; scenario=:simple,
                              rng::AbstractRNG=Random.GLOBAL_RNG)
    n1 = n ÷ 2
    n2 = n - n1

    if scenario == :simple
        # Simple two-Gaussian mixture (like ESL Figure 2.1)
        # Class 0: 10 Gaussian clusters
        # Class 1: 10 Gaussian clusters
        n_centers = 10

        # Generate cluster centers
        centers0 = randn(rng, n_centers, 2)
        centers1 = randn(rng, n_centers, 2) .+ [1.0 0.5]

        # Generate points for class 0
        X0 = zeros(n1, 2)
        for i in 1:n1
            center = centers0[rand(rng, 1:n_centers), :]
            X0[i, :] = center .+ 0.2 * randn(rng, 2)'
        end

        # Generate points for class 1
        X1 = zeros(n2, 2)
        for i in 1:n2
            center = centers1[rand(rng, 1:n_centers), :]
            X1[i, :] = center .+ 0.2 * randn(rng, 2)'
        end

    elseif scenario == :moderate
        # More overlapping Gaussians
        centers0 = randn(rng, 10, 2) .* 1.5
        centers1 = randn(rng, 10, 2) .* 1.5 .+ [0.5 0.3]

        X0 = zeros(n1, 2)
        for i in 1:n1
            center = centers0[rand(rng, 1:10), :]
            X0[i, :] = center .+ 0.3 * randn(rng, 2)'
        end

        X1 = zeros(n2, 2)
        for i in 1:n2
            center = centers1[rand(rng, 1:10), :]
            X1[i, :] = center .+ 0.3 * randn(rng, 2)'
        end

    else  # :complex
        # Highly overlapping with more spread
        centers0 = randn(rng, 15, 2) .* 2.0
        centers1 = randn(rng, 15, 2) .* 2.0 .+ [0.3 0.2]

        X0 = zeros(n1, 2)
        for i in 1:n1
            center = centers0[rand(rng, 1:15), :]
            X0[i, :] = center .+ 0.4 * randn(rng, 2)'
        end

        X1 = zeros(n2, 2)
        for i in 1:n2
            center = centers1[rand(rng, 1:15), :]
            X1[i, :] = center .+ 0.4 * randn(rng, 2)'
        end
    end

    X = vcat(X0, X1)
    y = vcat(zeros(Int, n1), ones(Int, n2))

    # Shuffle
    perm = randperm(rng, n)
    return X[perm, :], y[perm]
end

"""
    generate_nonlinear_data(n::Int; noise=0.3, rng=Random.GLOBAL_RNG)

Generate synthetic data with nonlinear decision boundary.

Creates a dataset where the optimal boundary is nonlinear,
useful for demonstrating methods like kernel SVMs and neural networks.

# Arguments
- `n`: Number of samples
- `noise`: Noise level
- `rng`: Random number generator

# Returns
- `(X, y)`: Feature matrix and class labels
"""
function generate_nonlinear_data(n::Int; noise=0.3,
                                rng::AbstractRNG=Random.GLOBAL_RNG)
    # Generate XOR-like pattern
    n_per_quad = n ÷ 4

    X = zeros(n, 2)
    y = zeros(Int, n)

    idx = 1
    for (cx, cy, label) in [(0.5, 0.5, 1), (-0.5, -0.5, 1),
                            (0.5, -0.5, 0), (-0.5, 0.5, 0)]
        n_k = (idx == 4) ? (n - 3*n_per_quad) : n_per_quad
        X[idx:idx+n_k-1, 1] = cx .+ noise * randn(rng, n_k)
        X[idx:idx+n_k-1, 2] = cy .+ noise * randn(rng, n_k)
        y[idx:idx+n_k-1] .= label
        idx += n_k
    end

    perm = randperm(rng, n)
    return X[perm, :], y[perm]
end

"""
    generate_spiral_data(n::Int; noise=0.1, rng=Random.GLOBAL_RNG)

Generate two interleaved spiral classes.

This is a classic nonlinear classification problem that requires
complex decision boundaries.

# Arguments
- `n`: Number of samples
- `noise`: Noise level
- `rng`: Random number generator

# Returns
- `(X, y)`: Feature matrix and class labels
"""
function generate_spiral_data(n::Int; noise=0.1,
                             rng::AbstractRNG=Random.GLOBAL_RNG)
    n_per_class = n ÷ 2

    # Generate spiral for class 0
    θ0 = range(0, 3π, length=n_per_class)
    r0 = θ0 / (3π)
    X0 = hcat(r0 .* cos.(θ0), r0 .* sin.(θ0))
    X0 .+= noise * randn(rng, n_per_class, 2)

    # Generate spiral for class 1 (rotated by π)
    n1 = n - n_per_class
    θ1 = range(0, 3π, length=n1)
    r1 = θ1 / (3π)
    X1 = hcat(r1 .* cos.(θ1 .+ π), r1 .* sin.(θ1 .+ π))
    X1 .+= noise * randn(rng, n1, 2)

    X = vcat(X0, X1)
    y = vcat(zeros(Int, n_per_class), ones(Int, n1))

    perm = randperm(rng, n)
    return X[perm, :], y[perm]
end

"""
    generate_moon_data(n::Int; noise=0.1, rng=Random.GLOBAL_RNG)

Generate two interleaved half-moon classes.

Another classic nonlinear classification problem.

# Arguments
- `n`: Number of samples
- `noise`: Noise level
- `rng`: Random number generator

# Returns
- `(X, y)`: Feature matrix and class labels
"""
function generate_moon_data(n::Int; noise=0.1,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n_per_class = n ÷ 2

    # Upper moon
    θ_upper = range(0, π, length=n_per_class)
    X_upper = hcat(cos.(θ_upper), sin.(θ_upper))

    # Lower moon (shifted)
    n1 = n - n_per_class
    θ_lower = range(0, π, length=n1)
    X_lower = hcat(1 .- cos.(θ_lower), 0.5 .- sin.(θ_lower))

    X = vcat(X_upper, X_lower) .+ noise * randn(rng, n, 2)
    y = vcat(zeros(Int, n_per_class), ones(Int, n1))

    perm = randperm(rng, n)
    return X[perm, :], y[perm]
end

# ==============================================================================
# Regression Data Generators
# ==============================================================================

"""
    generate_polynomial_data(n::Int; degree=3, noise=0.5,
                            rng=Random.GLOBAL_RNG)

Generate data with polynomial relationship.

From ESL Section 5.1: Polynomial regression is discussed as a basic
form of basis expansion.

# Arguments
- `n`: Number of samples
- `degree`: Polynomial degree
- `noise`: Noise standard deviation
- `rng`: Random number generator

# Returns
- `(x, y)`: Feature vector and response
"""
function generate_polynomial_data(n::Int; degree=3, noise=0.5,
                                 rng::AbstractRNG=Random.GLOBAL_RNG)
    x = sort(2 * rand(rng, n) .- 1)  # Uniform on [-1, 1]

    # Generate random polynomial coefficients
    coeffs = randn(rng, degree + 1)
    y = zeros(n)
    for (i, c) in enumerate(coeffs)
        y .+= c * x.^(i-1)
    end
    y .+= noise * randn(rng, n)

    return x, y
end

"""
    generate_sinusoidal_data(n::Int; periods=2, noise=0.3,
                            rng=Random.GLOBAL_RNG)

Generate data with sinusoidal pattern.

# Arguments
- `n`: Number of samples
- `periods`: Number of periods in the data range
- `noise`: Noise standard deviation
- `rng`: Random number generator

# Returns
- `(x, y)`: Feature vector and response
"""
function generate_sinusoidal_data(n::Int; periods=2, noise=0.3,
                                 rng::AbstractRNG=Random.GLOBAL_RNG)
    x = sort(rand(rng, n))
    y = sin.(2π * periods * x) + noise * randn(rng, n)
    return x, y
end

"""
    generate_step_function_data(n::Int; n_steps=3, noise=0.2,
                               rng=Random.GLOBAL_RNG)

Generate data with step function pattern.

From ESL Section 5.2: Piecewise constant (step) functions are the
simplest form of adaptive basis functions.

# Arguments
- `n`: Number of samples
- `n_steps`: Number of steps
- `noise`: Noise standard deviation
- `rng`: Random number generator

# Returns
- `(x, y, knots)`: Feature vector, response, and step locations
"""
function generate_step_function_data(n::Int; n_steps=3, noise=0.2,
                                    rng::AbstractRNG=Random.GLOBAL_RNG)
    x = sort(rand(rng, n))
    knots = range(0, 1, length=n_steps+1)[2:end-1]
    levels = randn(rng, n_steps)

    y = zeros(n)
    for i in 1:n
        step = 1
        for k in knots
            if x[i] > k
                step += 1
            end
        end
        y[i] = levels[step]
    end
    y .+= noise * randn(rng, n)

    return x, y, collect(knots)
end

# ==============================================================================
# ESL Textbook Datasets (Synthetic Versions)
# ==============================================================================

"""
    load_prostate(; rng=Random.GLOBAL_RNG)

Generate synthetic prostate cancer data similar to ESL Table 3.1.

From ESL Section 3.2.1: The prostate cancer dataset has 97 observations
and 8 predictors used to predict log prostate-specific antigen (lpsa).

# Returns
- `DataSet` with features and target
"""
function load_prostate(; rng::AbstractRNG=Random.GLOBAL_RNG)
    n = 97
    p = 8

    # Feature names from ESL Table 3.1
    feature_names = ["lcavol", "lweight", "age", "lbph", "svi",
                     "lcp", "gleason", "pgg45"]

    # Generate correlated features similar to prostate data
    Σ = zeros(p, p)
    for i in 1:p, j in 1:p
        Σ[i,j] = 0.5^abs(i-j)
    end
    L = cholesky(Σ).L

    X_raw = randn(rng, n, p) * L'

    # Transform features to be more realistic
    X = zeros(n, p)
    X[:, 1] = X_raw[:, 1] .* 1.5 .+ 1.5  # lcavol: log cancer volume
    X[:, 2] = X_raw[:, 2] .* 0.5 .+ 3.5  # lweight: log weight
    X[:, 3] = X_raw[:, 3] .* 7 .+ 64     # age
    X[:, 4] = X_raw[:, 4] .* 1.5 .+ 0.5  # lbph: log benign prostatic hyperplasia
    X[:, 5] = (X_raw[:, 5] .> 0)         # svi: seminal vesicle invasion (binary)
    X[:, 6] = X_raw[:, 6] .* 1.5 .- 0.5  # lcp: log capsular penetration
    X[:, 7] = round.(X_raw[:, 7] .+ 6.5) # gleason: Gleason score
    X[:, 8] = X_raw[:, 8] .* 25 .+ 25    # pgg45: percentage Gleason 4 or 5

    # Generate response based on ESL estimated coefficients
    β = [0.57, 0.61, -0.02, 0.14, 0.30, -0.02, 0.05, 0.08]
    y = X * β .+ 2.5 .+ 0.7 * randn(rng, n)

    return DataSet(X, y, feature_names, "lpsa",
        "Synthetic prostate cancer data modeled on ESL Table 3.1")
end

"""
    load_spam(; n=4601, rng=Random.GLOBAL_RNG)

Generate synthetic spam dataset similar to ESL spam data.

From ESL Section 9.1.2: The spam dataset has 4601 emails characterized
by 57 features representing word and character frequencies.

# Arguments
- `n`: Number of samples
- `rng`: Random number generator

# Returns
- `DataSet` with features and binary class labels
"""
function load_spam(; n=4601, rng::AbstractRNG=Random.GLOBAL_RNG)
    p = 57

    # Generate feature names (simplified)
    feature_names = vcat(
        ["word_$i" for i in 1:48],
        ["char_$i" for i in 1:6],
        ["capital_run_avg", "capital_run_longest", "capital_run_total"]
    )

    # Generate features with class-dependent distributions
    n_spam = n ÷ 2
    n_ham = n - n_spam

    # Spam emails: higher frequencies of certain words
    X_spam = abs.(randn(rng, n_spam, p))
    X_spam[:, 1:10] .*= 2.0  # Spam-related words more frequent

    # Ham emails: lower frequencies
    X_ham = abs.(randn(rng, n_ham, p)) .* 0.5

    X = vcat(X_spam, X_ham)
    y = vcat(ones(Int, n_spam), zeros(Int, n_ham))

    # Shuffle
    perm = randperm(rng, n)
    X = X[perm, :]
    y = y[perm]

    return DataSet(X, y, feature_names, "spam",
        "Synthetic spam classification data modeled on ESL spam dataset")
end

"""
    load_zip(; n=7291, rng=Random.GLOBAL_RNG)

Generate synthetic handwritten digits data similar to ESL zip code data.

From ESL Section 11.1: The zip code dataset contains handwritten digits
as 16×16 grayscale images (256 features).

# Arguments
- `n`: Number of samples
- `rng`: Random number generator

# Returns
- `DataSet` with features (256-dim) and digit labels (0-9)
"""
function load_zip(; n=7291, rng::AbstractRNG=Random.GLOBAL_RNG)
    p = 256  # 16x16 images

    feature_names = ["pixel_$i" for i in 1:p]

    # Generate digit-specific patterns
    n_per_digit = n ÷ 10
    X = zeros(n, p)
    y = zeros(Int, n)

    idx = 1
    for d in 0:9
        n_d = (d == 9) ? (n - 9*n_per_digit) : n_per_digit

        # Create a simple pattern for each digit
        template = zeros(16, 16)
        # Simple digit patterns (very simplified)
        if d == 0
            template[4:13, 4:13] .= 1.0
            template[6:11, 6:11] .= 0.0
        elseif d == 1
            template[3:14, 8:9] .= 1.0
        elseif d == 2
            template[4:6, 4:12] .= 1.0
            template[7:9, 10:12] .= 1.0
            template[10:12, 4:12] .= 1.0
        # Add more patterns as needed...
        else
            # Random pattern for other digits
            template .= 0.3 * rand(rng, 16, 16)
            template[5:12, 5:12] .= rand(rng)
        end

        for i in 1:n_d
            noisy_template = template .+ 0.3 * randn(rng, 16, 16)
            X[idx, :] = vec(noisy_template)
            y[idx] = d
            idx += 1
        end
    end

    # Normalize to [0, 1]
    X = clamp.(X, 0, 1)

    # Shuffle
    perm = randperm(rng, n)
    X = X[perm, :]
    y = y[perm]

    return DataSet(X, y, feature_names, "digit",
        "Synthetic handwritten digit data modeled on ESL zip code dataset")
end

"""
    load_vowel(; rng=Random.GLOBAL_RNG)

Generate synthetic vowel recognition data similar to ESL vowel data.

From ESL Section 5.2.3: The vowel dataset has 528 training and 462 test
samples with 10 features for classifying 11 vowel sounds.

# Returns
- `DataSet` with features and vowel class labels
"""
function load_vowel(; rng::AbstractRNG=Random.GLOBAL_RNG)
    n_train = 528
    n_test = 462
    n = n_train + n_test
    p = 10
    K = 11  # 11 vowel classes

    feature_names = ["feature_$i" for i in 1:p]

    # Generate class means
    means = randn(rng, K, p) .* 2

    n_per_class = n ÷ K
    X = zeros(n, p)
    y = zeros(Int, n)

    idx = 1
    for k in 1:K
        n_k = (k == K) ? (n - (K-1)*n_per_class) : n_per_class
        X[idx:idx+n_k-1, :] = randn(rng, n_k, p) .+ means[k:k, :]
        y[idx:idx+n_k-1] .= k
        idx += n_k
    end

    perm = randperm(rng, n)
    X = X[perm, :]
    y = y[perm]

    return DataSet(X, y, feature_names, "vowel",
        "Synthetic vowel recognition data modeled on ESL vowel dataset")
end

"""
    load_ozone(; rng=Random.GLOBAL_RNG)

Generate synthetic ozone data similar to ESL ozone data.

From ESL Section 9.1.1: The ozone dataset predicts ozone concentration
from meteorological measurements.

# Returns
- `DataSet` with features and ozone levels
"""
function load_ozone(; rng::AbstractRNG=Random.GLOBAL_RNG)
    n = 330
    p = 3

    feature_names = ["radiation", "temperature", "wind"]

    # Generate correlated meteorological features
    Σ = [1.0 0.5 -0.3;
         0.5 1.0 -0.2;
         -0.3 -0.2 1.0]
    L = cholesky(Σ).L

    X_raw = randn(rng, n, p) * L'

    # Transform to realistic ranges
    X = zeros(n, p)
    X[:, 1] = exp.(X_raw[:, 1]) .* 50  # radiation
    X[:, 2] = X_raw[:, 2] .* 10 .+ 70  # temperature (Fahrenheit)
    X[:, 3] = exp.(X_raw[:, 3] .* 0.5) .* 5  # wind speed

    # Ozone is nonlinear function of predictors
    y = 10 .+ 0.1 .* X[:, 1] .+
        2 .* (X[:, 2] .- 65).^2 ./ 100 .-
        5 .* log.(X[:, 3] .+ 1) .+
        5 .* randn(rng, n)
    y = max.(y, 1)  # Ozone must be positive

    return DataSet(X, y, feature_names, "ozone",
        "Synthetic ozone data modeled on ESL ozone dataset")
end

"""
    load_bone(; rng=Random.GLOBAL_RNG)

Generate synthetic bone mineral density data similar to ESL bone data.

From ESL Section 5.4: The bone mineral density dataset shows spinal
bone mineral density vs age for males and females.

# Returns
- `DataSet` with age, gender, and bone density
"""
function load_bone(; rng::AbstractRNG=Random.GLOBAL_RNG)
    n = 485
    n_male = n ÷ 2
    n_female = n - n_male

    # Male data
    age_male = 10 .+ 15 .* rand(rng, n_male)
    bmd_male = 0.8 .+ 0.02 .* (age_male .- 10) .-
               0.001 .* (age_male .- 18).^2 .+
               0.05 .* randn(rng, n_male)

    # Female data
    age_female = 10 .+ 15 .* rand(rng, n_female)
    bmd_female = 0.75 .+ 0.025 .* (age_female .- 10) .-
                 0.0015 .* (age_female .- 16).^2 .+
                 0.06 .* randn(rng, n_female)

    X = hcat(
        vcat(age_male, age_female),
        vcat(ones(n_male), zeros(n_female))  # 1 = male, 0 = female
    )
    y = vcat(bmd_male, bmd_female)

    perm = randperm(rng, n)
    X = X[perm, :]
    y = y[perm]

    return DataSet(X, y, ["age", "gender"], "spnbmd",
        "Synthetic bone mineral density data modeled on ESL bone dataset")
end

"""
    load_galaxy(; rng=Random.GLOBAL_RNG)

Generate synthetic galaxy velocity data.

From ESL Section 6.1: The galaxy data shows angular velocity vs position.

# Returns
- `DataSet` with position and velocity
"""
function load_galaxy(; rng::AbstractRNG=Random.GLOBAL_RNG)
    n = 82

    # Position along the galaxy
    x = sort(20 .* rand(rng, n) .+ 1)

    # Nonlinear velocity profile with structure
    y = 19000 .+ 4000 .* sin.(x .* 0.3) .+
        2000 .* exp.(-(x .- 10).^2 ./ 10) .+
        500 .* randn(rng, n)

    X = reshape(x, n, 1)

    return DataSet(X, y, ["position"], "velocity",
        "Synthetic galaxy velocity data modeled on ESL galaxy dataset")
end

"""
    load_phoneme(; rng=Random.GLOBAL_RNG)

Generate synthetic phoneme data.

From ESL Section 5.2.3: The phoneme dataset has 256 log-periodogram
frequencies for classifying between 'aa' and 'ao' phonemes.

# Returns
- `DataSet` with features and phoneme class labels
"""
function load_phoneme(; rng::AbstractRNG=Random.GLOBAL_RNG)
    n = 4509
    p = 256

    feature_names = ["freq_$i" for i in 1:p]

    n_aa = n ÷ 2
    n_ao = n - n_aa

    # Generate spectral profiles for each phoneme
    freq = range(0, π, length=p)

    # "aa" phoneme pattern
    pattern_aa = sin.(2 .* freq) .+ 0.5 .* sin.(4 .* freq)
    X_aa = repeat(pattern_aa', n_aa, 1) .+ 0.5 .* randn(rng, n_aa, p)

    # "ao" phoneme pattern
    pattern_ao = sin.(3 .* freq) .+ 0.3 .* sin.(6 .* freq)
    X_ao = repeat(pattern_ao', n_ao, 1) .+ 0.5 .* randn(rng, n_ao, p)

    X = vcat(X_aa, X_ao)
    y = vcat(ones(Int, n_aa), zeros(Int, n_ao))  # 1 = aa, 0 = ao

    perm = randperm(rng, n)
    X = X[perm, :]
    y = y[perm]

    return DataSet(X, y, feature_names, "phoneme",
        "Synthetic phoneme data modeled on ESL phoneme dataset")
end

# ==============================================================================
# Data Splitting Utilities
# ==============================================================================

"""
    train_test_split(X::AbstractMatrix, y::AbstractVector;
                    test_ratio=0.2, shuffle=true, rng=Random.GLOBAL_RNG)

Split data into training and test sets.

# Arguments
- `X`: Feature matrix
- `y`: Target vector
- `test_ratio`: Proportion for test set
- `shuffle`: Whether to shuffle before splitting
- `rng`: Random number generator

# Returns
- `(X_train, X_test, y_train, y_test)`
"""
function train_test_split(X::AbstractMatrix, y::AbstractVector;
                         test_ratio=0.2, shuffle=true,
                         rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    @assert length(y) == n "X and y must have same number of samples"

    n_test = round(Int, n * test_ratio)
    n_train = n - n_test

    if shuffle
        perm = randperm(rng, n)
    else
        perm = 1:n
    end

    train_idx = perm[1:n_train]
    test_idx = perm[n_train+1:end]

    return X[train_idx, :], X[test_idx, :], y[train_idx], y[test_idx]
end

"""
    train_test_split(data::DataSet; test_ratio=0.2, shuffle=true,
                    rng=Random.GLOBAL_RNG)

Split a DataSet into training and test sets.

# Returns
- `(train_data, test_data)`: Two DataSet objects
"""
function train_test_split(data::DataSet; test_ratio=0.2, shuffle=true,
                         rng::AbstractRNG=Random.GLOBAL_RNG)
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y;
        test_ratio=test_ratio, shuffle=shuffle, rng=rng
    )

    train_data = DataSet(X_train, y_train, data.feature_names,
                        data.target_name, data.description)
    test_data = DataSet(X_test, y_test, data.feature_names,
                       data.target_name, data.description)

    return train_data, test_data
end
