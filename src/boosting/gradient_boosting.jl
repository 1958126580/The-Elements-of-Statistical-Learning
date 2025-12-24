# ==============================================================================
# Gradient Boosting (ESL Section 10.10)
# ==============================================================================
#
# Gradient boosting performs gradient descent in function space, iteratively
# fitting weak learners to pseudo-residuals (negative gradients of the loss).
#
# Reference: ESL Section 10.10 - Numerical Optimization via Gradient Boosting
#            ESL Algorithm 10.3 - Gradient Boosting for Regression
#            ESL Algorithm 10.4 - Gradient Boosting for Classification
# ==============================================================================

"""
    AbstractGradientBoostingLoss

Abstract type for loss functions used in gradient boosting.

Each loss function must implement:
- `loss(L, y, f)`: Compute loss L(y, f)
- `negative_gradient(L, y, f)`: Compute -∂L(y,f)/∂f (pseudo-residuals)
- `initial_value(L, y)`: Compute initial constant prediction f₀(x)
"""
abstract type AbstractGradientBoostingLoss end

# ==============================================================================
# Loss Functions for Regression
# ==============================================================================

"""
    GBSquaredLoss <: AbstractGradientBoostingLoss

Squared error loss: L(y, f) = (y - f)²/2

From ESL Section 10.6: The standard L2 loss for regression.
Negative gradient: -(∂L/∂f) = y - f (residuals)
"""
struct GBSquaredLoss <: AbstractGradientBoostingLoss end

loss(::GBSquaredLoss, y::Real, f::Real) = 0.5 * (y - f)^2
negative_gradient(::GBSquaredLoss, y::Real, f::Real) = y - f
initial_value(::GBSquaredLoss, y::AbstractVector{<:Real}) = mean(y)

"""
    GBAbsoluteLoss <: AbstractGradientBoostingLoss

Absolute error loss: L(y, f) = |y - f|

From ESL Section 10.6: Robust to outliers, corresponds to median regression.
Negative gradient: -(∂L/∂f) = sign(y - f)
"""
struct GBAbsoluteLoss <: AbstractGradientBoostingLoss end

loss(::GBAbsoluteLoss, y::Real, f::Real) = abs(y - f)
negative_gradient(::GBAbsoluteLoss, y::Real, f::Real) = sign(y - f)
initial_value(::GBAbsoluteLoss, y::AbstractVector{<:Real}) = median(y)

"""
    GBHuberLoss <: AbstractGradientBoostingLoss

Huber loss: combines squared and absolute error.

L(y, f) = {
    (y - f)²/2           if |y - f| ≤ δ
    δ(|y - f| - δ/2)     if |y - f| > δ
}

From ESL Section 10.6: Robust to outliers while being differentiable.

# Fields
- `δ::Float64`: Threshold for transition between squared and absolute loss
"""
struct GBHuberLoss <: AbstractGradientBoostingLoss
    δ::Float64
    GBHuberLoss(δ::Real=1.0) = new(Float64(δ))
end

function loss(L::GBHuberLoss, y::Real, f::Real)
    r = abs(y - f)
    return r ≤ L.δ ? 0.5 * r^2 : L.δ * (r - 0.5 * L.δ)
end

function negative_gradient(L::GBHuberLoss, y::Real, f::Real)
    r = y - f
    return abs(r) ≤ L.δ ? r : L.δ * sign(r)
end

initial_value(::GBHuberLoss, y::AbstractVector{<:Real}) = mean(y)

# ==============================================================================
# Loss Functions for Classification
# ==============================================================================

"""
    GBDevianceLoss <: AbstractGradientBoostingLoss

Binomial deviance (negative log-likelihood) for binary classification.

L(y, f) = log(1 + exp(-2yf))  where y ∈ {-1, 1}

From ESL Section 10.5: Corresponds to logistic regression.
The model outputs log-odds, probability is p(x) = 1/(1 + exp(-2f(x)))
"""
struct GBDevianceLoss <: AbstractGradientBoostingLoss end

function loss(::GBDevianceLoss, y::Real, f::Real)
    # y ∈ {-1, 1}, f is log-odds
    return log(1.0 + exp(-2.0 * y * f))
end

function negative_gradient(::GBDevianceLoss, y::Real, f::Real)
    # Negative gradient = 2y / (1 + exp(2yf))
    return 2.0 * y / (1.0 + exp(2.0 * y * f))
end

function initial_value(::GBDevianceLoss, y::AbstractVector{<:Real})
    # Initial value is log-odds of positive class
    # y should be encoded as -1, 1
    p_pos = mean(y .== 1)
    p_pos = clamp(p_pos, 1e-15, 1 - 1e-15)  # Numerical stability
    return 0.5 * log(p_pos / (1 - p_pos))
end

"""
    GBExponentialLoss <: AbstractGradientBoostingLoss

Exponential loss: L(y, f) = exp(-yf) where y ∈ {-1, 1}

From ESL Section 10.4: The loss function underlying AdaBoost.
More sensitive to outliers than deviance.
"""
struct GBExponentialLoss <: AbstractGradientBoostingLoss end

loss(::GBExponentialLoss, y::Real, f::Real) = exp(-y * f)
negative_gradient(::GBExponentialLoss, y::Real, f::Real) = y * exp(-y * f)
initial_value(::GBExponentialLoss, y::AbstractVector{<:Real}) = 0.0

# ==============================================================================
# Simple Regression Tree for Gradient Boosting
# ==============================================================================

"""
    GBTreeNode

Node in a gradient boosting regression tree.

# Fields
- `is_leaf::Bool`: Whether this is a leaf node
- `value::Float64`: Prediction value (for leaf nodes)
- `feature::Int`: Split feature index (for internal nodes)
- `threshold::Float64`: Split threshold (for internal nodes)
- `left::Union{GBTreeNode, Nothing}`: Left child
- `right::Union{GBTreeNode, Nothing}`: Right child
"""
mutable struct GBTreeNode
    is_leaf::Bool
    value::Float64
    feature::Int
    threshold::Float64
    left::Union{GBTreeNode, Nothing}
    right::Union{GBTreeNode, Nothing}
end

# Leaf node constructor
GBTreeNode(value::Float64) = GBTreeNode(true, value, 0, 0.0, nothing, nothing)

# Internal node constructor
GBTreeNode(feature::Int, threshold::Float64, left::GBTreeNode, right::GBTreeNode) =
    GBTreeNode(false, 0.0, feature, threshold, left, right)

"""
    GBRegressionTree

Simple regression tree for gradient boosting.

From ESL Section 10.9: Trees used in boosting are typically small (depth 2-8),
trading individual tree accuracy for ensemble performance.

# Fields
- `max_depth::Int`: Maximum tree depth
- `min_samples_split::Int`: Minimum samples required to split
- `min_samples_leaf::Int`: Minimum samples required in a leaf
- `min_impurity_decrease::Float64`: Minimum impurity decrease for split
- `root::Union{GBTreeNode, Nothing}`: Root node of fitted tree
"""
mutable struct GBRegressionTree
    max_depth::Int
    min_samples_split::Int
    min_samples_leaf::Int
    min_impurity_decrease::Float64
    root::Union{GBTreeNode, Nothing}

    function GBRegressionTree(; max_depth::Int=3,
                              min_samples_split::Int=2,
                              min_samples_leaf::Int=1,
                              min_impurity_decrease::Float64=0.0)
        new(max_depth, min_samples_split, min_samples_leaf,
            min_impurity_decrease, nothing)
    end
end

"""
    fit_tree!(tree::GBRegressionTree, X::AbstractMatrix, y::AbstractVector)

Fit regression tree to data using greedy CART algorithm.
"""
function fit_tree!(tree::GBRegressionTree, X::AbstractMatrix{<:Real},
                   y::AbstractVector{<:Real})
    tree.root = build_tree(X, y, 1, tree.max_depth,
                          tree.min_samples_split, tree.min_samples_leaf,
                          tree.min_impurity_decrease)
    return tree
end

"""
    build_tree(X, y, depth, max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease)

Recursively build regression tree using greedy algorithm.
"""
function build_tree(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real},
                   depth::Int, max_depth::Int,
                   min_samples_split::Int, min_samples_leaf::Int,
                   min_impurity_decrease::Float64)
    n_samples = length(y)

    # Create leaf if stopping criteria met
    if depth >= max_depth || n_samples < min_samples_split
        return GBTreeNode(mean(y))
    end

    # Find best split
    best_feature = 0
    best_threshold = 0.0
    best_impurity = Inf
    best_left_idx = Int[]
    best_right_idx = Int[]

    current_impurity = variance_impurity(y)

    n_features = size(X, 2)
    for feature in 1:n_features
        # Get unique thresholds for this feature
        thresholds = unique(X[:, feature])

        for threshold in thresholds
            left_idx = findall(X[:, feature] .<= threshold)
            right_idx = findall(X[:, feature] .> threshold)

            # Skip if split doesn't satisfy minimum samples
            if length(left_idx) < min_samples_leaf || length(right_idx) < min_samples_leaf
                continue
            end

            # Compute weighted impurity
            left_impurity = variance_impurity(y[left_idx])
            right_impurity = variance_impurity(y[right_idx])

            n_left = length(left_idx)
            n_right = length(right_idx)
            weighted_impurity = (n_left * left_impurity + n_right * right_impurity) / n_samples

            # Check if this is the best split
            if weighted_impurity < best_impurity
                impurity_decrease = current_impurity - weighted_impurity
                if impurity_decrease >= min_impurity_decrease
                    best_impurity = weighted_impurity
                    best_feature = feature
                    best_threshold = threshold
                    best_left_idx = left_idx
                    best_right_idx = right_idx
                end
            end
        end
    end

    # Create leaf if no valid split found
    if best_feature == 0
        return GBTreeNode(mean(y))
    end

    # Recursively build left and right subtrees
    left_child = build_tree(X[best_left_idx, :], y[best_left_idx],
                           depth + 1, max_depth, min_samples_split,
                           min_samples_leaf, min_impurity_decrease)
    right_child = build_tree(X[best_right_idx, :], y[best_right_idx],
                            depth + 1, max_depth, min_samples_split,
                            min_samples_leaf, min_impurity_decrease)

    return GBTreeNode(best_feature, best_threshold, left_child, right_child)
end

"""
    variance_impurity(y::AbstractVector)

Compute variance as impurity measure for regression.
"""
function variance_impurity(y::AbstractVector{<:Real})
    return isempty(y) ? 0.0 : var(y, corrected=false)
end

"""
    predict_tree(tree::GBRegressionTree, X::AbstractMatrix)

Make predictions using fitted regression tree.
"""
function predict_tree(tree::GBRegressionTree, X::AbstractMatrix{<:Real})
    tree.root === nothing && throw(ErrorException("Tree must be fitted first"))
    return [predict_node(tree.root, X[i, :]) for i in 1:size(X, 1)]
end

"""
    predict_node(node::GBTreeNode, x::AbstractVector)

Predict single instance by traversing tree.
"""
function predict_node(node::GBTreeNode, x::AbstractVector{<:Real})
    if node.is_leaf
        return node.value
    else
        if x[node.feature] <= node.threshold
            return predict_node(node.left, x)
        else
            return predict_node(node.right, x)
        end
    end
end

# ==============================================================================
# Gradient Boosting Regressor
# ==============================================================================

"""
    GradientBoostingRegressor <: RegressionModel{Float64}

Gradient boosting for regression.

From ESL Section 10.10 and Algorithm 10.3:
Builds an additive model f(x) = ∑ᵐ ρₘhₘ(x) by sequentially fitting
weak learners to the negative gradient of the loss function.

The algorithm:
1. Initialize f₀(x) with a constant
2. For m = 1 to M:
   a. Compute pseudo-residuals rᵢₘ = -∂L(yᵢ, f(xᵢ))/∂f evaluated at f = fₘ₋₁
   b. Fit weak learner hₘ to {(xᵢ, rᵢₘ)}
   c. Find optimal step size ρₘ (line search)
   d. Update fₘ(x) = fₘ₋₁(x) + ν·ρₘhₘ(x) where ν is learning rate

# Properties
- Performs numerical optimization in function space
- Robust to outliers (with appropriate loss)
- Handles mixed variable types naturally
- Resistant to overfitting with proper regularization

# Fields
- `loss::AbstractGradientBoostingLoss`: Loss function to minimize
- `n_estimators::Int`: Number of boosting iterations
- `learning_rate::Float64`: Shrinkage parameter ν (0 < ν ≤ 1)
- `max_depth::Int`: Maximum depth of each tree
- `subsample::Float64`: Fraction of samples for stochastic gradient boosting
- `min_samples_split::Int`: Minimum samples to split internal node
- `min_samples_leaf::Int`: Minimum samples in leaf node
- `min_impurity_decrease::Float64`: Minimum impurity decrease for split
- `validation_fraction::Float64`: Fraction of data for early stopping
- `n_iter_no_change::Union{Int,Nothing}`: Iterations without improvement before stopping
- `tol::Float64`: Tolerance for early stopping
- `verbose::Bool`: Whether to print progress
"""
mutable struct GradientBoostingRegressor <: RegressionModel{Float64}
    # Hyperparameters
    loss::AbstractGradientBoostingLoss
    n_estimators::Int
    learning_rate::Float64
    max_depth::Int
    subsample::Float64
    min_samples_split::Int
    min_samples_leaf::Int
    min_impurity_decrease::Float64
    validation_fraction::Float64
    n_iter_no_change::Union{Int,Nothing}
    tol::Float64
    verbose::Bool

    # Fitted parameters
    f₀::Float64  # Initial constant prediction
    trees::Vector{GBRegressionTree}
    learning_rates::Vector{Float64}  # Step sizes for each tree
    train_scores::Vector{Float64}
    validation_scores::Vector{Float64}
    feature_importances::Vector{Float64}
    n_features::Int
    fitted::Bool

    function GradientBoostingRegressor(;
                                      loss::AbstractGradientBoostingLoss=GBSquaredLoss(),
                                      n_estimators::Int=100,
                                      learning_rate::Float64=0.1,
                                      max_depth::Int=3,
                                      subsample::Float64=1.0,
                                      min_samples_split::Int=2,
                                      min_samples_leaf::Int=1,
                                      min_impurity_decrease::Float64=0.0,
                                      validation_fraction::Float64=0.1,
                                      n_iter_no_change::Union{Int,Nothing}=nothing,
                                      tol::Float64=1e-4,
                                      verbose::Bool=false)
        0 < learning_rate ≤ 1 || throw(ArgumentError("learning_rate must be in (0, 1]"))
        0 < subsample ≤ 1 || throw(ArgumentError("subsample must be in (0, 1]"))
        0 ≤ validation_fraction < 1 || throw(ArgumentError("validation_fraction must be in [0, 1)"))

        new(loss, n_estimators, learning_rate, max_depth, subsample,
            min_samples_split, min_samples_leaf, min_impurity_decrease,
            validation_fraction, n_iter_no_change, tol, verbose,
            0.0, GBRegressionTree[], Float64[], Float64[], Float64[],
            Float64[], 0, false)
    end
end

"""
    fit!(model::GradientBoostingRegressor, X::AbstractMatrix, y::AbstractVector)

Fit gradient boosting model using Algorithm 10.3 from ESL.
"""
function fit!(model::GradientBoostingRegressor,
             X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n_samples, n_features = size(X)
    model.n_features = n_features

    # Split into train/validation if early stopping enabled
    if model.validation_fraction > 0 && model.n_iter_no_change !== nothing
        n_val = floor(Int, n_samples * model.validation_fraction)
        n_train = n_samples - n_val

        idx = randperm(rng, n_samples)
        train_idx = idx[1:n_train]
        val_idx = idx[n_train+1:end]

        X_train, y_train = X[train_idx, :], y[train_idx]
        X_val, y_val = X[val_idx, :], y[val_idx]
    else
        X_train, y_train = X, y
        X_val, y_val = X[1:0, :], y[1:0]  # Empty validation set
        n_train = n_samples
    end

    # Initialize
    model.f₀ = initial_value(model.loss, y_train)
    model.trees = GBRegressionTree[]
    model.learning_rates = Float64[]
    model.train_scores = Float64[]
    model.validation_scores = Float64[]
    model.feature_importances = zeros(n_features)

    # Current predictions
    f_train = fill(model.f₀, n_train)
    f_val = !isempty(y_val) ? fill(model.f₀, length(y_val)) : Float64[]

    # Early stopping variables
    best_val_score = Inf
    best_iteration = 0
    no_improvement_count = 0

    # Boosting iterations
    for m in 1:model.n_estimators
        # Compute pseudo-residuals (negative gradients)
        residuals = [negative_gradient(model.loss, y_train[i], f_train[i])
                    for i in 1:n_train]

        # Subsample for stochastic gradient boosting
        if model.subsample < 1.0
            subsample_size = floor(Int, n_train * model.subsample)
            subsample_idx = randperm(rng, n_train)[1:subsample_size]
            X_sub = X_train[subsample_idx, :]
            r_sub = residuals[subsample_idx]
        else
            X_sub = X_train
            r_sub = residuals
        end

        # Fit tree to negative gradients
        tree = GBRegressionTree(max_depth=model.max_depth,
                               min_samples_split=model.min_samples_split,
                               min_samples_leaf=model.min_samples_leaf,
                               min_impurity_decrease=model.min_impurity_decrease)
        fit_tree!(tree, X_sub, r_sub)

        # Predict with new tree
        h_train = predict_tree(tree, X_train)

        # Line search for optimal step size (simple version: just use learning rate)
        # For squared loss, optimal ρ can be computed analytically
        # For general loss, would need numerical line search
        ρ = model.learning_rate

        # Update predictions
        f_train .+= ρ .* h_train

        # Store tree and step size
        push!(model.trees, tree)
        push!(model.learning_rates, ρ)

        # Compute training loss
        train_loss = mean([loss(model.loss, y_train[i], f_train[i]) for i in 1:n_train])
        push!(model.train_scores, train_loss)

        # Compute validation loss if applicable
        if !isempty(y_val)
            h_val = predict_tree(tree, X_val)
            f_val .+= ρ .* h_val
            val_loss = mean([loss(model.loss, y_val[i], f_val[i]) for i in eachindex(y_val)])
            push!(model.validation_scores, val_loss)

            # Early stopping check
            if model.n_iter_no_change !== nothing
                if val_loss < best_val_score - model.tol
                    best_val_score = val_loss
                    best_iteration = m
                    no_improvement_count = 0
                else
                    no_improvement_count += 1
                    if no_improvement_count >= model.n_iter_no_change
                        if model.verbose
                            println("Early stopping at iteration $m (best: $best_iteration)")
                        end
                        break
                    end
                end
            end
        end

        # Verbose output
        if model.verbose && (m % 10 == 0 || m == model.n_estimators)
            val_str = !isempty(y_val) ? @sprintf(", val=%.4f", model.validation_scores[end]) : ""
            println("Iter $m: train=$(round(train_loss, digits=4))$val_str")
        end
    end

    # Compute feature importances
    model.feature_importances = compute_feature_importances(model)

    model.fitted = true
    return model
end

"""
    predict(model::GradientBoostingRegressor, X::AbstractMatrix)

Generate predictions using fitted gradient boosting model.
"""
function predict(model::GradientBoostingRegressor, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch("Expected $(model.n_features) features"))

    n = size(X, 1)
    predictions = fill(model.f₀, n)

    for (tree, ρ) in zip(model.trees, model.learning_rates)
        predictions .+= ρ .* predict_tree(tree, X)
    end

    return predictions
end

"""
    staged_predict(model::GradientBoostingRegressor, X::AbstractMatrix)

Generate predictions at each stage of boosting (useful for plotting).

Returns a matrix where column m contains predictions using first m trees.
"""
function staged_predict(model::GradientBoostingRegressor, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    n_trees = length(model.trees)
    predictions = zeros(n, n_trees)

    current_pred = fill(model.f₀, n)
    for m in 1:n_trees
        current_pred .+= model.learning_rates[m] .* predict_tree(model.trees[m], X)
        predictions[:, m] = current_pred
    end

    return predictions
end

# ==============================================================================
# Gradient Boosting Classifier
# ==============================================================================

"""
    GradientBoostingClassifier <: ClassificationModel{Int}

Gradient boosting for binary classification.

From ESL Section 10.10.2 and Algorithm 10.4:
For binary classification with classes {-1, 1}, fits an additive model
in the log-odds space using deviance or exponential loss.

Predictions: p(x) = 1 / (1 + exp(-2f(x))) where f(x) = ∑ᵐ ρₘhₘ(x)

# Fields
Similar to GradientBoostingRegressor but for classification.
"""
mutable struct GradientBoostingClassifier <: ClassificationModel{Int}
    # Hyperparameters
    loss::AbstractGradientBoostingLoss
    n_estimators::Int
    learning_rate::Float64
    max_depth::Int
    subsample::Float64
    min_samples_split::Int
    min_samples_leaf::Int
    min_impurity_decrease::Float64
    validation_fraction::Float64
    n_iter_no_change::Union{Int,Nothing}
    tol::Float64
    verbose::Bool

    # Fitted parameters
    classes::Vector{Int}
    f₀::Float64
    trees::Vector{GBRegressionTree}
    learning_rates::Vector{Float64}
    train_scores::Vector{Float64}
    validation_scores::Vector{Float64}
    feature_importances::Vector{Float64}
    n_features::Int
    fitted::Bool

    function GradientBoostingClassifier(;
                                       loss::AbstractGradientBoostingLoss=GBDevianceLoss(),
                                       n_estimators::Int=100,
                                       learning_rate::Float64=0.1,
                                       max_depth::Int=3,
                                       subsample::Float64=1.0,
                                       min_samples_split::Int=2,
                                       min_samples_leaf::Int=1,
                                       min_impurity_decrease::Float64=0.0,
                                       validation_fraction::Float64=0.1,
                                       n_iter_no_change::Union{Int,Nothing}=nothing,
                                       tol::Float64=1e-4,
                                       verbose::Bool=false)
        # Validate loss is appropriate for classification
        isa(loss, Union{GBDevianceLoss, GBExponentialLoss}) ||
            throw(ArgumentError("loss must be GBDevianceLoss or GBExponentialLoss for classification"))

        0 < learning_rate ≤ 1 || throw(ArgumentError("learning_rate must be in (0, 1]"))
        0 < subsample ≤ 1 || throw(ArgumentError("subsample must be in (0, 1]"))

        new(loss, n_estimators, learning_rate, max_depth, subsample,
            min_samples_split, min_samples_leaf, min_impurity_decrease,
            validation_fraction, n_iter_no_change, tol, verbose,
            Int[], 0.0, GBRegressionTree[], Float64[], Float64[], Float64[],
            Float64[], 0, false)
    end
end

"""
    fit!(model::GradientBoostingClassifier, X::AbstractMatrix, y::AbstractVector)

Fit gradient boosting classifier.
"""
function fit!(model::GradientBoostingClassifier,
             X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n_samples, n_features = size(X)
    model.n_features = n_features

    # Get unique classes and verify binary classification
    model.classes = sort(unique(y))
    length(model.classes) == 2 || throw(ArgumentError("Only binary classification supported"))

    # Encode classes as -1, 1
    y_encoded = [yi == model.classes[1] ? -1 : 1 for yi in y]

    # Split into train/validation
    if model.validation_fraction > 0 && model.n_iter_no_change !== nothing
        n_val = floor(Int, n_samples * model.validation_fraction)
        n_train = n_samples - n_val

        idx = randperm(rng, n_samples)
        train_idx = idx[1:n_train]
        val_idx = idx[n_train+1:end]

        X_train, y_train = X[train_idx, :], y_encoded[train_idx]
        X_val, y_val = X[val_idx, :], y_encoded[val_idx]
    else
        X_train, y_train = X, y_encoded
        X_val, y_val = X[1:0, :], Int[]
        n_train = n_samples
    end

    # Initialize
    model.f₀ = initial_value(model.loss, y_train)
    model.trees = GBRegressionTree[]
    model.learning_rates = Float64[]
    model.train_scores = Float64[]
    model.validation_scores = Float64[]
    model.feature_importances = zeros(n_features)

    # Current predictions (in log-odds space)
    f_train = fill(model.f₀, n_train)
    f_val = !isempty(y_val) ? fill(model.f₀, length(y_val)) : Float64[]

    # Early stopping
    best_val_score = Inf
    best_iteration = 0
    no_improvement_count = 0

    # Boosting iterations
    for m in 1:model.n_estimators
        # Compute pseudo-residuals
        residuals = [negative_gradient(model.loss, y_train[i], f_train[i])
                    for i in 1:n_train]

        # Subsample
        if model.subsample < 1.0
            subsample_size = floor(Int, n_train * model.subsample)
            subsample_idx = randperm(rng, n_train)[1:subsample_size]
            X_sub = X_train[subsample_idx, :]
            r_sub = residuals[subsample_idx]
        else
            X_sub = X_train
            r_sub = residuals
        end

        # Fit tree
        tree = GBRegressionTree(max_depth=model.max_depth,
                               min_samples_split=model.min_samples_split,
                               min_samples_leaf=model.min_samples_leaf,
                               min_impurity_decrease=model.min_impurity_decrease)
        fit_tree!(tree, X_sub, r_sub)

        # Update
        h_train = predict_tree(tree, X_train)
        ρ = model.learning_rate
        f_train .+= ρ .* h_train

        push!(model.trees, tree)
        push!(model.learning_rates, ρ)

        # Training loss
        train_loss = mean([loss(model.loss, y_train[i], f_train[i]) for i in 1:n_train])
        push!(model.train_scores, train_loss)

        # Validation loss
        if !isempty(y_val)
            h_val = predict_tree(tree, X_val)
            f_val .+= ρ .* h_val
            val_loss = mean([loss(model.loss, y_val[i], f_val[i]) for i in eachindex(y_val)])
            push!(model.validation_scores, val_loss)

            # Early stopping
            if model.n_iter_no_change !== nothing
                if val_loss < best_val_score - model.tol
                    best_val_score = val_loss
                    best_iteration = m
                    no_improvement_count = 0
                else
                    no_improvement_count += 1
                    if no_improvement_count >= model.n_iter_no_change
                        if model.verbose
                            println("Early stopping at iteration $m (best: $best_iteration)")
                        end
                        break
                    end
                end
            end
        end

        if model.verbose && (m % 10 == 0 || m == model.n_estimators)
            val_str = !isempty(y_val) ? @sprintf(", val=%.4f", model.validation_scores[end]) : ""
            println("Iter $m: train=$(round(train_loss, digits=4))$val_str")
        end
    end

    model.feature_importances = compute_feature_importances(model)
    model.fitted = true
    return model
end

"""
    predict_proba(model::GradientBoostingClassifier, X::AbstractMatrix)

Predict class probabilities.
"""
function predict_proba(model::GradientBoostingClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    # Get log-odds predictions
    f = predict_logodds(model, X)

    # Convert to probabilities
    # For deviance: p = 1 / (1 + exp(-2f))
    probs = 1.0 ./ (1.0 .+ exp.(-2.0 .* f))

    # Return as matrix [p(class1), p(class2)]
    n = length(probs)
    result = zeros(n, 2)
    result[:, 1] = 1.0 .- probs
    result[:, 2] = probs

    return result
end

"""
    predict(model::GradientBoostingClassifier, X::AbstractMatrix)

Predict class labels.
"""
function predict(model::GradientBoostingClassifier, X::AbstractMatrix{<:Real})
    probs = predict_proba(model, X)
    return [model.classes[argmax(probs[i, :])] for i in 1:size(X, 1)]
end

"""
    predict_logodds(model::GradientBoostingClassifier, X::AbstractMatrix)

Predict log-odds (before converting to probabilities).
"""
function predict_logodds(model::GradientBoostingClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch("Expected $(model.n_features) features"))

    n = size(X, 1)
    predictions = fill(model.f₀, n)

    for (tree, ρ) in zip(model.trees, model.learning_rates)
        predictions .+= ρ .* predict_tree(tree, X)
    end

    return predictions
end

# ==============================================================================
# Feature Importance
# ==============================================================================

"""
    compute_feature_importances(model::Union{GradientBoostingRegressor, GradientBoostingClassifier})

Compute feature importances based on split improvements.

From ESL Section 10.13.1: Measures the average gain in squared error (or other loss)
from splits on each variable, summed over all trees.
"""
function compute_feature_importances(model::Union{GradientBoostingRegressor, GradientBoostingClassifier})
    importances = zeros(model.n_features)

    for tree in model.trees
        add_node_importances!(importances, tree.root)
    end

    # Normalize
    total = sum(importances)
    if total > 0
        importances ./= total
    end

    return importances
end

"""
    add_node_importances!(importances::Vector, node::GBTreeNode)

Recursively accumulate feature importances from tree nodes.
"""
function add_node_importances!(importances::Vector{Float64}, node::Union{GBTreeNode, Nothing})
    if node === nothing || node.is_leaf
        return
    end

    # For simplicity, we increment the importance of the split feature
    # A more sophisticated version would weight by the impurity decrease
    importances[node.feature] += 1.0

    add_node_importances!(importances, node.left)
    add_node_importances!(importances, node.right)
end

"""
    feature_importance(model::Union{GradientBoostingRegressor, GradientBoostingClassifier})

Get feature importances as a sorted vector of (feature_index, importance) pairs.
"""
function feature_importance(model::Union{GradientBoostingRegressor, GradientBoostingClassifier})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    pairs = [(i, model.feature_importances[i]) for i in 1:model.n_features]
    return sort(pairs, by=x->x[2], rev=true)
end

# ==============================================================================
# Partial Dependence
# ==============================================================================

"""
    partial_dependence(model::Union{GradientBoostingRegressor, GradientBoostingClassifier},
                      X::AbstractMatrix, feature_idx::Int; grid_resolution::Int=100)

Compute partial dependence of the model on a single feature.

From ESL Section 10.13.2: The partial dependence function shows the marginal
effect of a feature on the predicted outcome after accounting for the average
effects of all other features.

f̄ⱼ(xⱼ) = (1/n) ∑ᵢ f(xⱼ, xᵢ,₋ⱼ)

# Arguments
- `model`: Fitted gradient boosting model
- `X`: Training data (or representative sample)
- `feature_idx`: Index of feature for partial dependence
- `grid_resolution`: Number of grid points

# Returns
- `(grid_values, pd_values)`: Grid points and partial dependence values
"""
function partial_dependence(model::Union{GradientBoostingRegressor, GradientBoostingClassifier},
                           X::AbstractMatrix{<:Real}, feature_idx::Int;
                           grid_resolution::Int=100)
    model.fitted || throw(ErrorException("Model must be fitted first"))
    1 ≤ feature_idx ≤ model.n_features || throw(ArgumentError("Invalid feature_idx"))

    # Create grid of values for the feature
    feature_values = X[:, feature_idx]
    grid_min, grid_max = extrema(feature_values)
    grid = range(grid_min, grid_max, length=grid_resolution)

    n_samples = size(X, 1)
    pd_values = zeros(grid_resolution)

    # For each grid point, average predictions over all samples
    for (i, grid_val) in enumerate(grid)
        X_modified = copy(X)
        X_modified[:, feature_idx] .= grid_val

        if isa(model, GradientBoostingRegressor)
            preds = predict(model, X_modified)
        else
            preds = predict_logodds(model, X_modified)
        end

        pd_values[i] = mean(preds)
    end

    return (collect(grid), pd_values)
end

"""
    partial_dependence_2d(model::Union{GradientBoostingRegressor, GradientBoostingClassifier},
                         X::AbstractMatrix, feature_idx1::Int, feature_idx2::Int;
                         grid_resolution::Int=50)

Compute 2D partial dependence on two features.

# Returns
- `(grid1, grid2, pd_surface)`: Grid points and partial dependence surface
"""
function partial_dependence_2d(model::Union{GradientBoostingRegressor, GradientBoostingClassifier},
                              X::AbstractMatrix{<:Real}, feature_idx1::Int, feature_idx2::Int;
                              grid_resolution::Int=50)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    # Create 2D grid
    vals1 = X[:, feature_idx1]
    vals2 = X[:, feature_idx2]

    grid1 = range(extrema(vals1)..., length=grid_resolution)
    grid2 = range(extrema(vals2)..., length=grid_resolution)

    pd_surface = zeros(grid_resolution, grid_resolution)

    for (i, v1) in enumerate(grid1)
        for (j, v2) in enumerate(grid2)
            X_modified = copy(X)
            X_modified[:, feature_idx1] .= v1
            X_modified[:, feature_idx2] .= v2

            if isa(model, GradientBoostingRegressor)
                preds = predict(model, X_modified)
            else
                preds = predict_logodds(model, X_modified)
            end

            pd_surface[i, j] = mean(preds)
        end
    end

    return (collect(grid1), collect(grid2), pd_surface)
end

# ==============================================================================
# Utilities and Diagnostics
# ==============================================================================

"""
    deviance_score(model::Union{GradientBoostingRegressor, GradientBoostingClassifier},
                  X::AbstractMatrix, y::AbstractVector)

Compute the deviance (loss) on given data.
"""
function deviance_score(model::GradientBoostingRegressor,
                       X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    predictions = predict(model, X)
    return mean([loss(model.loss, y[i], predictions[i]) for i in eachindex(y)])
end

function deviance_score(model::GradientBoostingClassifier,
                       X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    # Encode y
    y_encoded = [yi == model.classes[1] ? -1 : 1 for yi in y]
    predictions = predict_logodds(model, X)

    return mean([loss(model.loss, y_encoded[i], predictions[i]) for i in eachindex(y_encoded)])
end

"""
    optimal_n_estimators(model::Union{GradientBoostingRegressor, GradientBoostingClassifier})

Find the optimal number of estimators based on validation scores.
Returns the iteration with lowest validation loss, or nothing if no validation was performed.
"""
function optimal_n_estimators(model::Union{GradientBoostingRegressor, GradientBoostingClassifier})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    if isempty(model.validation_scores)
        return nothing
    end

    return argmin(model.validation_scores)
end

# ==============================================================================
# Accessor Functions
# ==============================================================================

is_fitted(model::GradientBoostingRegressor) = model.fitted
is_fitted(model::GradientBoostingClassifier) = model.fitted

n_features(model::GradientBoostingRegressor) = model.fitted ? model.n_features : nothing
n_features(model::GradientBoostingClassifier) = model.fitted ? model.n_features : nothing

n_classes(model::GradientBoostingClassifier) = model.fitted ? length(model.classes) : nothing

# ==============================================================================
# Pretty Printing
# ==============================================================================

function Base.show(io::IO, model::GradientBoostingRegressor)
    if model.fitted
        n_trees = length(model.trees)
        final_train = isempty(model.train_scores) ? NaN : model.train_scores[end]
        print(io, "GradientBoostingRegressor(n_trees=$n_trees, loss=$(typeof(model.loss).name.name), " *
                  "train_loss=$(round(final_train, digits=4)))")
    else
        print(io, "GradientBoostingRegressor(not fitted)")
    end
end

function Base.show(io::IO, model::GradientBoostingClassifier)
    if model.fitted
        n_trees = length(model.trees)
        final_train = isempty(model.train_scores) ? NaN : model.train_scores[end]
        print(io, "GradientBoostingClassifier(n_trees=$n_trees, loss=$(typeof(model.loss).name.name), " *
                  "train_loss=$(round(final_train, digits=4)))")
    else
        print(io, "GradientBoostingClassifier(not fitted)")
    end
end

# ==============================================================================
# Exports
# ==============================================================================

export GradientBoostingRegressor, GradientBoostingClassifier
export GBSquaredLoss, GBAbsoluteLoss, GBHuberLoss, GBDevianceLoss, GBExponentialLoss
export staged_predict, predict_logodds
export feature_importance, partial_dependence, partial_dependence_2d
export deviance_score, optimal_n_estimators
export GBRegressionTree  # Export tree type for advanced usage
