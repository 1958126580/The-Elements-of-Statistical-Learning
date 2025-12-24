# ==============================================================================
# Evaluation Metrics
# ==============================================================================
#
# This file provides comprehensive evaluation metrics for both regression
# and classification problems, as discussed throughout ESL.
#
# Reference: ESL Section 7.2 discusses loss functions and their relationship
# to model evaluation. Section 2.4 introduces the fundamental metrics.
# ==============================================================================

# ==============================================================================
# Regression Metrics
# ==============================================================================

"""
    mse(y_true::AbstractVector, y_pred::AbstractVector)

Compute Mean Squared Error: MSE = (1/n) ∑(yᵢ - ŷᵢ)²

From ESL Equation 2.6: The expected prediction error (EPE) under squared
error loss decomposes into irreducible error + bias² + variance.

MSE is the standard metric for regression problems and the objective
function for ordinary least squares.

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values

# Returns
- Mean squared error (non-negative scalar)

# Example
```julia
y_true = [1.0, 2.0, 3.0, 4.0]
y_pred = [1.1, 2.0, 2.8, 4.2]
mse(y_true, y_pred)  # Returns 0.0225
```
"""
function mse(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))
    return mean((y_true .- y_pred).^2)
end

"""
    rmse(y_true::AbstractVector, y_pred::AbstractVector)

Compute Root Mean Squared Error: RMSE = √MSE

RMSE has the same units as the target variable, making it more
interpretable than MSE.

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values

# Returns
- Root mean squared error (non-negative scalar)
"""
function rmse(y_true::AbstractVector, y_pred::AbstractVector)
    return sqrt(mse(y_true, y_pred))
end

"""
    mae(y_true::AbstractVector, y_pred::AbstractVector)

Compute Mean Absolute Error: MAE = (1/n) ∑|yᵢ - ŷᵢ|

MAE is more robust to outliers than MSE and corresponds to the
median prediction under L1 loss.

From ESL Section 2.4: Absolute error loss leads to the median as
the optimal point predictor.

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values

# Returns
- Mean absolute error (non-negative scalar)
"""
function mae(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))
    return mean(abs.(y_true .- y_pred))
end

"""
    mape(y_true::AbstractVector, y_pred::AbstractVector; ε=1e-10)

Compute Mean Absolute Percentage Error: MAPE = (100/n) ∑|yᵢ - ŷᵢ|/|yᵢ|

MAPE is scale-independent but can be problematic when y_true
contains values near zero.

# Arguments
- `y_true`: True target values (should not contain zeros)
- `y_pred`: Predicted values
- `ε`: Small constant to prevent division by zero

# Returns
- Mean absolute percentage error (in percent)
"""
function mape(y_true::AbstractVector, y_pred::AbstractVector; ε=1e-10)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))
    return 100 * mean(abs.(y_true .- y_pred) ./ (abs.(y_true) .+ ε))
end

"""
    r2_score(y_true::AbstractVector, y_pred::AbstractVector)

Compute the coefficient of determination R².

    R² = 1 - SS_res / SS_tot
       = 1 - ∑(yᵢ - ŷᵢ)² / ∑(yᵢ - ȳ)²

From ESL Section 3.2: R² measures the proportion of variance explained
by the model. It equals the squared correlation between y and ŷ for
linear models fitted with an intercept.

Properties:
- R² = 1: Perfect prediction
- R² = 0: Model explains no variance (as good as predicting mean)
- R² < 0: Model is worse than predicting mean

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values

# Returns
- R² value (can be negative for poor models)

# Example
```julia
y_true = [1.0, 2.0, 3.0, 4.0]
y_pred = [1.1, 2.0, 2.9, 4.0]
r2_score(y_true, y_pred)  # Returns ≈ 0.995
```
"""
function r2_score(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))

    ss_res = sum((y_true .- y_pred).^2)
    ss_tot = sum((y_true .- mean(y_true)).^2)

    # Handle edge case where all y values are identical
    if ss_tot ≈ 0
        return ss_res ≈ 0 ? 1.0 : -Inf
    end

    return 1 - ss_res / ss_tot
end

"""
    adjusted_r2(r2::Real, n::Int, p::Int)

Compute adjusted R² that penalizes for number of predictors.

    R²_adj = 1 - (1 - R²)(n - 1)/(n - p - 1)

From ESL Section 3.4: Adjusted R² provides a fairer comparison between
models with different numbers of predictors by adjusting for degrees
of freedom.

# Arguments
- `r2`: R² value
- `n`: Number of observations
- `p`: Number of predictors (excluding intercept)

# Returns
- Adjusted R² value
"""
function adjusted_r2(r2::Real, n::Int, p::Int)
    n > p + 1 || throw(ArgumentError(
        "n must be greater than p + 1"))
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)
end

"""
    explained_variance(y_true::AbstractVector, y_pred::AbstractVector)

Compute the explained variance score.

    EV = 1 - Var(y - ŷ) / Var(y)

Similar to R² but uses variance of residuals instead of sum of squares.
Unlike R², this score is independent of the mean of residuals.

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values

# Returns
- Explained variance score
"""
function explained_variance(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))

    var_resid = var(y_true .- y_pred)
    var_y = var(y_true)

    if var_y ≈ 0
        return var_resid ≈ 0 ? 1.0 : -Inf
    end

    return 1 - var_resid / var_y
end

"""
    huber_loss(y_true::AbstractVector, y_pred::AbstractVector; δ=1.0)

Compute Huber loss, a hybrid of L1 and L2 loss.

For residual r = y - ŷ:
    L(r) = 0.5r²           if |r| ≤ δ
    L(r) = δ|r| - 0.5δ²    if |r| > δ

From ESL Section 10.6: Huber loss is less sensitive to outliers than
squared error while remaining differentiable.

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values
- `δ`: Threshold for L1/L2 transition

# Returns
- Mean Huber loss
"""
function huber_loss(y_true::AbstractVector, y_pred::AbstractVector; δ=1.0)
    r = y_true .- y_pred
    loss = similar(r)
    for i in eachindex(r)
        if abs(r[i]) ≤ δ
            loss[i] = 0.5 * r[i]^2
        else
            loss[i] = δ * abs(r[i]) - 0.5 * δ^2
        end
    end
    return mean(loss)
end

"""
    quantile_loss(y_true::AbstractVector, y_pred::AbstractVector; τ=0.5)

Compute the quantile (pinball) loss for quantile regression.

    L_τ(y, ŷ) = τ(y - ŷ)⁺ + (1 - τ)(ŷ - y)⁺

where (x)⁺ = max(0, x).

Setting τ = 0.5 gives the MAE. Different τ values weight over/under
predictions asymmetrically.

# Arguments
- `y_true`: True target values
- `y_pred`: Predicted values
- `τ`: Quantile level in (0, 1)

# Returns
- Mean quantile loss
"""
function quantile_loss(y_true::AbstractVector, y_pred::AbstractVector; τ=0.5)
    0 < τ < 1 || throw(ArgumentError("τ must be in (0, 1)"))
    r = y_true .- y_pred
    return mean(max.(τ .* r, (τ - 1) .* r))
end

# ==============================================================================
# Classification Metrics
# ==============================================================================

"""
    accuracy(y_true::AbstractVector, y_pred::AbstractVector)

Compute classification accuracy: proportion of correct predictions.

    Accuracy = (TP + TN) / (TP + TN + FP + FN)

From ESL Section 2.4: Accuracy corresponds to 0-1 loss, where we
minimize the probability of misclassification.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels

# Returns
- Accuracy in [0, 1]
"""
function accuracy(y_true::AbstractVector, y_pred::AbstractVector)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))
    return mean(y_true .== y_pred)
end

"""
    error_rate(y_true::AbstractVector, y_pred::AbstractVector)

Compute misclassification error rate: 1 - accuracy.

From ESL Equation 2.21: The test error rate is the expected
misclassification probability.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels

# Returns
- Error rate in [0, 1]
"""
error_rate(y_true::AbstractVector, y_pred::AbstractVector) =
    1 - accuracy(y_true, y_pred)

"""
    confusion_matrix(y_true::AbstractVector, y_pred::AbstractVector;
                    labels=nothing)

Compute the confusion matrix for classification.

The entry C[i,j] is the count of observations with true class i
that were predicted as class j.

From ESL Table 9.1: The confusion matrix summarizes the performance
of a classification model, showing true vs predicted classes.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `labels`: Optional ordered list of class labels

# Returns
- Confusion matrix (K × K where K is number of classes)
"""
function confusion_matrix(y_true::AbstractVector, y_pred::AbstractVector;
                         labels=nothing)
    length(y_true) == length(y_pred) || throw(DimensionMismatch(
        "y_true and y_pred must have same length"))

    if labels === nothing
        labels = sort(unique(vcat(y_true, y_pred)))
    end

    K = length(labels)
    label_to_idx = Dict(l => i for (i, l) in enumerate(labels))

    cm = zeros(Int, K, K)
    for (yt, yp) in zip(y_true, y_pred)
        i = get(label_to_idx, yt, nothing)
        j = get(label_to_idx, yp, nothing)
        if i !== nothing && j !== nothing
            cm[i, j] += 1
        end
    end

    return cm
end

"""
    ConfusionMetrics

Container for metrics derived from confusion matrix.

# Fields
- `tp::Int`: True positives
- `tn::Int`: True negatives
- `fp::Int`: False positives
- `fn::Int`: False negatives
- `precision::Float64`: TP / (TP + FP)
- `recall::Float64`: TP / (TP + FN)
- `f1::Float64`: Harmonic mean of precision and recall
- `specificity::Float64`: TN / (TN + FP)
"""
struct ConfusionMetrics
    tp::Int
    tn::Int
    fp::Int
    fn::Int
    precision::Float64
    recall::Float64
    f1::Float64
    specificity::Float64
end

"""
    binary_metrics(y_true::AbstractVector, y_pred::AbstractVector;
                  pos_label=1)

Compute all binary classification metrics from confusion matrix.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `pos_label`: Label to consider as positive class

# Returns
- `ConfusionMetrics` struct with all metrics
"""
function binary_metrics(y_true::AbstractVector, y_pred::AbstractVector;
                       pos_label=1)
    tp = sum((y_true .== pos_label) .& (y_pred .== pos_label))
    tn = sum((y_true .!= pos_label) .& (y_pred .!= pos_label))
    fp = sum((y_true .!= pos_label) .& (y_pred .== pos_label))
    fn = sum((y_true .== pos_label) .& (y_pred .!= pos_label))

    prec = tp == 0 ? 0.0 : tp / (tp + fp)
    rec = tp == 0 ? 0.0 : tp / (tp + fn)
    f1 = (prec + rec) == 0 ? 0.0 : 2 * prec * rec / (prec + rec)
    spec = (tn + fp) == 0 ? 0.0 : tn / (tn + fp)

    return ConfusionMetrics(tp, tn, fp, fn, prec, rec, f1, spec)
end

"""
    precision(y_true::AbstractVector, y_pred::AbstractVector;
             pos_label=1, average=:binary)

Compute precision: TP / (TP + FP)

Precision is the fraction of predicted positives that are true positives.
High precision means few false alarms.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `pos_label`: Positive class for binary classification
- `average`: Averaging method (:binary, :macro, :micro, :weighted)

# Returns
- Precision score
"""
function precision(y_true::AbstractVector, y_pred::AbstractVector;
                  pos_label=1, average=:binary)
    if average == :binary
        m = binary_metrics(y_true, y_pred; pos_label=pos_label)
        return m.precision
    else
        return _multiclass_metric(y_true, y_pred, :precision; average=average)
    end
end

"""
    recall(y_true::AbstractVector, y_pred::AbstractVector;
          pos_label=1, average=:binary)

Compute recall (sensitivity, true positive rate): TP / (TP + FN)

Recall is the fraction of actual positives that are correctly identified.
High recall means few missed positives.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `pos_label`: Positive class for binary classification
- `average`: Averaging method (:binary, :macro, :micro, :weighted)

# Returns
- Recall score
"""
function recall(y_true::AbstractVector, y_pred::AbstractVector;
               pos_label=1, average=:binary)
    if average == :binary
        m = binary_metrics(y_true, y_pred; pos_label=pos_label)
        return m.recall
    else
        return _multiclass_metric(y_true, y_pred, :recall; average=average)
    end
end

"""
    f1_score(y_true::AbstractVector, y_pred::AbstractVector;
            pos_label=1, average=:binary)

Compute F1 score: harmonic mean of precision and recall.

    F1 = 2 × (precision × recall) / (precision + recall)

F1 balances precision and recall, especially useful for imbalanced classes.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `pos_label`: Positive class for binary classification
- `average`: Averaging method (:binary, :macro, :micro, :weighted)

# Returns
- F1 score
"""
function f1_score(y_true::AbstractVector, y_pred::AbstractVector;
                 pos_label=1, average=:binary)
    if average == :binary
        m = binary_metrics(y_true, y_pred; pos_label=pos_label)
        return m.f1
    else
        return _multiclass_metric(y_true, y_pred, :f1; average=average)
    end
end

"""
    fbeta_score(y_true::AbstractVector, y_pred::AbstractVector;
               β=1.0, pos_label=1, average=:binary)

Compute F-beta score: weighted harmonic mean of precision and recall.

    F_β = (1 + β²) × (precision × recall) / (β² × precision + recall)

β > 1 weights recall higher; β < 1 weights precision higher.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `β`: Weight of recall vs precision
- `pos_label`: Positive class for binary classification
- `average`: Averaging method

# Returns
- F-beta score
"""
function fbeta_score(y_true::AbstractVector, y_pred::AbstractVector;
                    β=1.0, pos_label=1, average=:binary)
    p = precision(y_true, y_pred; pos_label=pos_label, average=average)
    r = recall(y_true, y_pred; pos_label=pos_label, average=average)

    if (p + r) ≈ 0
        return 0.0
    end

    return (1 + β^2) * (p * r) / (β^2 * p + r)
end

# Helper for multiclass metrics
function _multiclass_metric(y_true, y_pred, metric_type; average=:macro)
    classes = sort(unique(vcat(y_true, y_pred)))
    K = length(classes)

    # Compute per-class metrics
    per_class_prec = zeros(K)
    per_class_rec = zeros(K)
    supports = zeros(K)

    for (k, c) in enumerate(classes)
        m = binary_metrics(y_true, y_pred; pos_label=c)
        per_class_prec[k] = m.precision
        per_class_rec[k] = m.recall
        supports[k] = sum(y_true .== c)
    end

    per_class_f1 = @. 2 * per_class_prec * per_class_rec /
                      max(per_class_prec + per_class_rec, 1e-10)

    if average == :macro
        if metric_type == :precision
            return mean(per_class_prec)
        elseif metric_type == :recall
            return mean(per_class_rec)
        else  # :f1
            return mean(per_class_f1)
        end
    elseif average == :weighted
        total = sum(supports)
        if metric_type == :precision
            return sum(per_class_prec .* supports) / total
        elseif metric_type == :recall
            return sum(per_class_rec .* supports) / total
        else  # :f1
            return sum(per_class_f1 .* supports) / total
        end
    elseif average == :micro
        # Compute global TP, FP, FN
        tp_sum = 0
        fp_sum = 0
        fn_sum = 0
        for c in classes
            m = binary_metrics(y_true, y_pred; pos_label=c)
            tp_sum += m.tp
            fp_sum += m.fp
            fn_sum += m.fn
        end
        micro_prec = tp_sum / max(tp_sum + fp_sum, 1)
        micro_rec = tp_sum / max(tp_sum + fn_sum, 1)
        if metric_type == :precision
            return micro_prec
        elseif metric_type == :recall
            return micro_rec
        else  # :f1
            return 2 * micro_prec * micro_rec / max(micro_prec + micro_rec, 1e-10)
        end
    else
        throw(ArgumentError("Unknown average type: $average"))
    end
end

"""
    specificity(y_true::AbstractVector, y_pred::AbstractVector;
               pos_label=1)

Compute specificity (true negative rate): TN / (TN + FP)

Specificity is the fraction of actual negatives correctly identified.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels
- `pos_label`: Positive class for binary classification

# Returns
- Specificity score
"""
function specificity(y_true::AbstractVector, y_pred::AbstractVector;
                    pos_label=1)
    m = binary_metrics(y_true, y_pred; pos_label=pos_label)
    return m.specificity
end

"""
    balanced_accuracy(y_true::AbstractVector, y_pred::AbstractVector)

Compute balanced accuracy: average of recall for each class.

Useful for imbalanced datasets where regular accuracy can be misleading.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels

# Returns
- Balanced accuracy score
"""
function balanced_accuracy(y_true::AbstractVector, y_pred::AbstractVector)
    classes = unique(y_true)
    recalls = [recall(y_true, y_pred; pos_label=c) for c in classes]
    return mean(recalls)
end

"""
    matthews_corrcoef(y_true::AbstractVector, y_pred::AbstractVector)

Compute Matthews Correlation Coefficient (MCC).

    MCC = (TP×TN - FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))

MCC is a balanced measure that can be used even for imbalanced classes.
Range: [-1, 1] where 1 is perfect, 0 is random, -1 is inverse.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels

# Returns
- MCC score in [-1, 1]
"""
function matthews_corrcoef(y_true::AbstractVector, y_pred::AbstractVector)
    m = binary_metrics(y_true, y_pred)
    tp, tn, fp, fn = m.tp, m.tn, m.fp, m.fn

    num = tp * tn - fp * fn
    denom = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    if denom ≈ 0
        return 0.0
    end

    return num / denom
end

"""
    cohen_kappa(y_true::AbstractVector, y_pred::AbstractVector)

Compute Cohen's Kappa coefficient.

    κ = (p_o - p_e) / (1 - p_e)

where p_o is observed agreement and p_e is expected agreement by chance.
Range: [-1, 1] where 1 is perfect, 0 is chance, negative is worse than chance.

# Arguments
- `y_true`: True class labels
- `y_pred`: Predicted class labels

# Returns
- Kappa score
"""
function cohen_kappa(y_true::AbstractVector, y_pred::AbstractVector)
    cm = confusion_matrix(y_true, y_pred)
    n = sum(cm)

    # Observed agreement
    p_o = sum(diag(cm)) / n

    # Expected agreement
    row_marginals = sum(cm, dims=2)
    col_marginals = sum(cm, dims=1)
    p_e = sum(row_marginals .* col_marginals') / n^2

    if p_e ≈ 1
        return 1.0
    end

    return (p_o - p_e) / (1 - p_e)
end

# ==============================================================================
# Probability-Based Metrics
# ==============================================================================

"""
    log_loss(y_true::AbstractVector{Int}, y_proba::AbstractMatrix;
            ε=1e-15)

Compute logarithmic loss (cross-entropy loss).

    L = -(1/n) ∑∑ yᵢₖ log(p̂ᵢₖ)

From ESL Section 4.4: Log-loss is the natural loss for probabilistic
classification, corresponding to maximum likelihood under multinomial.

# Arguments
- `y_true`: True class labels (integers 1 to K)
- `y_proba`: Predicted probabilities (n × K matrix)
- `ε`: Small constant to prevent log(0)

# Returns
- Mean log loss
"""
function log_loss(y_true::AbstractVector{Int}, y_proba::AbstractMatrix;
                 ε=1e-15)
    n, K = size(y_proba)
    length(y_true) == n || throw(DimensionMismatch(
        "Number of samples must match"))

    # Clip probabilities
    p = clamp.(y_proba, ε, 1 - ε)

    # Compute log loss
    loss = 0.0
    for i in 1:n
        loss -= log(p[i, y_true[i]])
    end

    return loss / n
end

"""
    log_loss(y_true::AbstractVector, y_proba::AbstractVector; ε=1e-15)

Binary log loss for probability predictions.

    L = -(1/n) ∑[yᵢ log(p̂ᵢ) + (1-yᵢ) log(1-p̂ᵢ)]

# Arguments
- `y_true`: True binary labels (0 or 1)
- `y_proba`: Predicted probabilities for class 1
- `ε`: Small constant to prevent log(0)

# Returns
- Mean log loss
"""
function log_loss(y_true::AbstractVector, y_proba::AbstractVector; ε=1e-15)
    length(y_true) == length(y_proba) || throw(DimensionMismatch(
        "y_true and y_proba must have same length"))

    p = clamp.(y_proba, ε, 1 - ε)
    return -mean(y_true .* log.(p) .+ (1 .- y_true) .* log.(1 .- p))
end

"""
    brier_score(y_true::AbstractVector, y_proba::AbstractVector)

Compute Brier score for probability predictions.

    BS = (1/n) ∑(p̂ᵢ - yᵢ)²

Range: [0, 1] where 0 is perfect and 0.25 is the score for predicting 0.5.

# Arguments
- `y_true`: True binary labels (0 or 1)
- `y_proba`: Predicted probabilities

# Returns
- Brier score
"""
function brier_score(y_true::AbstractVector, y_proba::AbstractVector)
    length(y_true) == length(y_proba) || throw(DimensionMismatch(
        "y_true and y_proba must have same length"))
    return mean((y_proba .- y_true).^2)
end

"""
    roc_curve(y_true::AbstractVector, y_scores::AbstractVector;
             pos_label=1)

Compute Receiver Operating Characteristic (ROC) curve.

From ESL Section 9.2.5: ROC curves plot the true positive rate vs
false positive rate at various threshold settings.

# Arguments
- `y_true`: True binary labels
- `y_scores`: Predicted scores or probabilities
- `pos_label`: Label of positive class

# Returns
- `(fpr, tpr, thresholds)`: False positive rates, true positive rates, thresholds
"""
function roc_curve(y_true::AbstractVector, y_scores::AbstractVector;
                  pos_label=1)
    length(y_true) == length(y_scores) || throw(DimensionMismatch(
        "y_true and y_scores must have same length"))

    # Get unique thresholds
    sorted_idx = sortperm(y_scores, rev=true)
    thresholds = [Inf; y_scores[sorted_idx]]

    n_pos = sum(y_true .== pos_label)
    n_neg = length(y_true) - n_pos

    # Compute TPR and FPR at each threshold
    tpr = zeros(length(thresholds))
    fpr = zeros(length(thresholds))

    for (i, thresh) in enumerate(thresholds)
        y_pred = y_scores .>= thresh
        tp = sum((y_true .== pos_label) .& y_pred)
        fp = sum((y_true .!= pos_label) .& y_pred)
        tpr[i] = n_pos > 0 ? tp / n_pos : 0.0
        fpr[i] = n_neg > 0 ? fp / n_neg : 0.0
    end

    return (fpr, tpr, thresholds)
end

"""
    auc(fpr::AbstractVector, tpr::AbstractVector)

Compute Area Under the ROC Curve using the trapezoidal rule.

AUC ranges from 0 to 1:
- AUC = 1.0: Perfect classifier
- AUC = 0.5: Random classifier
- AUC < 0.5: Worse than random (predictions inverted)

# Arguments
- `fpr`: False positive rates (from roc_curve)
- `tpr`: True positive rates (from roc_curve)

# Returns
- AUC score
"""
function auc(fpr::AbstractVector, tpr::AbstractVector)
    length(fpr) == length(tpr) || throw(DimensionMismatch(
        "fpr and tpr must have same length"))

    # Sort by fpr for proper integration
    sorted_idx = sortperm(fpr)
    fpr_sorted = fpr[sorted_idx]
    tpr_sorted = tpr[sorted_idx]

    # Trapezoidal integration
    auc_val = 0.0
    for i in 2:length(fpr_sorted)
        auc_val += (fpr_sorted[i] - fpr_sorted[i-1]) *
                   (tpr_sorted[i] + tpr_sorted[i-1]) / 2
    end

    return auc_val
end

"""
    roc_auc_score(y_true::AbstractVector, y_scores::AbstractVector;
                 pos_label=1)

Compute Area Under the ROC Curve directly from labels and scores.

# Arguments
- `y_true`: True binary labels
- `y_scores`: Predicted scores or probabilities
- `pos_label`: Label of positive class

# Returns
- AUC score
"""
function roc_auc_score(y_true::AbstractVector, y_scores::AbstractVector;
                      pos_label=1)
    fpr, tpr, _ = roc_curve(y_true, y_scores; pos_label=pos_label)
    return auc(fpr, tpr)
end

"""
    precision_recall_curve(y_true::AbstractVector, y_scores::AbstractVector;
                          pos_label=1)

Compute precision-recall curve.

# Arguments
- `y_true`: True binary labels
- `y_scores`: Predicted scores or probabilities
- `pos_label`: Label of positive class

# Returns
- `(precision, recall, thresholds)`
"""
function precision_recall_curve(y_true::AbstractVector, y_scores::AbstractVector;
                               pos_label=1)
    length(y_true) == length(y_scores) || throw(DimensionMismatch(
        "y_true and y_scores must have same length"))

    sorted_idx = sortperm(y_scores, rev=true)
    thresholds = y_scores[sorted_idx]

    prec = Float64[]
    rec = Float64[]

    for thresh in unique(thresholds)
        y_pred = y_scores .>= thresh
        m = binary_metrics(y_true, Int.(y_pred); pos_label=pos_label)
        push!(prec, m.precision)
        push!(rec, m.recall)
    end

    return (prec, rec, unique(thresholds))
end

"""
    average_precision(y_true::AbstractVector, y_scores::AbstractVector;
                     pos_label=1)

Compute average precision (AP) from precision-recall curve.

AP summarizes the precision-recall curve as the weighted mean of
precisions at each threshold, with the increase in recall as weight.

# Arguments
- `y_true`: True binary labels
- `y_scores`: Predicted scores or probabilities
- `pos_label`: Label of positive class

# Returns
- Average precision score
"""
function average_precision(y_true::AbstractVector, y_scores::AbstractVector;
                          pos_label=1)
    prec, rec, _ = precision_recall_curve(y_true, y_scores; pos_label=pos_label)

    # Sort by recall for proper integration
    sorted_idx = sortperm(rec)
    rec_sorted = rec[sorted_idx]
    prec_sorted = prec[sorted_idx]

    # Compute area under PR curve
    ap = 0.0
    for i in 2:length(rec_sorted)
        ap += (rec_sorted[i] - rec_sorted[i-1]) * prec_sorted[i]
    end

    return ap
end

# ==============================================================================
# Calibration Metrics
# ==============================================================================

"""
    calibration_curve(y_true::AbstractVector, y_proba::AbstractVector;
                     n_bins=10)

Compute calibration curve (reliability diagram data).

For well-calibrated probabilities, the fraction of positives should
match the mean predicted probability in each bin.

# Arguments
- `y_true`: True binary labels
- `y_proba`: Predicted probabilities
- `n_bins`: Number of bins for calibration

# Returns
- `(mean_predicted, fraction_positive, bin_counts)`
"""
function calibration_curve(y_true::AbstractVector, y_proba::AbstractVector;
                          n_bins=10)
    edges = range(0, 1, length=n_bins+1)
    mean_pred = Float64[]
    frac_pos = Float64[]
    counts = Int[]

    for i in 1:n_bins
        mask = (y_proba .>= edges[i]) .& (y_proba .< edges[i+1])
        if i == n_bins  # Include upper bound in last bin
            mask = mask .| (y_proba .≈ edges[i+1])
        end
        n = sum(mask)
        if n > 0
            push!(mean_pred, mean(y_proba[mask]))
            push!(frac_pos, mean(y_true[mask]))
            push!(counts, n)
        end
    end

    return (mean_pred, frac_pos, counts)
end

"""
    expected_calibration_error(y_true::AbstractVector, y_proba::AbstractVector;
                              n_bins=10)

Compute Expected Calibration Error (ECE).

    ECE = ∑(nₖ/n) |acc(Bₖ) - conf(Bₖ)|

where Bₖ are the bins, acc is accuracy, and conf is mean confidence.

# Arguments
- `y_true`: True binary labels
- `y_proba`: Predicted probabilities
- `n_bins`: Number of bins

# Returns
- ECE score
"""
function expected_calibration_error(y_true::AbstractVector, y_proba::AbstractVector;
                                   n_bins=10)
    mean_pred, frac_pos, counts = calibration_curve(y_true, y_proba; n_bins=n_bins)
    n = length(y_true)
    return sum(counts .* abs.(mean_pred .- frac_pos)) / n
end
