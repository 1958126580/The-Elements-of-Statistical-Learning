# ==============================================================================
# PRIM - Patient Rule Induction Method (ESL Section 9.3)
# ==============================================================================
#
# PRIM finds regions of high response (bump hunting) using a patient
# approach of iteratively peeling away low-response observations.
#
# Reference: ESL Section 9.3 - PRIM: Bump Hunting
# ==============================================================================

"""
    PRIM

Patient Rule Induction Method for bump hunting.

From ESL Section 9.3: PRIM finds box-shaped regions with high response mean.
Unlike trees, it uses a patient "peeling" procedure that removes a small
fraction of data at each step.

# Algorithm (Top-Down Peeling)
1. Start with all data in a box B
2. For each face of box B (lower/upper bound on each feature):
   - Consider removing α fraction from that face
   - Compute mean response of remaining data
3. Remove the face that gives highest mean (or smallest decrease)
4. Repeat until box contains ≤ βn observations
5. (Optional) Paste: try enlarging the box

# Properties
- Patient: removes small fraction at each step
- Simple interpretation: hyper-rectangle rules
- Targets regions with high response mean
- Good for rare-event detection

# Fields
- `α::Float64`: Peeling fraction (typically 0.05-0.10)
- `β::Float64`: Minimum support (fraction of data in final box)
- `boxes::Vector{Box}`: Sequence of boxes found
"""
mutable struct PRIM
    α::Float64              # Peeling fraction
    β::Float64              # Minimum support
    n_boxes::Int            # Number of boxes to find
    boxes::Vector{Any}
    box_means::Vector{Float64}
    box_supports::Vector{Float64}
    fitted::Bool
    n_features::Int

    function PRIM(; α::Float64=0.05, β::Float64=0.1, n_boxes::Int=1)
        0 < α < 0.5 || throw(ArgumentError("α must be in (0, 0.5)"))
        0 < β < 1 || throw(ArgumentError("β must be in (0, 1)"))

        new(α, β, n_boxes, Any[], Float64[], Float64[], false, 0)
    end
end

"""
    PRIMBox

A box (hyper-rectangle) defining a region.
"""
struct PRIMBox
    lower::Vector{Float64}
    upper::Vector{Float64}
    support::Float64
    mean_response::Float64
end

function Base.show(io::IO, box::PRIMBox)
    p = length(box.lower)
    print(io, "PRIMBox(p=$p, support=$(round(box.support, digits=3)), mean=$(round(box.mean_response, digits=3)))")
end

"""
    fit!(model::PRIM, X::AbstractMatrix, y::AbstractVector)

Fit PRIM by finding high-response boxes.

Uses the peeling algorithm from ESL Section 9.3.
"""
function fit!(model::PRIM, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_features = p
    model.boxes = Any[]
    model.box_means = Float64[]
    model.box_supports = Float64[]

    remaining_idx = collect(1:n)

    for box_num in 1:model.n_boxes
        if length(remaining_idx) < model.β * n
            break
        end

        X_sub = X[remaining_idx, :]
        y_sub = y[remaining_idx]

        box, box_mean, peeling_path = _peel_one_box(X_sub, y_sub, model.α, model.β)

        push!(model.boxes, box)
        push!(model.box_means, box_mean)
        push!(model.box_supports, length(remaining_idx) / n)

        # Remove points in the box for next iteration
        in_box = _points_in_box(X[remaining_idx, :], box)
        remaining_idx = remaining_idx[.!in_box]
    end

    model.fitted = true
    return model
end

function _peel_one_box(X::AbstractMatrix, y::AbstractVector, α::Float64, β::Float64)
    n, p = size(X)
    min_n = max(ceil(Int, β * n), 1)

    # Initialize box to cover all data
    lower = vec(minimum(X, dims=1))
    upper = vec(maximum(X, dims=1))

    current_idx = collect(1:n)
    peeling_path = [(copy(lower), copy(upper), mean(y), n)]

    while length(current_idx) > min_n
        X_curr = X[current_idx, :]
        y_curr = y[current_idx]
        n_curr = length(current_idx)

        # Number to remove
        n_remove = max(1, floor(Int, α * n_curr))

        best_mean = -Inf
        best_idx = current_idx
        best_face = (0, :lower, 0.0)

        for j in 1:p
            x_j = X_curr[:, j]

            # Lower face: remove smallest values
            thresh_lower = sort(x_j)[min(n_remove + 1, n_curr)]
            keep_lower = x_j .>= thresh_lower
            if sum(keep_lower) >= min_n
                mean_lower = mean(y_curr[keep_lower])
                if mean_lower > best_mean
                    best_mean = mean_lower
                    best_idx = current_idx[keep_lower]
                    best_face = (j, :lower, thresh_lower)
                end
            end

            # Upper face: remove largest values
            thresh_upper = sort(x_j, rev=true)[min(n_remove + 1, n_curr)]
            keep_upper = x_j .<= thresh_upper
            if sum(keep_upper) >= min_n
                mean_upper = mean(y_curr[keep_upper])
                if mean_upper > best_mean
                    best_mean = mean_upper
                    best_idx = current_idx[keep_upper]
                    best_face = (j, :upper, thresh_upper)
                end
            end
        end

        # If no improvement possible, stop
        if best_face[1] == 0
            break
        end

        # Update box and continue
        current_idx = best_idx
        if best_face[2] == :lower
            lower[best_face[1]] = best_face[3]
        else
            upper[best_face[1]] = best_face[3]
        end

        push!(peeling_path, (copy(lower), copy(upper), best_mean, length(current_idx)))
    end

    final_box = PRIMBox(lower, upper, length(current_idx) / size(X, 1), mean(y[current_idx]))

    return final_box, mean(y[current_idx]), peeling_path
end

function _points_in_box(X::AbstractMatrix, box::PRIMBox)
    n = size(X, 1)
    in_box = trues(n)

    for j in eachindex(box.lower)
        in_box .&= (X[:, j] .>= box.lower[j]) .& (X[:, j] .<= box.upper[j])
    end

    return in_box
end

"""
    predict(model::PRIM, X_new::AbstractMatrix)

Predict box membership.

Returns the index of the first box containing each point, or 0 if not in any box.
"""
function predict(model::PRIM, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    box_membership = zeros(Int, n)

    for i in 1:n
        for (j, box) in enumerate(model.boxes)
            if all(box.lower .<= X_new[i, :] .<= box.upper)
                box_membership[i] = j
                break
            end
        end
    end

    return box_membership
end

"""
    predict_response(model::PRIM, X_new::AbstractMatrix)

Predict response mean based on box membership.
"""
function predict_response(model::PRIM, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    membership = predict(model, X_new)
    n = length(membership)
    response = zeros(n)

    for i in 1:n
        if membership[i] > 0
            response[i] = model.box_means[membership[i]]
        else
            # Outside all boxes: use overall mean or zero
            response[i] = 0.0
        end
    end

    return response
end

"""
    get_rules(model::PRIM; feature_names=nothing)

Extract interpretable rules from PRIM boxes.
"""
function get_rules(model::PRIM; feature_names::Union{Nothing, AbstractVector}=nothing)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    if feature_names === nothing
        feature_names = ["X$j" for j in 1:model.n_features]
    end

    rules = String[]

    for (i, box) in enumerate(model.boxes)
        conditions = String[]
        for j in 1:model.n_features
            push!(conditions, "$(round(box.lower[j], digits=3)) ≤ $(feature_names[j]) ≤ $(round(box.upper[j], digits=3))")
        end
        rule = "Box $i: " * join(conditions, " AND ")
        push!(rules, rule)
    end

    return rules
end

"""
    prim_coverage_path(model::PRIM, X::AbstractMatrix, y::AbstractVector)

Analyze the coverage vs. mean response tradeoff.
"""
function prim_coverage_path(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                           α::Float64=0.05, β::Float64=0.01)
    n, p = size(X)

    lower = vec(minimum(X, dims=1))
    upper = vec(maximum(X, dims=1))

    current_idx = collect(1:n)
    path = [(support=1.0, mean=mean(y), n=n)]

    while length(current_idx) > max(ceil(Int, β * n), 1)
        X_curr = X[current_idx, :]
        y_curr = y[current_idx]
        n_curr = length(current_idx)

        n_remove = max(1, floor(Int, α * n_curr))

        best_mean = -Inf
        best_idx = current_idx

        for j in 1:p
            x_j = X_curr[:, j]

            # Lower face
            thresh_lower = sort(x_j)[min(n_remove + 1, n_curr)]
            keep_lower = x_j .>= thresh_lower
            if sum(keep_lower) > 0
                mean_lower = mean(y_curr[keep_lower])
                if mean_lower > best_mean
                    best_mean = mean_lower
                    best_idx = current_idx[keep_lower]
                end
            end

            # Upper face
            thresh_upper = sort(x_j, rev=true)[min(n_remove + 1, n_curr)]
            keep_upper = x_j .<= thresh_upper
            if sum(keep_upper) > 0
                mean_upper = mean(y_curr[keep_upper])
                if mean_upper > best_mean
                    best_mean = mean_upper
                    best_idx = current_idx[keep_upper]
                end
            end
        end

        current_idx = best_idx
        push!(path, (support=length(current_idx)/n, mean=best_mean, n=length(current_idx)))
    end

    return path
end

# Accessor functions
is_fitted(model::PRIM) = model.fitted

function Base.show(io::IO, model::PRIM)
    if model.fitted
        n_boxes = length(model.boxes)
        print(io, "PRIM(α=$(model.α), β=$(model.β), boxes=$n_boxes)")
    else
        print(io, "PRIM(α=$(model.α), β=$(model.β), not fitted)")
    end
end

export PRIM, PRIMBox, predict_response, get_rules, prim_coverage_path
