@doc raw"""
    load_itl_data!(setup::Dict, system_path::AbstractString, inputs::Dict)

Loads Interface Transfer Limit (ITL) data from the `ITLs/` subdirectory under
`system_path`.  Only called when `setup["ITLs"] >= 1` and the transport model
(`DC_OPF == 0`) is active.

**Single-interface ITLs** (`ITLs >= 1`):

Reads `ITLs/itl.csv` and, for each interface row, finds the corresponding GenX
transmission line via the network-map matrix.  Stores per-line forward and
reverse ITL bounds (scaled to match `vFLOW` units) in `inputs`.

**Joint ITL cuts** (`ITLs >= 2`):

Reads `joint_ITLs/pairs.csv` and the companion `{pair_id}_frontier.csv` for
each adjacent-interface pair.  Runs a greedy polygon-cut algorithm to select
`setup["JointITLCuts"]` linear constraints that approximate the joint feasible
region.  Stores the resulting coefficients in `inputs["JOINT_ITL_PAIRS"]`.
"""
function load_itl_data!(setup::Dict, system_path::AbstractString, inputs::Dict)
    scale_factor = setup["ParameterScale"] == 1 ? ModelScalingFactor : 1

    ## ── Build (start_zone, end_zone) → line-index lookup ────────────────────
    L = inputs["L"]
    pNet_Map = inputs["pNet_Map"]
    line_start = [findfirst(==(1), pNet_Map[l, :]) for l in 1:L]
    line_end   = [findfirst(==(-1), pNet_Map[l, :]) for l in 1:L]
    line_lookup = Dict((line_start[l], line_end[l]) => l for l in 1:L)

    ## ── Single-interface ITLs ─────────────────────────────────────────────────
    itl_path = joinpath(system_path, "ITLs", "itl.csv")
    if !isfile(itl_path)
        @warn "ITLs >= 1 but $itl_path not found; no ITL constraints will be added."
        inputs["ITL_LINES"]    = Int[]
        inputs["pITL_Fwd"]     = Float64[]
        inputs["pITL_Rev"]     = Float64[]
        inputs["ITL_dir"]      = Int[]
        inputs["ITL_line_idx"] = Dict{Int,Int}()
        inputs["JOINT_ITL_PAIRS"] = NamedTuple[]
        return
    end

    itl_df = load_dataframe(itl_path)

    itl_lines = Int[]
    dir_map   = Dict{Int,Int}()
    fwd_map   = Dict{Int,Float64}()
    rev_map   = Dict{Int,Float64}()

    for row in eachrow(itl_df)
        fz  = Int(row[:From_Zone])
        tz  = Int(row[:To_Zone])
        fwd = Float64(row[:Forward_ITL_MW]) / scale_factor
        rev = Float64(row[:Reverse_ITL_MW]) / scale_factor

        if haskey(line_lookup, (fz, tz))
            l = line_lookup[(fz, tz)]
            fwd_map[l] = fwd
            rev_map[l] = rev
            dir_map[l] = 1
            push!(itl_lines, l)
        elseif haskey(line_lookup, (tz, fz))
            # GenX line runs in the reverse direction: swap forward/reverse bounds
            l = line_lookup[(tz, fz)]
            fwd_map[l] = rev   # max positive vFLOW = reverse-direction ITL
            rev_map[l] = fwd   # max negative vFLOW magnitude = forward-direction ITL
            dir_map[l] = -1
            push!(itl_lines, l)
        else
            @warn "ITL interface $fz→$tz has no matching GenX line; skipping."
        end
    end

    sort!(itl_lines)
    itl_idx = Dict(l => i for (i, l) in enumerate(itl_lines))

    inputs["ITL_LINES"]    = itl_lines
    inputs["pITL_Fwd"]     = [fwd_map[l] for l in itl_lines]
    inputs["pITL_Rev"]     = [rev_map[l] for l in itl_lines]
    inputs["ITL_dir"]      = [dir_map[l] for l in itl_lines]
    inputs["ITL_line_idx"] = itl_idx

    println("ITLs/itl.csv: loaded $(length(itl_lines)) interface(s)")

    ## ── Joint ITL cuts ────────────────────────────────────────────────────────
    if setup["ITLs"] >= 2
        _load_joint_itl_data!(setup, system_path, inputs, line_lookup, scale_factor)
    else
        inputs["JOINT_ITL_PAIRS"] = NamedTuple[]
    end
end

## ── Joint ITL helper ─────────────────────────────────────────────────────────

function _load_joint_itl_data!(setup::Dict,
                                system_path::AbstractString,
                                inputs::Dict,
                                line_lookup::Dict,
                                scale_factor::Real)
    pairs_path = joinpath(system_path, "joint_ITLs", "pairs.csv")
    if !isfile(pairs_path)
        @warn "ITLs >= 2 but $pairs_path not found; no joint ITL constraints will be added."
        inputs["JOINT_ITL_PAIRS"] = NamedTuple[]
        return
    end

    pairs_df = load_dataframe(pairs_path)
    itl_idx  = inputs["ITL_line_idx"]
    n_cuts   = setup["JointITLCuts"]

    joint_pairs = NamedTuple[]

    for row in eachrow(pairs_df)
        pair_id = string(row[:Pair_ID])
        f1, t1  = Int(row[:IFC1_From]), Int(row[:IFC1_To])
        f2, t2  = Int(row[:IFC2_From]), Int(row[:IFC2_To])

        # Find GenX lines and direction signs for each interface
        l1, dir1 = _find_line(line_lookup, f1, t1)
        l2, dir2 = _find_line(line_lookup, f2, t2)

        if l1 === nothing
            @warn "Joint ITL pair $pair_id: no GenX line for interface $f1→$t1; skipping."
            continue
        end
        if l2 === nothing
            @warn "Joint ITL pair $pair_id: no GenX line for interface $f2→$t2; skipping."
            continue
        end
        if !haskey(itl_idx, l1) || !haskey(itl_idx, l2)
            @warn "Joint ITL pair $pair_id: one or both lines missing from single-ITL data; skipping."
            continue
        end

        # Read frontier file
        fpath = joinpath(system_path, "joint_ITLs", "$(pair_id)_frontier.csv")
        if !isfile(fpath)
            @warn "Joint ITL frontier file $fpath not found; skipping pair $pair_id."
            continue
        end
        frontier_df = load_dataframe(fpath)

        # Frontier columns are named F_{from}_{to}_MW
        col1 = Symbol("F_$(f1)_$(t1)_MW")
        col2 = Symbol("F_$(f2)_$(t2)_MW")
        if !hasproperty(frontier_df, col1) || !hasproperty(frontier_df, col2)
            @warn "Joint ITL frontier $fpath missing expected columns $col1 / $col2; skipping."
            continue
        end

        # Frontier coordinates in scaled units (matching vFLOW)
        xs = Float64.(frontier_df[!, col1]) ./ scale_factor
        ys = Float64.(frontier_df[!, col2]) ./ scale_factor

        # Bounding rectangle in the From→To (ITL) convention
        i1, i2 = itl_idx[l1], itl_idx[l2]
        x_hi =  dir1 > 0 ? inputs["pITL_Fwd"][i1] : inputs["pITL_Rev"][i1]
        x_lo = -(dir1 > 0 ? inputs["pITL_Rev"][i1] : inputs["pITL_Fwd"][i1])
        y_hi =  dir2 > 0 ? inputs["pITL_Fwd"][i2] : inputs["pITL_Rev"][i2]
        y_lo = -(dir2 > 0 ? inputs["pITL_Rev"][i2] : inputs["pITL_Fwd"][i2])

        # Cap cuts by number of frontier edges
        k = min(n_cuts, length(xs))
        raw_cuts = _select_itl_cuts(xs, ys, x_lo, x_hi, y_lo, y_hi, k)

        # Convert from ITL (From→To) convention to GenX vFLOW convention:
        #   F1 = dir1 * vFLOW[l1],  F2 = dir2 * vFLOW[l2]
        # so  a*F1 + b*F2 <= c  →  (a*dir1)*vFLOW[l1] + (b*dir2)*vFLOW[l2] <= c
        cuts = [(A1 = a * dir1, A2 = b * dir2, C = c) for (a, b, c) in raw_cuts]

        push!(joint_pairs,
              (l1 = l1, l2 = l2, pair_id = pair_id, cuts = cuts))
    end

    inputs["JOINT_ITL_PAIRS"] = joint_pairs
    println("joint_ITLs/pairs.csv: loaded $(length(joint_pairs)) joint pair(s)")
end

## Returns (line_index, dir_sign) or (nothing, 0) if not found
function _find_line(line_lookup::Dict, from_zone::Int, to_zone::Int)
    if haskey(line_lookup, (from_zone, to_zone))
        return line_lookup[(from_zone, to_zone)], 1
    elseif haskey(line_lookup, (to_zone, from_zone))
        return line_lookup[(to_zone, from_zone)], -1
    end
    return nothing, 0
end

## ── Polygon cut selection ─────────────────────────────────────────────────────

@doc raw"""
    _select_itl_cuts(xs, ys, x_lo, x_hi, y_lo, y_hi, n_cuts)

Greedy selection of up to `n_cuts` linear half-plane constraints that
approximate a convex polygon (given as CCW-ordered vertices `xs`, `ys`) within
the bounding rectangle `[x_lo, x_hi] × [y_lo, y_hi]`.

At each step, all unused polygon edges are evaluated and the one whose
supporting half-plane removes the most area from the current feasible region
is selected.  The feasible region is updated after each selection.

Returns a `Vector` of `(a, b, c)` tuples representing constraints
`a*x + b*y <= c`, where `(a, b)` is the outward edge normal.
"""
function _select_itl_cuts(xs, ys, x_lo, x_hi, y_lo, y_hi, n_cuts)
    # Initial feasible region: bounding rectangle in CCW order
    current_region = NTuple{2,Float64}[
        (x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)]
    current_area = _polygon_area(current_region)

    n    = length(xs)
    used = falses(n)
    cuts = NTuple{3,Float64}[]

    for _ in 1:n_cuts
        best_idx       = 0
        best_reduction = -Inf
        best_abc       = (0.0, 0.0, 0.0)

        for i in 1:n
            used[i] && continue
            j  = mod1(i + 1, n)
            dx = xs[j] - xs[i]
            dy = ys[j] - ys[i]
            # Skip degenerate (zero-length) edges — common when multiple frontier
            # samples land on the same polygon vertex.
            (abs(dx) + abs(dy) < 1e-9) && continue

            # Outward normal for CCW polygon edge i→j: n = (dy, -dx)
            # Supporting half-plane (interior on the left): a*x + b*y <= c
            a = dy;  b = -dx;  c = a * xs[i] + b * ys[i]

            clipped   = _clip_polygon(current_region, a, b, c)
            reduction = current_area - _polygon_area(clipped)

            if reduction > best_reduction
                best_reduction = reduction
                best_idx       = i
                best_abc       = (a, b, c)
            end
        end

        best_idx == 0 && break   # no edge improved the region further
        used[best_idx] = true
        push!(cuts, best_abc)
        current_region = _clip_polygon(current_region, best_abc[1], best_abc[2], best_abc[3])
        current_area   = _polygon_area(current_region)
    end

    return cuts
end

# Sutherland–Hodgman polygon clipping against the half-plane a*x + b*y <= c.
function _clip_polygon(vertices::Vector{NTuple{2,Float64}}, a::Float64, b::Float64, c::Float64)
    n = length(vertices)
    n == 0 && return vertices
    result = NTuple{2,Float64}[]
    for i in 1:n
        cur = vertices[i]
        nxt = vertices[mod1(i + 1, n)]
        cur_in = a * cur[1] + b * cur[2] <= c + 1e-10
        nxt_in = a * nxt[1] + b * nxt[2] <= c + 1e-10
        cur_in && push!(result, cur)
        if cur_in != nxt_in
            denom = a * (nxt[1] - cur[1]) + b * (nxt[2] - cur[2])
            t     = (c - a * cur[1] - b * cur[2]) / denom
            push!(result, (cur[1] + t * (nxt[1] - cur[1]),
                           cur[2] + t * (nxt[2] - cur[2])))
        end
    end
    return result
end

# Shoelace formula for the area of a polygon given as a vertex list.
function _polygon_area(vertices::Vector{NTuple{2,Float64}})
    n = length(vertices)
    n < 3 && return 0.0
    s = 0.0
    for i in 1:n
        j  = mod1(i + 1, n)
        s += vertices[i][1] * vertices[j][2] - vertices[j][1] * vertices[i][2]
    end
    return abs(s) / 2
end
