@doc raw"""
    itl_constraints!(EP::Model, inputs::Dict, setup::Dict)

Adds Interface Transfer Limit (ITL) constraints to the transport model.
Only called when `DC_OPF == 0` and `setup["ITLs"] >= 1`.

**Single-interface constraints** (`ITLs >= 1`):

For each interface `i` in `ITL_LINES`, tightens the line-flow bounds set by
the base transmission module:
```math
-\text{pITL\_Rev}_i \leq \Phi_{l,t} \leq \text{pITL\_Fwd}_i
\quad \forall\, l = \text{ITL\_LINES}[i],\; t \in \mathcal{T}
```

**Joint-interface constraints** (`ITLs >= 2`):

For each adjacent-interface pair, adds up to `JointITLCuts` greedy linear
cuts that approximate the joint feasible frontier in the
$(\Phi_{l_1}, \Phi_{l_2})$ plane:
```math
A_1 \cdot \Phi_{l_1,t} + A_2 \cdot \Phi_{l_2,t} \leq C
\quad \forall\, t \in \mathcal{T}
```
The cut coefficients are pre-computed in `load_itl_data!` and stored in
`inputs["JOINT_ITL_PAIRS"]`.
"""
function itl_constraints!(EP::Model, inputs::Dict, setup::Dict)
    println("ITL Constraints")

    T         = inputs["T"]
    ITL_LINES = inputs["ITL_LINES"]
    pITL_Fwd  = inputs["pITL_Fwd"]
    pITL_Rev  = inputs["pITL_Rev"]

    ## ── Single-interface ITL bounds ──────────────────────────────────────────
    @constraints(EP,
        begin
            cITL_Fwd[i = 1:length(ITL_LINES), t = 1:T],
            EP[:vFLOW][ITL_LINES[i], t] <= pITL_Fwd[i]
            cITL_Rev[i = 1:length(ITL_LINES), t = 1:T],
            EP[:vFLOW][ITL_LINES[i], t] >= -pITL_Rev[i]
        end)

    ## ── Joint ITL polygon cuts ────────────────────────────────────────────────
    if setup["ITLs"] >= 2
        for pair in inputs["JOINT_ITL_PAIRS"]
            l1, l2 = pair.l1, pair.l2
            for cut in pair.cuts
                A1, A2, C = cut.A1, cut.A2, cut.C
                @constraint(EP,
                    [t = 1:T],
                    A1 * EP[:vFLOW][l1, t] + A2 * EP[:vFLOW][l2, t] <= C)
            end
        end
    end
end
