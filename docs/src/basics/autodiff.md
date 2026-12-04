# Automatic Differentiation Backends

```@docs
BVPJacobianAlgorithm
```

!!! note
    
    We support ForwardDiff.jl, FiniteDiff.jl, Enzyme.jl, Mooncake.jl and PolyesterForwardDiff.jl(PolyesterForwardDiff only for collocation methods) via DifferentiationInterface.jl. Please refer to
    the [backends page](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/explanation/backends/)
    for more information.

In BoundaryValueDiffEq.jl, automatic differentiation backend should only be wrapped in `BVPJacobianAlgorithm(diffmode, bc_diffmode, nonbc_diffmode)`. `BVPJacobianAlgorithm(diffmode, bc_diffmode, nonbc_diffmode)` supports user-specified mixed automatic differentiation backends in different part of a boundary value problem, and AD choice should depended on the type of boundary value problem:

  - [`BVProblem`](https://docs.sciml.ai/SciMLBase/stable/): Differentiation mode for boundary condition part and non boundary condition part should be specified, for example, `BVPJacobianAlgorithm(; bc_diffmode, nonbc_diffmode)`, default to `BVPJacobianAlgorithm(; bc_diffmode = AutoForwardDiff(), nonbc_diffmode = AutoSparse(AutoForwardDiff()))`.
  - [`TwoPointBVProblem`](https://docs.sciml.ai/SciMLBase/stable/): Differentiation mode for overall solving should be specified, for example, `BVPJacobianAlgorithm(; diffmode)`, default to `BVPJacobianAlgorithm(; diffmode = AutoSparse(AutoForwardDiff()))`.

In BoundaryValueDiffEq.jl, we require AD to obtain the Jacobian of the loss function which contains the collocation equation and boundary condition equations. For `TwoPointBVProblem`, the Jacobian of the loss function is a sparse banded matrix with known sparsity pattern, but for general multi-points `BVProblem`, the Jacobian of the loss function is an almost banded matrix, which has the first several rows as the boundary conditions and the rest as a sparse banded matrix with known sparsity pattern but without the first several rows. In this case, we can specify mixed AD backend in `BVPJacobianAlgorithm` to make the most of the different sparsity pattern to accelerate BVP solving process.

## Boundary sparsity in MIRK

For a general `BVProblem` with a differentiation cache, MIRK tries a global
structural trace of the boundary callback when `bc_diffmode` requests local
sparsity detection. If the global trace needs primal values, `AutoForwardDiff`
can use coloring from a local trace at each Jacobian evaluation. A fresh trace
accounts for dependencies that change between trial states. The automatic trace
supports direct mesh values and uses the selected dense backend when tracing
fails, such as for callbacks that query derivatives or interpolate between nodes.
The dense backend also handles comparison ties where ForwardDiff seeds can affect
the selected branch. An explicitly dense boundary mode uses its backend directly. The
automatic trace assumes the callback's numerical operations are generic over
the AD scalar type. The collocation Jacobian has its own structural pattern.

For large boundary systems, supply a known structural pattern with
`ADTypes.KnownJacobianSparsityDetector`. Include every entry that can become nonzero
at any trial state. The rows are the boundary residuals, and the columns are the
flattened mesh states, ordered by node. A supplied pattern is tied to a fixed mesh.
Adaptive refinement changes the Jacobian size, so set `adaptive = false` when
supplying a fixed pattern. This example uses five mesh nodes.

```julia
using BoundaryValueDiffEqMIRK
using ADTypes: KnownJacobianSparsityDetector
using SparseArrays: sparse
using SparseMatrixColorings: GreedyColoringAlgorithm

f(u, p, t) = 2 .* u
function bc(sol, p, t)
    t0 = first(t)
    u = sol(t0)
    return [u[1] - 1, sol(t0, Val{1})[1] * u[2] - 1]
end

prob = BVProblem(f, bc, [0.0, 1.0], (0.0, 1.0))
pattern = sparse([1, 2, 2], [1, 1, 2], trues(3), 2, 10)
mode = AutoSparse(
    AutoForwardDiff();
    sparsity_detector = KnownJacobianSparsityDetector(pattern),
    coloring_algorithm = GreedyColoringAlgorithm(),
)
alg = MIRK4(jac_alg = BVPJacobianAlgorithm(; bc_diffmode = mode))
sol = solve(prob, alg; dt = 0.25, adaptive = false)
```

An explicitly selected global connectivity tracer can infer a structural pattern for
callbacks that support tracing. If the endpoint RHS rejects those tracers, MIRK
conservatively connects every slope component to every state component at that
endpoint. This can add a quadratic number of stored entries in the state dimension.

## Summary of Finite Differencing Backends

  - [`AutoFiniteDiff`](@extref ADTypes.AutoFiniteDiff): Finite differencing using
    `FiniteDiff.jl`, not optimal but always applicable.

## Summary of Forward Mode AD Backends

  - [`AutoForwardDiff`](@extref ADTypes.AutoForwardDiff): The best choice for dense
    problems.
  - [`AutoPolyesterForwardDiff`](@extref ADTypes.AutoPolyesterForwardDiff): Might be faster
    than [`AutoForwardDiff`](@extref ADTypes.AutoForwardDiff) for large problems. Requires
    `PolyesterForwardDiff.jl` to be installed and loaded.
  - [`AutoEnzyme(; mode = Enzyme.Forward)`](@extref ADTypes.AutoEnzyme): Source transformation forward mode AD.

## Summary of Reverse Mode AD Backends

  - [`AutoEnzyme(; mode = Enzyme.Reverse)`](@extref ADTypes.AutoEnzyme): Source transformation reverse mode AD.
  - [`AutoMooncake(; config = nothing)`](@extref ADTypes.AutoMooncake): Source transformation reverse mode AD.
