# [Wrapper Methods](@id wrapper)

Load `ODEInterface` to use `BVPM2`, `BVPSOL`, or `COLNEW`. Load `BVPInterface` to use `COLSYS`.

```julia
solve(prob::BVProblem, alg; kwargs...)
solve(prob::TwoPointBVProblem, alg; kwargs...)
```

## Full List of Methods

  - BVPM2: Single shooting methods, reduces BVP to an initial value problem and solves the IVP.
  - BVPSOL: Reduces BVP to an initial value problem and solves the IVP. Significantly more stable than Single Shooting.
  - COLNEW: Gauss-Legendre collocation methods for BVP with Ascher's error control adaptivity and mesh refinement.
  - COLSYS: Collocation method for two-point and multipoint boundary value problems.
