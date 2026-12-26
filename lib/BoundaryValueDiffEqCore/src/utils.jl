"""
    _unwrap_val(x)

Return the value carried by `Val(x)`, or return `x` unchanged for non-`Val` inputs.
"""
_unwrap_val(::Val{B}) where {B} = B
_unwrap_val(B) = B

recursive_length(x::Vector{<:AbstractArray}) = sum(length, x)
recursive_length(x::Vector{<:DiffCache}) = sum(xᵢ -> length(xᵢ.u), x)

"""
    recursive_flatten(x)

Flatten a vector of array-like states into a single vector.
"""
function recursive_flatten(x::Vector{<:AbstractArray})
    y = zero(first(x), recursive_length(x))
    recursive_flatten!(y, x)
    return y
end

"""
    recursive_flatten!(y, x)

Flatten a vector of array-like states into the preallocated vector `y`.
"""
@views function recursive_flatten!(y::AbstractVector, x::Vector{<:AbstractArray})
    i = 0
    for xᵢ in x
        copyto!(y[(i + 1):(i + length(xᵢ))], xᵢ)
        i += length(xᵢ)
    end
    return y
end

"""
    recursive_flatten_twopoint!(y, x, sizes)

Flatten a two-point boundary value state vector while preserving the endpoint block sizes.
"""
@views function recursive_flatten_twopoint!(y::AbstractVector, x::Vector{<:AbstractArray}, sizes)
    x_, xiter = first(x), x[2:end]
    copyto!(y[1:prod(sizes[1])], x_[1:prod(sizes[1])])
    i = prod(sizes[1])
    for xᵢ in xiter
        copyto!(y[(i + 1):(i + length(xᵢ))], xᵢ)
        i += length(xᵢ)
    end
    copyto!(y[(i + 1):(i + prod(sizes[2]))], x_[(end - prod(sizes[2]) + 1):end])
    return y
end

"""
    recursive_unflatten!(y, x)

Copy a flattened vector `x` back into the array-like storage `y`.
"""
@views function recursive_unflatten!(y::Vector{<:AbstractArray}, x::AbstractVector)
    i = 0
    for yᵢ in y
        copyto!(yᵢ, x[(i + 1):(i + length(yᵢ))])
        i += length(yᵢ)
    end
    return y
end

@views function recursive_unflatten!(y::Vector{<:DiffCache}, x::AbstractVector)
    return recursive_unflatten!(get_tmp.(y, (x,)), x)
end

@views function recursive_unflatten!(y::AbstractVectorOfArray, x::AbstractVector)
    i = 0
    for yᵢ in y.u
        copyto!(yᵢ, x[(i + 1):(i + length(yᵢ))])
        i += length(yᵢ)
    end
    return y
end

"""
    diff!(dx, x)

Write the forward differences of `x` into `dx`.
"""
function diff!(dx, x)
    for i in eachindex(dx)
        dx[i] = x[i + 1] - x[i]
    end
    return dx
end

"""
    __maybe_matmul!(z, A, b, alpha = one(eltype(z)), beta = zero(eltype(z)))

Compute `z = alpha * A * b + beta * z`, using a fallback loop for array types where
`mul!` is not appropriate.
"""
function __maybe_matmul!(z::AbstractArray, A, b, α = eltype(z)(1), β = eltype(z)(0))
    return mul!(z, A, b, α, β)
end

# NOTE: We can implement it as mul! as above but then we pay the cost of moving
#       `w` to the GPU too many times. Instead if we iterate of w and w′ we save
#       that cost. Our main cost is anyways going to be due to a large `u0` and
#       we are going to use GPUs for that
@views function __maybe_matmul!(z, A, b, α = eltype(z)(1), β = eltype(z)(0))
    @simd ivdep for j in eachindex(b)
        @inbounds @. z = α * A[:, j] * b[j] + β * z
    end
    return z
end

"""
    interval(mesh, t)

Find the interval that `t` belongs to in `mesh`. Assumes that `mesh` is sorted.
"""
function interval(mesh, t)
    return clamp(searchsortedfirst(mesh, t) - 1, 1, length(mesh) - 1)
end

## Easier to dispatch
"""
    eval_bc_residual(problem_type, bc, sol, p, t)

Evaluate an out-of-place boundary condition residual for standard, two-point, and
second-order boundary value problem forms.
"""
eval_bc_residual(pt, bc::BC, sol, p) where {BC} = eval_bc_residual(pt, bc, sol, p, sol.t)
eval_bc_residual(_, bc::BC, sol, p, t) where {BC} = bc(sol, p, t)
function eval_bc_residual(
        ::TwoPointBVProblem, (bca, bcb)::BC, sol::AbstractVectorOfArray, p, t
    ) where {BC}
    ua = sol[:, 1]
    ub = sol[:, end]
    resida = bca(__maybe_scalar_state(ua), p)
    residb = bcb(__maybe_scalar_state(ub), p)
    return (resida, residb)
end
function eval_bc_residual(
        ::TwoPointBVProblem, (bca, bcb)::BC, sol::AbstractArray, p, t
    ) where {BC}
    ua = first(sol)
    ub = last(sol)
    resida = bca(__maybe_scalar_state(ua), p)
    residb = bcb(__maybe_scalar_state(ub), p)
    return (resida, residb)
end

"""
    eval_bc_residual!(resid, problem_type, bc!, sol, p, t)

Evaluate an in-place boundary condition residual into `resid` for standard, two-point,
and second-order boundary value problem forms.
"""
function eval_bc_residual!(resid, pt, bc!::BC, sol, p) where {BC}
    return eval_bc_residual!(resid, pt, bc!, sol, p, sol.t)
end
eval_bc_residual!(resid, _, bc!::BC, sol, p, t) where {BC} = bc!(resid, sol, p, t)
@views function eval_bc_residual!(
        resid, ::TwoPointBVProblem, (bca!, bcb!)::BC,
        sol::AbstractVectorOfArray, p, t
    ) where {BC}
    ua = sol.u[1]
    ub = sol.u[end]
    bca!(resid.resida, ua, p)
    bcb!(resid.residb, ub, p)
    return resid
end
@views function eval_bc_residual!(
        resid, ::TwoPointBVProblem, (bca!, bcb!)::BC, sol::AbstractArray, p, t
    ) where {BC}
    ua = first(sol)
    ub = last(sol)
    bca!(resid.resida, ua, p)
    bcb!(resid.residb, ub, p)
    return resid
end
@views function eval_bc_residual!(
        resid::Tuple, ::TwoPointBVProblem, (bca!, bcb!)::BC,
        sol::AbstractVectorOfArray, p, t
    ) where {BC}
    ua = sol.u[1]
    ub = sol.u[end]
    bca!(resid[1], ua, p)
    bcb!(resid[2], ub, p)
    return resid
end
@views function eval_bc_residual!(
        resid::Tuple, ::TwoPointBVProblem, (bca!, bcb!)::BC,
        sol::AbstractArray, p, t
    ) where {BC}
    ua = first(sol)
    ub = last(sol)
    bca!(resid[1], ua, p)
    bcb!(resid[2], ub, p)
    return resid
end
@views function eval_bc_residual!(
        resid::Tuple, ::TwoPointBVProblem, (bca!, bcb!)::BC,
        sol::SciMLBase.ODESolution, p, t
    ) where {BC}
    ua = sol.u[1]
    ub = sol.u[end]
    bca!(resid[1], ua, p)
    bcb!(resid[2], ub, p)
    return resid
end

function eval_bc_residual(::StandardSecondOrderBVProblem, bc::BC, y, dy, p, t) where {BC}
    res_bc = bc(dy, y, p, t)
    return res_bc
end
function eval_bc_residual(
        ::TwoPointSecondOrderBVProblem, (bca, bcb)::BC,
        sol::AbstractVectorOfArray, p, t
    ) where {BC}
    L = length(t)
    ua = sol[:, 1]
    ub = sol[:, L]
    dua = sol[:, L + 1]
    dub = sol[:, end]
    return vcat(bca(dua, ua, p), bcb(dub, ub, p))
end
function eval_bc_residual(
        ::TwoPointSecondOrderBVProblem, (bca, bcb)::BC, sol::AbstractArray, p, t
    ) where {BC}
    L = length(t)
    ua = first(sol)
    ub = sol[L]
    dua = sol[L + 1]
    dub = last(sol)
    return vcat(bca(dua, ua, p), bcb(dub, ub, p))
end

function eval_bc_residual!(resid, ::StandardBVProblem, bc!::BC, sol, p, t) where {BC}
    return bc!(resid, sol, p, t)
end

function eval_bc_residual!(
        resid, ::StandardSecondOrderBVProblem, bc!::BC, sol, dsol, p, t
    ) where {BC}
    return bc!(resid, dsol, sol, p, t)
end

function eval_bc_residual!(
        resid::AbstractArray{<:AbstractArray},
        ::StandardSecondOrderBVProblem, bc!::BC, sol, dsol, p, t
    ) where {BC}
    M = length(sol.u[1])
    res_bc = vcat(resid[1], resid[2])
    bc!(res_bc, dsol, sol, p, t)
    copyto!(resid[1], res_bc[1:M])
    return copyto!(resid[2], res_bc[(M + 1):end])
end

function eval_bc_residual!(
        resid, ::TwoPointSecondOrderBVProblem, (bca!, bcb!)::BC,
        sol::AbstractVectorOfArray, p, t
    ) where {BC}
    L = length(t)
    ua = sol[:, 1]
    ub = sol[:, L]
    dua = sol[:, L + 1]
    dub = sol[:, end]
    bca!(resid[1], dua, ua, p)
    return bcb!(resid[2], dub, ub, p)
end
function eval_bc_residual!(
        resid, ::TwoPointSecondOrderBVProblem,
        (bca!, bcb!)::BC, sol::AbstractArray, p, t
    ) where {BC}
    L = length(t)
    ua = first(sol)
    ub = sol[L]
    dua = sol[L + 1]
    dub = last(sol)
    bca!(resid[1], dua, ua, p)
    return bcb!(resid[2], dub, ub, p)
end

"""
    __resize!(x, n, M)

Resizes the input `x` to length `n` and returns the resized array. If `n` is less than the
length of `x`, it truncates the array. If `n` is greater than the length of `x`, it appends
zeros to the array.

!!! note

    We use `last` since the `first` might not conform to the same structure. For example, in the case of residuals
"""
function __resize!(x::AbstractVector{<:AbstractArray}, n, M)
    N = n - length(x)
    N == 0 && return x
    N > 0 ? append!(x, [zero(last(x)) for _ in 1:N]) : resize!(x, n)
    return x
end

__resize!(::Nothing, n, _) = nothing
__resize!(::Nothing, n, _, _) = nothing

function __resize!(x::AbstractVector{<:DiffCache}, n, M)
    N = n - length(x)
    N == 0 && return x
    if N > 0
        chunksize = pickchunksize(M * (N + length(x)))
        append!(x, [__maybe_allocate_diffcache(last(x), chunksize) for _ in 1:N])
    else
        resize!(x, n)
    end
    return x
end

function __resize!(x::AbstractVectorOfArray, n, M)
    N = n - length(x)
    N == 0 && return x
    N > 0 ? append!(x, VectorOfArray([safe_similar(last(x)) for _ in 1:N])) : resize!(x, n)
    return x
end

"Helper function to check if a positive `dt` was passed, switched on by `check`."
positive_dt(check, dt) = check && dt ≤ zero(dt) && throw(ArgumentError("dt must be positive"))

## Problem with Initial Guess
"""
    __extract_problem_details(prob; kwargs...)

Extract solver setup information from a BVP, including in-place status, state element type,
state dimension, subinterval count, and starting state.
"""
function __extract_problem_details(prob; kwargs...)
    return __extract_problem_details(prob, prob.u0; kwargs...)
end
function __extract_problem_details(prob, u0::Number; dt = 0.0, check_positive_dt::Bool = false, kwargs...)
    # Scalar BVP
    positive_dt(check_positive_dt, dt)
    t₀, t₁ = prob.tspan
    return Val(true), typeof(u0), 1, Int(cld(t₁ - t₀, dt)), [u0]
end
function __extract_problem_details(prob, u0::AbstractVector{<:AbstractArray}; kwargs...)
    # Problem has Initial Guess
    _u0 = first(u0)
    return Val(true), eltype(_u0), length(_u0), (length(u0) - 1), _u0
end
function __extract_problem_details(prob, u0::AbstractVectorOfArray; kwargs...)
    # Problem has Initial Guess
    _u0 = first(u0.u)
    return Val(true), eltype(_u0), length(_u0), (length(u0.u) - 1), _u0
end
function __extract_problem_details(
        prob, u0::AbstractArray; dt = 0.0,
        check_positive_dt::Bool = false, tune_parameters::Bool = false
    )
    # Problem does not have Initial Guess
    positive_dt(check_positive_dt, dt)
    t₀, t₁ = prob.tspan
    if tune_parameters
        prob.p isa SciMLBase.NullParameters &&
            throw(ArgumentError("`tune_parameters` is true but `prob.p` is not set."))
        new_u = vcat(u0, __tunable_part(prob.p))
        return Val(false), eltype(new_u), length(new_u), Int(cld(t₁ - t₀, dt)), new_u
    end
    return Val(false), eltype(u0), length(u0), Int(cld(t₁ - t₀, dt)), prob.u0
end
function __extract_problem_details(
        prob, f::F; dt = 0.0, check_positive_dt::Bool = false,
        tune_parameters::Bool = false
    ) where {F <: Function}
    # Problem passes in a initial guess function
    positive_dt(check_positive_dt, dt)

    u0 = __initial_guess(f, prob.p, prob.tspan[1]; tune_parameters)
    t₀, t₁ = prob.tspan
    return Val(true), eltype(u0), length(u0), Int(cld(t₁ - t₀, dt)), u0
end

function __extract_problem_details(
        prob, u0::SciMLBase.ODESolution; dt = 0.0,
        check_positive_dt::Bool = false, tune_parameters::Bool = false
    )
    # Problem passes in a initial guess function
    _u0 = first(u0.u)
    _t = u0.t
    if tune_parameters
        new_u = vcat(_u0, __tunable_part(prob.p))
        return Val(false), eltype(new_u), length(new_u), Int(cld(t₁ - t₀, dt)), new_u
    end
    return Val(true), eltype(_u0), length(_u0), (length(_t) - 1), _u0
end

"""
    __initial_guess(f, p, t; tune_parameters = false)

Evaluate an initial guess function with the supported `(p, t)` calling convention.
"""
function __initial_guess(f::F, p::P, t::T; tune_parameters = false) where {F, P, T}
    if hasmethod(f, Tuple{P, T})
        tune_parameters && return vcat(f(p, t), __tunable_part(p))
        return f(p, t)
    elseif hasmethod(f, Tuple{T})
        Base.depwarn(
            "initial guess function must take 2 inputs `(p, t)` instead of just \
                     `t`. The single argument version has been deprecated and will be \
                     removed in the next major release of SciMLBase.",
            :__initial_guess
        )
        tune_parameters && return vcat(f(t), __tunable_part(p))
        return f(t)
    else
        throw(ArgumentError("`initial_guess` must be a function of the form `f(p, t)`"))
    end
end

"""
    __tunable_part(p)

Return the SciMLStructures tunable portion of `p`, or `p` itself for plain parameter
containers.
"""
function __tunable_part(p)
    if SciMLStructures.isscimlstructure(p)
        part, _ = SciMLStructures.canonicalize(SciMLStructures.Tunable(), p)
        return part
    else
        p
    end
end

"""
    __get_bcresid_prototype(prob, u)

Construct the boundary condition residual prototype and its shape metadata for `prob`.
"""
function __get_bcresid_prototype(prob::BVProblem, u)
    return __get_bcresid_prototype(prob.problem_type, prob, u)
end
function __get_bcresid_prototype(::TwoPointBVProblem, prob::BVProblem, u)
    prototype = if prob.f.bcresid_prototype !== nothing
        prob.f.bcresid_prototype.x
    else
        u₀ = __maybe_scalar_state(u)
        first(prob.f.bc)(u₀, prob.p), last(prob.f.bc)(u₀, prob.p)
    end
    return prototype, size.(prototype)
end
function __get_bcresid_prototype(::StandardBVProblem, prob::BVProblem, u)
    prototype = prob.f.bcresid_prototype !== nothing ? prob.f.bcresid_prototype : zero(u)
    return prototype, size(prototype)
end

function __get_bcresid_prototype(::TwoPointSecondOrderBVProblem, prob::BVProblem, u)
    prototype = if prob.f.bcresid_prototype !== nothing
        prob.f.bcresid_prototype.x
    else
        first(prob.f.bc)(u, prob.p), last(prob.f.bc)(u, prob.p)
    end
    return prototype, size.(prototype)
end
function __get_bcresid_prototype(::StandardSecondOrderBVProblem, prob::BVProblem, u)
    prototype = prob.f.bcresid_prototype !== nothing ? prob.f.bcresid_prototype :
        __zeros_like(u)
    return prototype, size(prototype)
end

"""
    safe_similar(x, dims...)

Allocate `similar(x, dims...)` and initialize numeric storage with zeros.
"""
@inline function safe_similar(x::AbstractArray{<:T}, args...) where {T <: Number}
    y = similar(x, args...)
    fill!(y, T(0))
    return y
end

@inline function __fill_like(v, x, args...)
    y = similar(x, args...)
    fill!(y, v)
    return y
end

@inline __ones_like(args...) = __fill_like(1, args...)
@inline __zeros_like(args...) = __fill_like(0, args...)

@inline __safe_vec(x) = vec(x)
@inline __safe_vec(x::Tuple) = mapreduce(__safe_vec, vcat, x)

"""
    __vec(x)

Convert scalar, array, or tuple states to a vector representation.
"""
@inline __vec(x::Number) = [x]
@inline __vec(x::AbstractArray) = vec(x)
@inline __vec(x::Tuple) = mapreduce(__vec, vcat, x)

@inline __maybe_scalar_state(x::Number) = x
@inline function __maybe_scalar_state(x::AbstractArray)
    return length(x) == 1 ? first(x) : x
end
@inline function __maybe_scalar_state(x::Tuple)
    return length(x) == 1 ? first(x) : x
end
@inline __maybe_scalar_state(x) = x

# Restructure Non-Vector Inputs
"""
    __vec_f!(du, u, p, t, f!, u_size)

Call an in-place problem function on reshaped non-vector state storage.
"""
function __vec_f!(du, u, p, t, f!, u_size)
    f!(reshape(du, u_size), reshape(u, u_size), p, t)
    return nothing
end

"""
    __vec_f(u, p, t, f, u_size)

Call an out-of-place problem function on reshaped non-vector state storage and vectorize
the result.
"""
__vec_f(u, p, t, f, u_size) = vec(f(reshape(u, u_size), p, t))

"""
    __vec_bc!(resid, sol, p, t, bc!, resid_size, u_size)

Call an in-place boundary condition on reshaped non-vector residual and state storage.
"""
function __vec_bc!(resid, sol, p, t, bc!, resid_size, u_size)
    bc!(reshape(resid, resid_size), sol, p, t)
    return nothing
end

function __vec_bc!(resid, sol, p, bc!, resid_size, u_size)
    bc!(reshape(resid, resid_size), reshape(sol, u_size), p)
    return nothing
end

"""
    __vec_bc(sol, p, t, bc, u_size)

Call an out-of-place boundary condition on reshaped non-vector state storage and vectorize
the result.
"""
__vec_bc(sol, p, t, bc, u_size) = vec(bc(sol, p, t))
__vec_bc(sol, p, bc, u_size) = vec(bc(reshape(sol, u_size), p))

# Restructure Non-Vector Inputs
function __vec_f!(ddu, du, u, p, t, f!, u_size)
    f!(reshape(ddu, u_size), reshape(du, u_size), reshape(u, u_size), p, t)
    return nothing
end

__vec_f(du, u, p, t, f, u_size) = vec(f(reshape(du, u_size), reshape(u, u_size), p, t))

"""
    __vec_so_bc!(resid, dsol, sol, p, t, bc!, resid_size, u_size)

Call an in-place second-order boundary condition on reshaped derivative and state storage.
"""
function __vec_so_bc!(resid, dsol, sol, p, t, bc!, resid_size, u_size)
    bc!(
        reshape(resid, resid_size), __restructure_sol(dsol, u_size),
        __restructure_sol(sol, u_size), p, t
    )
    return nothing
end

function __vec_so_bc!(resid, dsol, sol, p, bc!, resid_size, u_size)
    bc!(reshape(resid, resid_size), reshape(dsol, u_size), reshape(sol, u_size), p)
    return nothing
end

"""
    __vec_so_bc(dsol, sol, p, t, bc, u_size)

Call an out-of-place second-order boundary condition on reshaped derivative and state
storage and vectorize the result.
"""
function __vec_so_bc(dsol, sol, p, t, bc, u_size)
    return vec(bc(__restructure_sol(dsol, u_size), __restructure_sol(sol, u_size), p, t))
end
function __vec_so_bc(dsol, sol, p, bc, u_size)
    return vec(bc(reshape(dsol, u_size), reshape(sol, u_size), p))
end

"""
    __get_non_sparse_ad(ad)

Return the dense AD backend inside `AutoSparse`, or return non-sparse backends unchanged.
"""
@inline __get_non_sparse_ad(ad::AbstractADType) = ad
@inline __get_non_sparse_ad(ad::AutoSparse) = ADTypes.dense_ad(ad)

# Restructure Solution
"""
    __restructure_sol(sol, u_size)

Reshape stored solution values to the original non-vector state shape `u_size`.
"""
function __restructure_sol(sol::AbstractVectorOfArray, u_size)
    (size(first(sol.u)) == u_size) && return sol
    return VectorOfArray(map(Base.Fix2(reshape, u_size), sol.u))
end
function __restructure_sol(sol::AbstractArray{<:AbstractArray}, u_size)
    (size(first(sol)) == u_size) && return sol
    return map(Base.Fix2(reshape, u_size), sol)
end

"""
    __internal_nlsolve_problem(prob, resid_prototype, u0, args...; kwargs...)

Construct the internal `NonlinearProblem` or `NonlinearLeastSquaresProblem` for a BVP
discretization.
"""
@inline function __internal_nlsolve_problem(
        ::BVProblem{uType, tType, iip, nlls}, resid_prototype,
        u0, args...; kwargs...
    ) where {uType, tType, iip, nlls}
    if nlls
        return NonlinearLeastSquaresProblem(args...; kwargs...)
    else
        return NonlinearProblem(args...; kwargs...)
    end
end

@inline function __internal_nlsolve_problem(
        bvp::BVProblem{uType, tType, iip, Nothing}, resid_prototype,
        u0, args...; kwargs...
    ) where {uType, tType, iip}
    return __internal_nlsolve_problem(
        bvp, length(resid_prototype), length(u0), args...; kwargs...
    )
end

@inline function __internal_nlsolve_problem(
        ::BVProblem{uType, tType, iip, Nothing}, l1::Int,
        l2::Int, args...; kwargs...
    ) where {uType, tType, iip}
    if l1 != l2
        return NonlinearLeastSquaresProblem(args...; kwargs...)
    else
        return NonlinearProblem(args...; kwargs...)
    end
end

@inline function __internal_nlsolve_problem(
        ::SecondOrderBVProblem{uType, tType, iip, nlls}, resid_prototype,
        u0, args...; kwargs...
    ) where {uType, tType, iip, nlls}
    return NonlinearProblem(args...; kwargs...)
end

"""
    __internal_optimization_problem(prob, args...; kwargs...)

Construct the internal `OptimizationProblem` for optimization-based BVP solves.
"""
@inline function __internal_optimization_problem(
        ::BVProblem{uType, tType, iip}, args...; kwargs...
    ) where {uType, tType, iip}
    prob = OptimizationProblem(args...; kwargs...)
    return prob
end

@inline function __internal_optimization_problem(
        ::SecondOrderBVProblem{uType, tType, iip},
        args...; kwargs...
    ) where {uType, tType, iip}
    prob = OptimizationProblem(args...; kwargs...)
    return prob
end

# Handling Initial Guesses
"""
    __extract_u0(u₀, t₀)

Takes the input initial guess and returns the value at the starting mesh point.
"""
@inline __extract_u0(u₀::AbstractVector{<:AbstractArray}, p, t₀) = u₀[1]
@inline __extract_u0(u₀::VectorOfArray, p, t₀) = u₀[:, 1]
@inline __extract_u0(u₀::DiffEqArray, p, t₀) = u₀.u[1]
@inline __extract_u0(u₀::F, p, t₀) where {F <: Function} = __initial_guess(u₀, p, t₀)
@inline __extract_u0(u₀::AbstractArray, p, t₀) = u₀
@inline __extract_u0(u₀::SciMLBase.ODESolution, p, t₀) = u₀.u[1]
@inline __extract_u0(u₀::Number, p, t₀) = u₀
@inline __extract_u0(u₀::T, p, t₀) where {T} = error("`prob.u0::$(T)` is not supported.")

"""
    __extract_mesh(u₀, t₀, t₁, n)

Takes the input initial guess and returns the mesh.
"""
@inline __extract_mesh(u₀, t₀, t₁, n::Int) = collect(range(t₀; stop = t₁, length = n + 1))
@inline function __extract_mesh(u₀, t₀, t₁, dt::Number)
    # Use range with specified endpoints to ensure mesh includes exactly t₀ and t₁
    # This fixes issues where t₀:dt:t₁ may not include t₁ due to floating point precision
    n = Int(cld(t₁ - t₀, dt))
    return collect(range(t₀; stop = t₁, length = n + 1))
end
@inline __extract_mesh(u₀::DiffEqArray, t₀, t₁, ::Int) = copy(u₀.t)
@inline __extract_mesh(u₀::DiffEqArray, t₀, t₁, ::Number) = copy(u₀.t)
@inline __extract_mesh(u₀::SciMLBase.ODESolution, t₀, t₁, ::Int) = copy(u₀.t)
@inline __extract_mesh(u₀::SciMLBase.ODESolution, t₀, t₁, ::Number) = copy(u₀.t)

"""
    __has_initial_guess(u₀) -> Bool

Returns `true` if the input has an initial guess.
"""
@inline __has_initial_guess(u₀::AbstractVector{<:AbstractArray}) = true
@inline __has_initial_guess(u₀::VectorOfArray) = true
@inline __has_initial_guess(u₀::DiffEqArray) = true
@inline __has_initial_guess(u₀::SciMLBase.ODESolution) = true
@inline __has_initial_guess(u₀::F) where {F} = true
@inline __has_initial_guess(u₀::AbstractArray) = false

"""
    __initial_guess_length(u₀) -> Int

Returns the length of the initial guess. If the initial guess is a function or no initial
guess is supplied, it returns `-1`.
"""
@inline __initial_guess_length(u₀::AbstractVector{<:AbstractArray}) = length(u₀)
@inline __initial_guess_length(u₀::VectorOfArray) = length(u₀.u)
@inline __initial_guess_length(u₀::DiffEqArray) = length(u₀.t)
@inline __initial_guess_length(u₀::SciMLBase.ODESolution) = length(u₀.t)
@inline __initial_guess_length(u₀::F) where {F} = -1
@inline __initial_guess_length(u₀::AbstractArray) = -1

"""
    __flatten_initial_guess(u₀) -> Union{AbstractMatrix, AbstractVector, Nothing}

Flattens the initial guess into a matrix. For a function `u₀`, it returns `nothing`. For no
initial guess, it returns `vec(u₀)`.
"""
@inline __flatten_initial_guess(u₀::AbstractVector{<:AbstractArray}) = mapreduce(vec, hcat, u₀)
@inline __flatten_initial_guess(u₀::VectorOfArray) = mapreduce(vec, hcat, u₀.u)
@inline __flatten_initial_guess(u₀::DiffEqArray) = mapreduce(vec, hcat, u₀.u)
@inline __flatten_initial_guess(u₀::SciMLBase.ODESolution) = mapreduce(vec, hcat, u₀.u)
@inline __flatten_initial_guess(u₀::AbstractArray) = vec(u₀)
@inline __flatten_initial_guess(u₀::F) where {F} = nothing

"""
    __initial_guess_on_mesh(u₀, mesh, p, alias_u0::Bool)

Returns the initial guess on the mesh. For `DiffEqArray` assumes that the mesh is the same
as the mesh of the `DiffEqArray`.
"""
@inline function __initial_guess_on_mesh(u₀::AbstractVector{<:AbstractArray}, mesh, p; tune_parameters = false)
    tune_parameters && return VectorOfArray([vcat(vec(u), __tunable_part(p)) for u in u₀])
    return VectorOfArray([copy(vec(u)) for u in u₀])
end
@inline function __initial_guess_on_mesh(u₀::VectorOfArray, mesh, p; tune_parameters = false)
    tune_parameters && return VectorOfArray([vcat(vec(u), __tunable_part(p)) for u in u₀.u])
    return deepcopy(u₀)
end
@inline function __initial_guess_on_mesh(u₀::DiffEqArray, mesh, p; tune_parameters = false)
    tune_parameters && return DiffEqArray([vcat(vec(u), __tunable_part(p)) for u in u₀.u])
    return deepcopy(u₀)
end
@inline function __initial_guess_on_mesh(u₀::SciMLBase.ODESolution, mesh, p; tune_parameters = false)
    tune_parameters && return VectorOfArray([vcat(vec(u), __tunable_part(p)) for u in u₀.u])
    return VectorOfArray(deepcopy(u₀.u))
end
@inline function __initial_guess_on_mesh(u₀::AbstractArray, mesh, p; tune_parameters = false)
    tune_parameters && return VectorOfArray([vcat(vec(u₀), __tunable_part(p)) for _ in mesh])
    return VectorOfArray([copy(vec(u₀)) for _ in mesh])
end
@inline function __initial_guess_on_mesh(u₀::F, mesh, p; tune_parameters = false) where {F}
    tune_parameters && return VectorOfArray([vcat(vec(__initial_guess(u₀, p, t)), __tunable_part(p)) for t in mesh])
    return VectorOfArray([vec(__initial_guess(u₀, p, t)) for t in mesh])
end
@inline function __initial_guess_on_mesh(u₀::Number, mesh, p; tune_parameters = false)
    tune_parameters && return VectorOfArray([vcat([u₀], __tunable_part(p)) for _ in mesh])
    return VectorOfArray([copy([u₀]) for _ in mesh])
end
@inline function __initial_guess_on_mesh(prob::SecondOrderBVProblem, u₀::AbstractArray, Nig, p)
    return VectorOfArray([copy(vec(u₀)) for _ in 1:(2 * (Nig + 1))])
end
@inline function __initial_guess_on_mesh(prob::SecondOrderBVProblem, u₀::AbstractVector{<:AbstractVector}, _, p)
    return VectorOfArray(vcat([copy(vec(u)) for u in u₀], [copy(vec(u)) for u in u₀]))
end
@inline function __initial_guess_on_mesh(prob::SecondOrderBVProblem, u₀::VectorOfArray, _, p)
    return VectorOfArray(vcat(copy(u₀.u), copy(u₀.u)))
end
@inline function __initial_guess_on_mesh(prob::SecondOrderBVProblem, u₀::SciMLBase.ODESolution, Nig, p)
    return VectorOfArray(vcat(copy(VectorOfArray(u₀.u)), copy(VectorOfArray(u₀.u))))
end

# Construct BVP Solution
"""
    __build_solution(prob, odesol, nonlinear_or_optimization_solution)

Combine the interpolating ODE-style solution with the internal nonlinear or optimization
solver result and propagate the appropriate retcode.
"""
function __build_solution(prob::AbstractBVProblem, odesol, nlsol::SciMLBase.NonlinearSolution)
    retcode = ifelse(SciMLBase.successful_retcode(nlsol), odesol.retcode, nlsol.retcode)
    return SciMLBase.solution_new_original_retcode(odesol, nlsol, retcode, nlsol.resid)
end
function __build_solution(prob::AbstractBVProblem, odesol, optsol::SciMLBase.OptimizationSolution)
    retcode = ifelse(SciMLBase.successful_retcode(optsol), odesol.retcode, optsol.retcode)
    return SciMLBase.solution_new_original_retcode(odesol, optsol, retcode, zeros(length(first(odesol.u)))) # Need a patch in SciMLBase
end

# Fix3
"""
    __Fix3(f, x)

Callable helper that fixes the third argument of a three-argument function.
"""
@concrete struct __Fix3
    f
    x
end

@inline (f::__Fix3{F})(a, b) where {F} = f.f(a, b, f.x)

"""
    get_dense_ad(ad)

Return the dense AD backend for `AutoSparse` wrappers, preserving `nothing` and dense AD
backends unchanged.
"""
get_dense_ad(::Nothing) = nothing
get_dense_ad(ad) = ad
get_dense_ad(ad::AutoSparse) = ADTypes.dense_ad(ad)

# traits for forward or reverse mode AutoForwardDiff

"""
    _sparse_like(I, J, x, m = maximum(I), n = maximum(J))

Build a sparse matrix with index storage adapted to `x` and values shaped like `x`.
"""
function _sparse_like(I, J, x::AbstractArray, m = maximum(I), n = maximum(J))
    I′ = adapt(parameterless_type(x), I)
    J′ = adapt(parameterless_type(x), J)
    V = __ones_like(x, length(I))
    return sparse(I′, J′, V, m, n)
end

"""
    nodual_value(x)

Strip ForwardDiff and SparseConnectivityTracer dual numbers from scalars or arrays.
"""
nodual_value(x) = x
nodual_value(x::ForwardDiff.Dual) = ForwardDiff.value(x)
nodual_value(x::AbstractArray{<:ForwardDiff.Dual}) = map(ForwardDiff.value, x)
nodual_value(x::SparseConnectivityTracer.Dual) = SparseConnectivityTracer.primal(x)
function nodual_value(x::AbstractArray{<:SparseConnectivityTracer.Dual})
    return map(SparseConnectivityTracer.primal, x)
end

"""
    __split_kwargs(; abstol, adaptive, controller, verbose = DEFAULT_VERBOSE, kwargs...)

Split BVP solve keywords into cache fields and the keyword set forwarded to internal
solvers.
"""
function __split_kwargs(; abstol, adaptive, controller, verbose = DEFAULT_VERBOSE, kwargs...)
    return ((abstol, adaptive, controller, verbose), (; abstol, adaptive, kwargs...))
end

"""
    __add_singular_term!(K, singular_term, y, t)

Helper function to add the singular term contribution S * y / t to K for t > 0.
Used in collocation residual computation for singular BVPs of the form y' = S*y/t + f(t,y).
"""
@inline function __add_singular_term!(K, singular_term::Nothing, y, t)
    return nothing
end

@inline function __add_singular_term!(K, singular_term::AbstractMatrix, y, t)
    if t > 0
        mul!(K, singular_term, y, one(t) / t, one(t))
    end
    return nothing
end

"""
    __apply_mass_matrix!(residᵢ, mass_matrix)

Overwrite `residᵢ` with `mass_matrix * residᵢ` in place. Used in defect estimation so that
the defect compares `M * z′` against `f(z)` for mass-matrix problems. No-op for
`UniformScaling` mass matrices, so plain ODEs pay no cost.
"""
@inline function __apply_mass_matrix!(residᵢ, mass_matrix::UniformScaling)
    return nothing
end

@inline function __apply_mass_matrix!(residᵢ, mass_matrix::AbstractMatrix)
    copyto!(residᵢ, mass_matrix * residᵢ)
    return nothing
end

"""
    __get_algebraic_indices(mass_matrix)

Return the indices of the zero rows of `mass_matrix`, i.e. the algebraic equations of an
index-1 DAE, or `nothing` when there are none (always for `UniformScaling`).
"""
@inline function __get_algebraic_indices(mass_matrix::UniformScaling)
    return nothing
end

@inline function __get_algebraic_indices(mass_matrix::AbstractMatrix)
    indices = [i for i in axes(mass_matrix, 1) if iszero(mass_matrix[i, :])]
    return isempty(indices) ? nothing : indices
end

"""
    __mass_stage_entry(mass_matrix, K, j, r)

Return `(mass_matrix * K)[j, r]`, the `j`-th entry of the mass-matrix-weighted `r`-th
collocation stage slope. For `UniformScaling` this is just `K[j, r]`. Rows beyond the
extent of `mass_matrix` are treated as having an identity mass row, which is the correct
semantics for the constant-parameter equations appended by `tune_parameters`.
"""
@inline function __mass_stage_entry(mass_matrix::UniformScaling, K, j, r)
    return K[j, r]
end

@inline function __mass_stage_entry(mass_matrix::AbstractMatrix, K, j, r)
    j > size(mass_matrix, 1) && return K[j, r]
    stage_sum = zero(promote_type(eltype(mass_matrix), eltype(K)))
    for l in axes(mass_matrix, 2)
        stage_sum += mass_matrix[j, l] * K[l, r]
    end
    return stage_sum
end

"""
    __mass_mesh_entry(mass_matrix, yᵢ₊₁, yᵢ, j)

Return `(mass_matrix * (yᵢ₊₁ - yᵢ))[j]`, the `j`-th entry of the mass-matrix-weighted mesh
difference, for MIRK residuals where the stage values store `f` evaluations rather than
slopes. For `UniformScaling` this is `mass_matrix.λ * (yᵢ₊₁[j] - yᵢ[j])`; rows beyond the extent of
`mass_matrix` are treated as identity rows (see [`__mass_stage_entry`](@ref)).
"""
@inline function __mass_mesh_entry(mass_matrix::UniformScaling, yᵢ₊₁, yᵢ, j)
    return mass_matrix.λ * (yᵢ₊₁[j] - yᵢ[j])
end

@inline function __mass_mesh_entry(mass_matrix::AbstractMatrix, yᵢ₊₁, yᵢ, j)
    j > size(mass_matrix, 1) && return yᵢ₊₁[j] - yᵢ[j]
    mesh_sum = zero(promote_type(eltype(mass_matrix), eltype(yᵢ₊₁)))
    for l in axes(mass_matrix, 2)
        mesh_sum += mass_matrix[j, l] * (yᵢ₊₁[l] - yᵢ[l])
    end
    return mesh_sum
end

"""
    __subtract_mass_stage!(res, mass_matrix, K_r, tmp)

Subtract `mass_matrix * K_r` from `res` in place, using `tmp` as workspace. Turns the
collocation stage residual `f(...) - K_r` into `f(...) - M * K_r`, i.e. collocation of
`M * u′ = f(u, p, t)`. Entries beyond the extent of `mass_matrix` are treated as having
an identity mass row (see [`__mass_stage_entry`](@ref)).
"""
@inline function __subtract_mass_stage!(res, ::UniformScaling, K_r, tmp)
    res .-= K_r
    return nothing
end

@inline function __subtract_mass_stage!(res, M::AbstractMatrix, K_r, tmp)
    n = size(M, 1)
    mul!(@view(tmp[1:n]), M, @view(K_r[1:n]))
    res[1:n] .-= @view(tmp[1:n])
    res[(n + 1):end] .-= @view(K_r[(n + 1):end])
    return nothing
end

"""
    __apply_algebraic_constraint!(residᵢ, algebraic_indices, f, yᵢ₊₁, p, t, iip)

When `algebraic_indices !== nothing`, overwrite `residᵢ` with `f(yᵢ₊₁, p, t)` so that the
algebraic rows of the mesh-point residual hold the DAE constraint residual evaluated at
the right mesh point, following the unprojected collocation approach for index-1 DAEs of
Ascher & Spiteri (1994). The caller must then fill the non-algebraic rows with the usual
continuity residual, skipping the entries selected by [`__is_algebraic`](@ref). `iip` is
a `Val` indicating whether `f` is in-place. No-op when `algebraic_indices === nothing`.
"""
@inline function __apply_algebraic_constraint!(
        residᵢ, ::Nothing, f, yᵢ₊₁, p, t, ::Val{iip}
    ) where {iip}
    return nothing
end

@inline function __apply_algebraic_constraint!(
        residᵢ, algebraic_indices::Vector{Int}, f!, yᵢ₊₁, p, t, ::Val{true}
    )
    f!(residᵢ, yᵢ₊₁, p, t)
    return nothing
end

@inline function __apply_algebraic_constraint!(
        residᵢ, algebraic_indices::Vector{Int}, f, yᵢ₊₁, p, t, ::Val{false}
    )
    residᵢ .= f(yᵢ₊₁, p, t)
    return nothing
end

"""
    __is_algebraic(algebraic_indices, j)

Whether row `j` of the mesh-point residual is an algebraic (zero mass-matrix row)
equation. Always `false` when `algebraic_indices === nothing`.
"""
@inline __is_algebraic(::Nothing, j) = false
@inline __is_algebraic(algebraic_indices::Vector{Int}, j) = j in algebraic_indices

"""
    __check_dae_adaptivity(algebraic_indices, adaptive)

Throw an `ArgumentError` when mesh adaptivity is requested for a DAE problem
(`algebraic_indices !== nothing`): the collocation interpolant is inaccurate for algebraic
variables, so defect-based mesh refinement cannot converge.
"""
@inline __check_dae_adaptivity(::Nothing, adaptive::Bool) = nothing

@inline function __check_dae_adaptivity(::Vector{Int}, adaptive::Bool)
    if adaptive
        throw(
            ArgumentError(
                "Adaptive mesh refinement is not supported for DAE problems (mass " *
                    "matrices with zero rows): the collocation interpolant is inaccurate " *
                    "for algebraic variables, so the defect estimate cannot converge. " *
                    "Pass `adaptive = false`, or use a solver from " *
                    "BoundaryValueDiffEqAscher.jl, which supports mesh adaptivity for DAEs."
            )
        )
    end
    return nothing
end

# Backend-independent storage and callback utilities shared by collocation solvers.
"""
    __device_parameter(platform, p)

Copy mutable parameter arrays to a backend, recursively preserving tuple and named-tuple structure.
"""
function __device_parameter(platform, p)
    isbits(p) || throw(
        ArgumentError(
            "BVP GPU parameters must be isbits values, numeric arrays, or tuples/named tuples of these."
        )
    )
    return p
end

function __device_parameter(platform, p::AbstractArray)
    isbits(p) && return p
    isbitstype(eltype(p)) ||
        throw(ArgumentError("BVP GPU parameter arrays must have an isbits element type."))
    dest = KernelAbstractions.allocate(platform, eltype(p), size(p))
    copyto!(dest, p)
    return dest
end

__device_parameter(platform, p::Union{Tuple, NamedTuple}) =
    map(x -> __device_parameter(platform, x), p)

"""
    __device_copy_parameter!(dest, src)

Refresh adapted parameter arrays in place, rejecting changes to their dimensions.
"""
__device_copy_parameter!(dest, src) = nothing
function __device_copy_parameter!(dest::AbstractArray, src::AbstractArray)
    isbits(src) && return nothing
    size(dest) == size(src) || throw(
        DimensionMismatch(
            "BVP GPU parameter array size changed; initialize a new solve cache."
        )
    )
    copyto!(dest, src)
    return nothing
end
function __device_copy_parameter!(dest::Union{Tuple, NamedTuple}, src::Union{Tuple, NamedTuple})
    foreach(__device_copy_parameter!, dest, src)
    return nothing
end

"""
    __reshape_buffer(buffer, dims...)
    __reshape_buffer(buffer, dims::Tuple)

Reshape an owning buffer without preventing later resizing of its storage. On CPU,
reshape a view so Julia 1.10 does not mark the vector's allocation as shared.
Recreate the shaped view after resizing the buffer, including on device backends.
"""
@inline __reshape_buffer(buffer, dims::Tuple) = reshape(buffer, dims)
@inline __reshape_buffer(buffer::Vector, dims::Tuple) = reshape(view(buffer, :), dims)
@inline __reshape_buffer(buffer, dims::Int...) = __reshape_buffer(buffer, dims)

# Base.reshape's error path is not GPU-compatible; validate dimensions on the host.

Base.size(a::DeviceReshapedArray) = a.dims
Base.IndexStyle(::Type{<:DeviceReshapedArray}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::DeviceReshapedArray, i::Int) = a.data[i]
Base.@propagate_inbounds function Base.setindex!(a::DeviceReshapedArray, value, i::Int)
    a.data[i] = value
    return a
end

"""
    __device_reshape(data, dims)

Expose a flat device buffer with host-validated dimensions using a kernel-compatible array view.
"""
@inline __device_reshape(data::AbstractVector, dims::Tuple{Int}) = data
@inline function __device_reshape(data::AbstractVector{T}, dims::NTuple{N, Int}) where {T, N}
    return DeviceReshapedArray{T, N, typeof(data)}(data, dims)
end

"""
    __device_singular!(du, S, u, t)

Add the singular term `S * u / t` for positive `t`; dispatch on `nothing` omits it.
Only the state components covered by `S` contribute; appended tunable parameters
retain their derivatives.
"""
@inline __device_singular!(du, ::Nothing, u, t) = nothing
@inline function __device_singular!(du, S, u, t)
    if t > zero(t)
        for j in axes(S, 1)
            value = zero(eltype(du))
            for k in axes(S, 2)
                @inbounds value += S[j, k] * u[k]
            end
            @inbounds du[j] += value / t
        end
    end
    return nothing
end

"""
    __device_eval!(out, f, args, inplace)

Evaluate an in-place or out-of-place callback into `out` using `Val` dispatch inside kernels.
"""
@inline function __device_eval!(out, f::F, args::Tuple, ::Val{true}) where {F}
    f(out, args...)
    return nothing
end
@inline function __device_eval!(out, f::F, args::Tuple, ::Val{false}) where {F}
    value = f(args...)
    for j in eachindex(out)
        @inbounds out[j] = value[j]
    end
    return nothing
end

"""
    __device_initial_state(u, p, t)

Extract the first state from a value, initial-guess function or array of states.
"""
__device_initial_state(u, p, t) = __extract_u0(u, p, t)
__device_initial_state(u::AbstractVectorOfArray, p, t) = first(u.u)

# Follow array wrappers without recursing into KA's fallback when parent(u) === u.
# Scalar-indexing traits cannot distinguish GPU views from CPU tracked arrays.
"""
    __device_initial_backend(u)

Find an initial state's KernelAbstractions backend, following array wrappers and defaulting to CPU.
"""
__device_initial_backend(u) = CPU()
function __device_initial_backend(u::AbstractArray)
    implementation = which(KernelAbstractions.get_backend, Tuple{typeof(u)})
    fallback = which(KernelAbstractions.get_backend, Tuple{AbstractArray})
    implementation === fallback || return KernelAbstractions.get_backend(u)
    source = parent(u)
    return source === u ? CPU() : __device_initial_backend(source)
end

"""
    __device_bc_sizes(prob, u0)

Infer residual dimensions from boundary prototypes and first- or second-order problem dispatch.
"""
__device_bc_sizes(prob, u0) =
    __device_bc_sizes(prob.problem_type, prob.f.bcresid_prototype, u0)
function __device_bc_sizes(::Union{TwoPointBVProblem, TwoPointSecondOrderBVProblem}, prototype, u0)
    prototype === nothing && throw(ArgumentError("Device two-point BVPs require bcresid_prototype = (left, right)."))
    return map(size, prototype.x)
end
__device_bc_sizes(::StandardBVProblem, prototype, u0) =
    (prototype === nothing ? size(u0) : size(prototype), ())
__device_bc_sizes(::StandardSecondOrderBVProblem, prototype, u0) =
    (prototype === nothing ? (2length(u0),) : size(prototype), ())

"""
    __device_validate_ad(mode)

Validate resident ForwardDiff or forward/central finite differences and unwrap sparse AD modes.
"""
__device_validate_ad(mode::AutoSparse) = __device_validate_ad(get_dense_ad(mode))
__device_validate_ad(mode::AutoForwardDiff) = mode
function __device_validate_ad(mode::AutoFiniteDiff)
    mode.fdjtype isa Union{Val{:forward}, Val{:central}} || throw(
        ArgumentError("Device BVP finite differences support fdjtype = Val(:forward) or Val(:central).")
    )
    return mode
end
__device_validate_ad(mode) = throw(
    ArgumentError(
        "Device BVP Jacobians support AutoForwardDiff and AutoFiniteDiff, optionally wrapped in AutoSparse."
    )
)

"""
    __device_function(f)

Extract the RHS from nested `ODEFunction` wrappers before passing it to a device kernel.
"""
__device_function(f) = f
# Only the RHS is needed from ODEFunction wrappers.
__device_function(f::SciMLBase.ODEFunction) = __device_function(f.f)
