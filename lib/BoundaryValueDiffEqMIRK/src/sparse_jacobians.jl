# For MIRK Methods
"""
    __generate_sparse_jacobian_prototype(::MIRKCache, ya, yb, M, N)
    __generate_sparse_jacobian_prototype(::MIRKCache, _, ya, yb, M, N)
    __generate_sparse_jacobian_prototype(::MIRKCache, ::TwoPointBVProblem, ya, yb, M, N)

Generate a prototype of the sparse Jacobian matrix for the BVP problem.

If the problem is a TwoPointBVProblem, then this is the complete Jacobian, else it only
computes the sparse part excluding the contributions from the boundary conditions.
"""
function __generate_sparse_jacobian_prototype(cache::MIRKCache, ya, yb, M, N)
    return __generate_sparse_jacobian_prototype(cache, cache.problem_type, ya, yb, M, N)
end

function __generate_sparse_jacobian_prototype(
        ::MIRKCache, ::StandardBVProblem, ya, yb, M, N
    )
    fast_scalar_indexing(ya) ||
        error("Sparse Jacobians are only supported for Fast Scalar Index-able Arrays")
    J_c = BandedMatrix(Ones{eltype(ya)}(M * (N - 1), M * N), (1, 2M - 1))
    return J_c
end

function __generate_sparse_jacobian_prototype(
        ::MIRKCache, ::TwoPointBVProblem, ya, yb, M, N
    )
    fast_scalar_indexing(ya) ||
        error("Sparse Jacobians are only supported for Fast Scalar Index-able Arrays")
    J₁ = length(ya) + length(yb) + M * (N - 1)
    J₂ = M * N
    J = BandedMatrix(Ones{eltype(ya)}(J₁, J₂), (M + 1, M + 1))
    # for underdetermined systems we don't have banded qr implemented. use sparse
    J₁ < J₂ && return sparse(J)
    return J
end

"""
    __generate_control_jacobian_prototype(::MIRKCache, ::StandardBVProblem, y, M, N, L_f)
    __generate_control_jacobian_prototype(::MIRKCache, ::TwoPointBVProblem, y, M, N, L_f, L_a, L_b)

Structural Jacobian pattern for problems whose `M` unknowns per mesh node include controls,
so each interval contributes only `L_f` collocation residuals. The residuals of interval `i`
depend on the unknowns of nodes `i` and `i + 1`. For a `TwoPointBVProblem` the pattern also
covers the `L_a` and `L_b` boundary residuals, which depend on the first and last node.
"""
function __generate_control_jacobian_prototype(
        ::MIRKCache, ::StandardBVProblem, y, M, N, L_f
    )
    return __control_jacobian_pattern(y, M, N, L_f, 0, 0)
end

function __generate_control_jacobian_prototype(
        ::MIRKCache, ::TwoPointBVProblem, y, M, N, L_f, L_a, L_b
    )
    return __control_jacobian_pattern(y, M, N, L_f, L_a, L_b)
end

function __control_jacobian_pattern(y, M, N, L_f, L_a, L_b)
    n_rows = L_a + L_f * (N - 1) + L_b
    rows, cols = Int[], Int[]
    for r in 1:L_a, c in 1:M
        push!(rows, r)
        push!(cols, c)
    end
    for i in 1:(N - 1), r in 1:L_f, c in 1:(2M)
        push!(rows, L_a + (i - 1) * L_f + r)
        push!(cols, (i - 1) * M + c)
    end
    for r in 1:L_b, c in 1:M
        push!(rows, n_rows - L_b + r)
        push!(cols, (N - 1) * M + c)
    end
    return _sparse_like(rows, cols, y, n_rows, M * N)
end


function __stack_mirk_jacobians(J_bc, J_c)
    return vcat(issparse(J_c) ? __mirk_sparse_block(J_bc) : J_bc, J_c)
end

__mirk_sparse_block(J::BandedMatrix) = sparse(J)

function __mirk_sparse_block(J)
    issparse(J) && return J
    m, n = size(J)
    # Preserve zero entries in a dense block when the destination is sparse.
    block = _sparse_like(repeat(1:m, n), repeat(1:n; inner = m), J, m, n)
    copyto!(nonzeros(block), vec(J))
    return block
end

struct MIRKBoundaryTraceTie <: Exception end

struct MIRKBoundaryTraceValue{T <: Real} <: Real
    value::T
    MIRKBoundaryTraceValue(value::T) where {T <: Real} = new{T}(value)
end

Base.convert(
    ::Type{MIRKBoundaryTraceValue{T}}, a::Union{AbstractFloat, Integer, Rational}
) where {T} = MIRKBoundaryTraceValue(convert(T, a))
Base.convert(::Type{MIRKBoundaryTraceValue{T}}, a::MIRKBoundaryTraceValue) where {T} =
    MIRKBoundaryTraceValue(convert(T, a.value))
Base.convert(::Type{T}, a::T) where {T <: MIRKBoundaryTraceValue} = a
Base.promote_rule(
    ::Type{MIRKBoundaryTraceValue{T}}, ::Type{S}
) where {T, S <: Union{AbstractFloat, Integer, Rational}} =
    MIRKBoundaryTraceValue{promote_type(T, S)}
Base.zero(::Type{MIRKBoundaryTraceValue{T}}) where {T} = MIRKBoundaryTraceValue(zero(T))
Base.one(::Type{MIRKBoundaryTraceValue{T}}) where {T} = MIRKBoundaryTraceValue(one(T))

for op in (:+, :-, :*, :/, :^)
    @eval Base.$op(a::MIRKBoundaryTraceValue, b::MIRKBoundaryTraceValue) =
        MIRKBoundaryTraceValue(Base.$op(a.value, b.value))
end
Base.:-(a::MIRKBoundaryTraceValue) = MIRKBoundaryTraceValue(-a.value)

function __mirk_trace_compare(op, x, y)
    # A ForwardDiff seed can change the branch when the primal comparison is tied.
    x == y && throw(MIRKBoundaryTraceTie())
    return op(x, y)
end

for op in (:(==), :(!=), :(<), :(<=), :isequal, :isless)
    @eval Base.$op(a::MIRKBoundaryTraceValue, b::MIRKBoundaryTraceValue) =
        __mirk_trace_compare(Base.$op, a.value, b.value)
end
Base.iszero(a::MIRKBoundaryTraceValue) = __mirk_trace_compare(==, a.value, 0)
Base.isone(a::MIRKBoundaryTraceValue) = __mirk_trace_compare(==, a.value, 1)

function __mirk_boundary_pattern(args, x, detector)
    try
        return ADTypes.jacobian_sparsity(args..., x, detector)
    catch err
        err isa Union{InterruptException, OutOfMemoryError, StackOverflowError} && rethrow()
        return err isa MIRKBoundaryTraceTie ? err : nothing
    end
end

function __mirk_local_boundary_pattern(args, x, detector)
    traced_args = length(args) == 2 ? (args[1], MIRKBoundaryTraceValue.(args[2])) : args
    return __mirk_boundary_pattern(traced_args, MIRKBoundaryTraceValue.(x), detector)
end

function __mirk_sparse_boundary_mode(backend, coloring, pattern)
    return AutoSparse(
        backend; sparsity_detector = ADTypes.KnownJacobianSparsityDetector(pattern),
        coloring_algorithm = coloring
    )
end

function __mirk_boundary_jacobian(cache::MIRKCache{iip}, loss_bc, resid_bc, y) where {iip}
    (; bc_coloring, p, alg) = cache
    (; bc_diffmode) = alg.jac_alg
    args = iip ? (loss_bc, resid_bc) : (loss_bc,)
    context = Constant(p)
    if bc_coloring !== nothing && __needs_diffcache(alg.jac_alg)
        trace_args = if iip
            loss! = @closure (r, u) -> loss_bc(r, u, p)
            (loss!, resid_bc)
        else
            loss = @closure u -> loss_bc(u, p)
            (loss,)
        end
        pattern = __mirk_boundary_pattern(trace_args, y, TracerSparsityDetector())
        if pattern !== nothing
            sparse_mode = __mirk_sparse_boundary_mode(bc_diffmode, bc_coloring, pattern)
            return __mirk_prepared_boundary_jacobian(args, y, sparse_mode, context)
        end
        if bc_diffmode isa AutoForwardDiff
            detector = TracerLocalSparsityDetector()
            local_pattern = __mirk_local_boundary_pattern(trace_args, y, detector)
            if local_pattern !== nothing
                return __mirk_local_boundary_jacobian(
                    args, trace_args, y, bc_diffmode, bc_coloring, context, detector, local_pattern
                )
            end
        end
    end
    return __mirk_prepared_boundary_jacobian(args, y, bc_diffmode, context)
end

function __mirk_prepared_boundary_jacobian(args, y, mode, context)
    prep = DI.prepare_jacobian(args..., mode, y, context; strict = Val(false))
    jac! = @closure (J, x) -> DI.jacobian!(args..., J, prep, mode, x, context)
    return DI.jacobian(args..., prep, mode, y, context), jac!
end

function __mirk_local_boundary_jacobian(args, trace_args, y, backend, coloring, context, detector, pattern)
    dense_prep = DI.prepare_jacobian(args..., backend, y, context; strict = Val(false))
    mode, prep, initial = if pattern isa MIRKBoundaryTraceTie
        nothing, nothing, DI.jacobian(args..., dense_prep, backend, y, context)
    else
        sparse_mode = __mirk_sparse_boundary_mode(backend, coloring, pattern)
        sparse_prep = DI.prepare_jacobian(args..., sparse_mode, y, context; strict = Val(false))
        sparse_mode, sparse_prep, Matrix(DI.jacobian(args..., sparse_prep, sparse_mode, y, context))
    end
    jac! = @closure (J, x) -> begin
        # Local patterns can lose or gain entries whenever the trial state changes.
        current = __mirk_local_boundary_pattern(trace_args, x, detector)
        if current isa Union{Nothing, MIRKBoundaryTraceTie}
            return DI.jacobian!(args..., J, dense_prep, backend, x, context)
        end
        fill!(J, zero(eltype(J)))
        if prep !== nothing && current == pattern
            return DI.jacobian!(args..., J, prep, mode, x, context)
        end
        current_mode = __mirk_sparse_boundary_mode(backend, coloring, current)
        current_prep = DI.prepare_jacobian(args..., current_mode, x, context; strict = Val(false))
        return DI.jacobian!(args..., J, current_prep, current_mode, x, context)
    end
    return initial, jac!
end
