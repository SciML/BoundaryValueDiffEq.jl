using BoundaryValueDiffEq
using SciMLBase
using Test

using BoundaryValueDiffEq, LinearAlgebra, ODEInterface, Random, RecursiveArrayTools

# Adaptation of https://github.com/luchr/ODEInterface.jl/blob/958b6023d1dabf775033d0b89c5401b33100bca3/examples/BasicExamples/ex7.jl
function ex7_f!(du, u, p, t)
    ϵ = p[1]
    u₁, λ = u
    du[1] = (sin(t)^2 + λ * sin(t)^4 / u₁) / ϵ
    du[2] = 0
    return nothing
end

function ex7_2pbc1!(resa, ua, p)
    resa[1] = ua[1] - 1
    return nothing
end

function ex7_2pbc2!(resb, ub, p)
    resb[1] = ub[1] - 1
    return nothing
end

u0 = [0.5, 1.0]
p = [0.1]
tspan = (-π / 2, π / 2)


# The BVPM2 wrapper case is intentionally not run here. It carried `skip = true`
# under the previous ReTestItems harness (BVPM2 single-shooting wrapper is broken
# upstream); preserving that skip rather than enabling a known-failing case.
#
# @testset "BVPM2" begin
#     tpprob = TwoPointBVProblem(
#         ex7_f!, (ex7_2pbc1!, ex7_2pbc2!), u0, tspan,
#         p; bcresid_prototype = (zeros(1), zeros(1))
#     )
#     sol_bvpm2 = solve(tpprob, BVPM2(); dt = π / 20)
#     @test SciMLBase.successful_retcode(sol_bvpm2)
#     resid_f = (Array{Float64, 1}(undef, 1), Array{Float64, 1}(undef, 1))
#     ex7_2pbc1!(resid_f[1], sol_bvpm2(tspan[1]), nothing)
#     ex7_2pbc2!(resid_f[2], sol_bvpm2(tspan[2]), nothing)
#     @test norm(resid_f, Inf) < 1.0e-6
# end

# Just test that it runs. BVPSOL only works with linearly separable BCs.
@testset "BVPSOL" begin
    using ODEInterface, OrdinaryDiffEqTsit5, RecursiveArrayTools, NonlinearSolveFirstOrder

    tpprob = TwoPointBVProblem(
        ex7_f!, (ex7_2pbc1!, ex7_2pbc2!), u0, tspan,
        p; bcresid_prototype = (zeros(1), zeros(1))
    )

    # Just generate a solution for bvpsol
    sol_ms = solve(
        tpprob, MultipleShooting(10, Tsit5(), NewtonRaphson());
        dt = π / 20, abstol = 1.0e-5, maxiters = 1000, adaptive = false
    )

    initial_u0 = [sol_ms(t) .+ rand() for t in tspan[1]:(π / 20):tspan[2]]
    tpprob = TwoPointBVProblem(
        ex7_f!, (ex7_2pbc1!, ex7_2pbc2!), initial_u0,
        tspan, p; bcresid_prototype = (zeros(1), zeros(1))
    )
    # Just test that it runs. BVPSOL only works with linearly separable BCs.
    sol_bvpsol = solve(tpprob, BVPSOL(); dt = π / 20)

    @test sol_bvpsol isa SciMLBase.ODESolution

    initial_u0 = VectorOfArray([sol_ms(t) .+ rand() for t in tspan[1]:(π / 20):tspan[2]])
    tpprob = TwoPointBVProblem(
        ex7_f!, (ex7_2pbc1!, ex7_2pbc2!), initial_u0,
        tspan, p; bcresid_prototype = (zeros(1), zeros(1))
    )
    # Just test that it runs. BVPSOL only works with linearly separable BCs.
    sol_bvpsol = solve(tpprob, BVPSOL(); dt = π / 20)

    @test sol_bvpsol isa SciMLBase.ODESolution

    ts = collect(tspan[1]:(π / 20):tspan[2])
    initial_u0 = DiffEqArray([sol_ms(t) .+ rand() for t in ts], ts)
    tpprob = TwoPointBVProblem(
        ex7_f!, (ex7_2pbc1!, ex7_2pbc2!), initial_u0,
        tspan, p; bcresid_prototype = (zeros(1), zeros(1))
    )
    sol_bvpsol = solve(tpprob, BVPSOL(); dt = π / 20)

    @test sol_bvpsol isa SciMLBase.ODESolution

    initial_u0 = (p, t) -> sol_ms(t) .+ rand()
    tpprob = TwoPointBVProblem(
        ex7_f!, (ex7_2pbc1!, ex7_2pbc2!), initial_u0,
        tspan, p; bcresid_prototype = (zeros(1), zeros(1))
    )
    sol_bvpsol = solve(tpprob, BVPSOL(); dt = π / 20)

    @test sol_bvpsol isa SciMLBase.ODESolution
end

@testset "COLNEW" begin
    using ODEInterface, RecursiveArrayTools

    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = u[1]
    end
    function bca!(resid_a, u_a, p)
        resid_a[1] = u_a[1] - 1
    end
    function bcb!(resid_b, u_b, p)
        resid_b[1] = u_b[1]
    end

    fun = BVPFunction(f!, (bca!, bcb!), bcresid_prototype = (zeros(1), zeros(1)), twopoint = Val(true))
    tspan = (0.0, 1.0)

    prob = TwoPointBVProblem(fun, [1.0, 0.0], tspan)
    sol_colnew = solve(prob, COLNEW(), dt = 0.01)
    @test SciMLBase.successful_retcode(sol_colnew)
end

@testset "COLNEW endpoint residuals and Jacobian rows" begin
    rhs(u, p, t) = [one(eltype(u)), zero(eltype(u)), -one(eltype(u))]
    rhs!(du, u, p, t) = (du .= rhs(u, p, t))
    left(u, p) = [u[2] + u[2]^3 - 10, u[3] + u[1] - 4]
    right(u, p) = [u[1] + u[1]^3 - 10]
    left!(r, u, p) = (r .= left(u, p))
    right!(r, u, p) = (r .= right(u, p))
    analytic_jac(u, p, t) = zeros(eltype(u), 3, 3)
    tspan = (0.0, 1.0)
    inplace = BVPFunction(
        rhs!, (left!, right!); twopoint = Val(true),
        bcresid_prototype = (zeros(2), zeros(1))
    )
    outofplace = BVPFunction(rhs, (left, right); twopoint = Val(true))
    outofplace_with_jac = BVPFunction(rhs, (left, right); twopoint = Val(true), jac = analytic_jac)
    for fun in (inplace, outofplace, outofplace_with_jac)
        prob = TwoPointBVProblem(fun, zeros(3), tspan)
        sol = solve(prob, COLNEW(); dt = 0.25, reltol = 1.0e-8, verbose = false)
        @test SciMLBase.successful_retcode(sol)
        @test all(isapprox(u, [1 + t, 2, 3 - t]; atol = 1.0e-8) for (u, t) in zip(sol.u, sol.t))
    end
end

@testset "COLNEW initial guess" begin
    rhs!(du, u, p, t) = (du[1] = 0)
    left!(r, u, p) = nothing
    right!(r, u, p) = (r[1] = u[1]^2 - 1)
    fun = BVPFunction(
        rhs!, (left!, right!); twopoint = Val(true),
        bcresid_prototype = (zeros(0), zeros(1))
    )
    tspan = (0.0, 1.0)
    guess_times = Float64[]
    function functional_guess(p, t)
        push!(guess_times, t)
        return [p + t / 4]
    end
    for (guess, root) in (([1.0], 1.0), (functional_guess, 1.0), ([[0.0], [-0.5], [-1.0]], -1.0))
        prob = TwoPointBVProblem(fun, guess, tspan, 1.0; nlls = false)
        sol = solve(prob, COLNEW(); dt = 0.25, reltol = 1.0e-8, verbose = false)
        @test SciMLBase.successful_retcode(sol)
        @test all(isapprox(only(u), root; atol = 1.0e-8) for u in sol.u)
    end
    @test any(t -> 0 < t < 1 && !isinteger(4t), guess_times)
end

@testset "COLNEW Float64-only endpoint callbacks" begin
    f!(du, u, p, t) = (du[1] = u[2]; du[2] = 0; nothing)
    bca!(r::Vector{Float64}, u::Vector{Float64}, p) = (r[1] = u[1] - 1; nothing)
    bcb!(r::Vector{Float64}, u::Vector{Float64}, p) = (r[1] = u[2] - 2; nothing)
    prob = TwoPointBVProblem(
        f!, (bca!, bcb!), [0.5, 1.0], (0.0, 1.0);
        bcresid_prototype = (zeros(1), zeros(1))
    )
    sol = solve(prob, COLNEW(); dt = 0.1, reltol = 1.0e-8)
    @test SciMLBase.successful_retcode(sol)
    error = maximum(maximum(abs, u - [1 + 2t, 2.0]) for (t, u) in zip(sol.t, sol.u))
    @test error < 1.0e-8
end

@testset "COLNEW linear boundary accuracy" begin
    rhs!(du, u, p, t) = fill!(du, 0)
    left!(r, u, p) = (r[1] = u[1] - p)
    real_left!(r::Vector{Float64}, u::Vector{Float64}, p) = left!(r, u, p)
    right!(r, u, p) = (r[1] = u[2])
    target = 1.0e8
    for bc in (left!, real_left!)
        prob = TwoPointBVProblem(
            rhs!, (bc, right!), zeros(2), (0.0, 1.0), target;
            bcresid_prototype = (zeros(1), zeros(1))
        )
        sol = solve(prob, COLNEW(; bvpclass = 0); dt = 0.25, reltol = 1.0e-8)
        @test SciMLBase.successful_retcode(sol)
        @test maximum(u -> maximum(abs, u - [target, 0.0]), sol.u) <= 1
        @test abs(sol.u[1][1] - target) <= 1
        @test abs(sol.u[end][2]) <= 1
    end
end

@testset "COLNEW linear component tolerances" begin
    rhs!(du, u, p, t) = fill!(du, 0)
    left!(r, u, p) = (r[1] = u[1] - 1)
    right!(r, u, p) = (r[1] = u[2] - 2)
    prob = TwoPointBVProblem(
        rhs!, (left!, right!), zeros(2), (0.0, 1.0);
        bcresid_prototype = (zeros(1), zeros(1))
    )
    for reltol in (1.0e-8, [1.0e-8, 1.0e-6], [1.0e-8, NaN])
        @testset "reltol = $reltol" begin
            sol = solve(prob, COLNEW(; bvpclass = 0); dt = 0.25, reltol, verbose = false)
            @test SciMLBase.successful_retcode(sol)
            @test all(u -> maximum(abs, u - [1.0, 2.0]) <= 1.0e-8, sol.u)
        end
    end
end

@testset "COLNEW Float32 endpoint residual buffers" begin
    rhs!(du, u, p, t) = fill!(du, 0)
    left!(r::Vector{Float32}, u::Vector{Float64}, p) = (r[1] = u[1] - 1)
    right!(r::Vector{Float32}, u::Vector{Float64}, p) = (r[1] = u[2] - 2)
    for T in (Float32, Float64)
        prob = TwoPointBVProblem(
            rhs!, (left!, right!), zeros(Float32, 2), (0.0, 1.0);
            bcresid_prototype = (zeros(T, 1), zeros(T, 1))
        )
        sol = solve(prob, COLNEW(); dt = 0.25, reltol = 1.0e-8)
        @test SciMLBase.successful_retcode(sol)
        @test all(u -> maximum(abs, u - [1.0, 2.0]) <= 1.0e-7, sol.u)
    end
end

@testset "COLNEW boundary callback domain" begin
    rhs!(du, u, p, t) = fill!(du, 0)
    left!(r, u, p) = (r[1] = u[1] - p + sqrt(u[2] + 1.0e-8) - 1.0e-4)
    real_left!(r::Vector{Float64}, u::Vector{Float64}, p) = left!(r, u, p)
    right!(r, u, p) = (r[1] = u[2])
    for bc in (left!, real_left!)
        prob = TwoPointBVProblem(
            rhs!, (bc, right!), zeros(2), (0.0, 1.0), 2.0;
            bcresid_prototype = (zeros(1), zeros(1))
        )
        sol = solve(prob, COLNEW(); dt = 0.25, reltol = 1.0e-8)
        @test SciMLBase.successful_retcode(sol)
        @test all(u -> maximum(abs, u - [2.0, 0.0]) <= 1.0e-8, sol.u)
    end
end

@testset "COLNEW repeated final guess time" begin
    rhs!(du, u, p, t) = fill!(du, 0)
    left!(r, u, p) = (r[1] = u[1] - 1)
    right!(r, u, p) = (r[1] = u[2])
    times = [0.0, 1.0, 1.0]
    guess = DiffEqArray([zeros(2) for _ in times], copy(times))
    prob = TwoPointBVProblem(
        rhs!, (left!, right!), guess, (0.0, 1.0);
        bcresid_prototype = (zeros(1), zeros(1))
    )
    sol = solve(prob, COLNEW(); dt = 0.25, reltol = 1.0e-8, verbose = false)
    @test SciMLBase.successful_retcode(sol)
    @test all(u -> maximum(abs, u - [1.0, 0.0]) <= 1.0e-8, sol.u)
    @test sol.t == guess.t == times
    @test guess.u == [zeros(2) for _ in times]
end

@testset "COLNEW boundary derivative evaluation" begin
    ext = Base.get_extension(BoundaryValueDiffEq, :BoundaryValueDiffEqODEInterfaceExt)
    shifted_root(z) = z[1] + sqrt(z[2] + 1.0e-8)
    restricted(z::Vector{Float64}) = z[2] >= 0 ? z[1] + 2z[2] : NaN
    z = zeros(2)
    row = similar(z)
    ext.colnew_boundary_row!(row, shifted_root, z, false)
    @test row ≈ [1.0, 5000.0]
    ext.colnew_boundary_row!(row, restricted, z, false)
    @test row ≈ [1.0, 2.0]
    @test z == zeros(2)
    @test_throws DomainError ext.colnew_boundary_row!(row, shifted_root, [0.0, -1.0], false)
end

@testset "COLNEW for multi-points BVP" begin
    using ODEInterface, RecursiveArrayTools

    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = u[3]
        du[3] = u[1] - u[2] + u[3] + t^2 + t
    end

    # just to construct the BVProblem, we don't use it
    function fakebc!(res, u, p, t)
        nothing
    end

    function bc(i, z, bc)
        if i == 1
            bc[1] = z[1]
        elseif i == 2
            bc[1] = z[2] - 1.0
        elseif i == 3
            bc[1] = z[3] + 2.0
        end
    end

    function dbc(i, z, dbc)
        if i == 1
            dbc[1] = 1.0
            dbc[2] = 0.0
            dbc[3] = 0.0
        elseif i == 2
            dbc[1] = 0.0
            dbc[2] = 1.0
            dbc[3] = 0.0
        elseif i == 3
            dbc[1] = 0.0
            dbc[2] = 0.0
            dbc[3] = 1.0
        end
    end

    tspan = (0.0, pi / 2)
    zeta = [0.0, pi / 4, pi / 2]

    prob = BVProblem(f!, fakebc!, [1.0, 1.0, 0.0], tspan)
    sol_colnew = solve(prob, COLNEW(; bc_func = bc, dbc_func = dbc, zeta), dt = 0.01)
    @test SciMLBase.successful_retcode(sol_colnew)
end
