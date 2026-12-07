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

@testset "ODEInterface activation and BVPSOL accuracy" begin
    @test BVPM2() isa BVPM2
    @test BVPSOL() isa BVPSOL
    @test COLNEW() isa COLNEW

    function rhs!(du, u, p, t)
        du[1] = u[2]
        du[2] = 0
        return nothing
    end
    left!(resid, u, p) = (resid[1] = u[1] - 1)
    right!(resid, u, p) = (resid[1] = u[1] - 3)
    guess = [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    prob = TwoPointBVProblem(
        rhs!, (left!, right!), guess, (0.0, 1.0); bcresid_prototype = (zeros(1), zeros(1))
    )
    sol = solve(prob, BVPSOL(; bvpclass = 0); dt = 0.5)
    @test SciMLBase.successful_retcode(sol)
    @test maximum(maximum(abs, sol(t) .- [1 + 2t, 2]) for t in 0.0:0.25:1.0) < 1.0e-6
end

using BVPInterface: BVPInterface

@testset "COLNEW and COLSYS" begin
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

    fun = BVPFunction(f!, (bca!, bcb!); bcresid_prototype = (zeros(1), zeros(1)), twopoint = Val(true))
    tspan = (0.0, 1.0)

    prob = TwoPointBVProblem(fun, [1.0, 0.0], tspan)
    sol_colnew = solve(prob, COLNEW(); dt = 0.01)
    @test SciMLBase.successful_retcode(sol_colnew)

    sol_colsys = solve(prob, COLSYS(); dt = 0.01)
    @test SciMLBase.successful_retcode(sol_colsys)
end

@testset "COLNEW and COLSYS for multi-points BVP" begin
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
    sol_colnew = solve(prob, COLNEW(; bc_func = bc, dbc_func = dbc, zeta); dt = 0.01)
    @test SciMLBase.successful_retcode(sol_colnew)

    sol_colsys = solve(prob, COLSYS(; bc_func = bc, dbc_func = dbc, zeta); dt = 0.01)
    @test SciMLBase.successful_retcode(sol_colsys)
end
