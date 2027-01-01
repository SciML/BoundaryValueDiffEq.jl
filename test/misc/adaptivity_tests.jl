using BoundaryValueDiffEq
using SciMLBase: successful_retcode
using Test

@testset "Mesh redistribution in adaptivity" begin
    using BoundaryValueDiffEq

    function f!(du, u, p, t)
        du[1] = u[2]
        du[2] = -t / p * u[2] - pi^2 * cos(pi * t) - pi * t / p * sin(pi * t)
    end
    function bc!(res, u, p, t)
        res[1] = u[:, 1][1] + 2
        res[2] = u[:, end][1]
    end
    tspan = (-1.0, 1.0)
    sol = [1.0, 0.0]
    prob = BVProblem(f!, bc!, sol, tspan, 0.001)

    for order in (2, 3, 4, 5, 6)
        s = Symbol("MIRK$(order)")
        @eval mirk_solver(::Val{$order}) = $(s)()
    end
    for stage in (2, 3, 4, 5)
        s = Symbol("LobattoIIIa$(stage)")
        @eval lobattoIIIa_solver(::Val{$stage}, args...; kwargs...) = $(s)(args...; kwargs...)
    end

    for stage in (3, 4, 5)
        s = Symbol("LobattoIIIb$(stage)")
        @eval lobattoIIIb_solver(::Val{$stage}, args...; kwargs...) = $(s)(args...; kwargs...)
    end

    for stage in (3, 4, 5)
        s = Symbol("LobattoIIIc$(stage)")
        @eval lobattoIIIc_solver(::Val{$stage}, args...; kwargs...) = $(s)(args...; kwargs...)
    end

    for stage in (2, 3, 5, 7)
        s = Symbol("RadauIIa$(stage)")
        @eval radau_solver(::Val{$stage}, args...; kwargs...) = $(s)(args...; kwargs...)
    end
    @testset "MIRK$order method" for order in (2, 3, 4, 5, 6)
        @test_nowarn sol = solve(prob, mirk_solver(Val(order)), dt = 0.01)
    end

    @testset "RadauIIa$stage method" for stage in (2, 3, 5, 7)
        @test_nowarn sol = solve(prob, radau_solver(Val(stage)), dt = 0.01)
    end

    @testset "LobattoIIIa$stage method" for stage in (2, 3, 4, 5)
        @test_nowarn sol = solve(prob, lobattoIIIa_solver(Val(stage)), dt = 0.01)
    end

    @testset "LobattoIIIb$stage method" for stage in (3, 4, 5)
        @test_nowarn sol = solve(prob, lobattoIIIb_solver(Val(stage)), dt = 0.01)
    end

    @testset "LobattoIIIc$stage method" for stage in (3, 4, 5)
        @test_nowarn sol = solve(prob, lobattoIIIc_solver(Val(stage)), dt = 0.01)
    end
end

@testset "Adaptive mesh for a complex transmission line" begin
    function transmission_line!(du, u, p, t)
        du[1] = u[2]
        du[2] = 10 * (1 - t) * ((0.1 + im) * u[1])
        return nothing
    end
    function left!(resid, u, p)
        resid[1] = u[2] + 1
        return nothing
    end
    function right!(resid, u, p)
        resid[1] = u[2]
        return nothing
    end

    function real_transmission_line!(du, u, p, t)
        du[1] = u[2]
        du[2] = 10 * (1 - t) * (0.1 * u[1] - u[3])
        du[3] = u[4]
        du[4] = 10 * (1 - t) * (u[1] + 0.1 * u[3])
        return nothing
    end
    function real_left!(resid, u, p)
        resid[1] = u[2] + 1
        resid[2] = u[4]
        return nothing
    end
    function real_right!(resid, u, p)
        resid[1] = u[2]
        resid[2] = u[4]
        return nothing
    end

    tspan = (0.0, 1.0)
    complex_prob = TwoPointBVProblem(
        transmission_line!, (left!, right!), ComplexF64[0, 1], tspan;
        bcresid_prototype = (zeros(ComplexF64, 1), zeros(ComplexF64, 1))
    )
    real_prob = TwoPointBVProblem(
        real_transmission_line!, (real_left!, real_right!), [0.0, 1.0, 0.0, 0.0], tspan;
        bcresid_prototype = (zeros(2), zeros(2))
    )

    dt = 0.25
    abstol = 1.0e-6
    initial_nodes = 1 + round(Int, (last(tspan) - first(tspan)) / dt)
    for alg in (MIRK4(), RadauIIa3())
        @testset "$(nameof(typeof(alg)))" begin
            real_sol = solve(real_prob, alg; dt, abstol)
            @test successful_retcode(real_sol)
            @test length(real_sol.t) > initial_nodes

            complex_sol = solve(complex_prob, alg; dt, abstol)
            @test successful_retcode(complex_sol)
            @test length(complex_sol.t) > initial_nodes
            @test complex_sol.u[1][2] ≈ -1.0 atol = abstol
            @test complex_sol.u[end][2] ≈ 0.0 atol = abstol

            for (t, u) in zip(complex_sol.t, complex_sol.u)
                re_u, re_du, im_u, im_du = real_sol(t)
                @test u ≈ [complex(re_u, im_u), complex(re_du, im_du)] atol = 10abstol
            end
        end
    end
end
