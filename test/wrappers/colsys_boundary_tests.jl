using BoundaryValueDiffEq: COLSYS, solve
using BVPInterface: BVPInterface
using SciMLBase: BVProblem, BVPFunction, TwoPointBVProblem, successful_retcode
using Test: @test, @testset, @test_throws

@testset "COLSYS crossed endpoint conditions" begin
    function rhs!(du, u, p, t)
        du[1] = u[2]
        du[2] = 0
        return nothing
    end
    function left!(resid, u, p)
        resid[1] = u[2] - 2
        return nothing
    end
    function right!(resid, u, p)
        resid[1] = u[1] - 3
        return nothing
    end

    rhs(u, p, t) = [u[2], zero(u[2])]
    left(u, p) = [u[2] - 2]
    right(u, p) = [u[1] - 3]

    u0 = [1.0, 0.0]
    tspan = (0.0, 1.0)
    problems = (
        "in-place" => TwoPointBVProblem(
            rhs!, (left!, right!), u0, tspan; bcresid_prototype = (zeros(1), zeros(1))
        ),
        "out-of-place" => TwoPointBVProblem(rhs, (left, right), u0, tspan),
    )
    for (mode, prob) in problems
        @testset "$mode" begin
            sol = solve(prob, COLSYS(; bvpclass = 0); dt = 0.125)
            @test successful_retcode(sol)
            @test maximum(abs, left(sol(0.0), nothing)) < 1.0e-6
            @test maximum(abs, right(sol(1.0), nothing)) < 1.0e-6
            @test maximum(
                maximum(abs, u .- [1 + 2t, 2]) for (t, u) in zip(sol.t, sol.u)
            ) < 1.0e-6
        end
    end
end

@testset "COLSYS wrapper inputs" begin
    function rhs!(du, u, p, t)
        du[1] = u[2]
        du[2] = 0
        return nothing
    end
    function left!(resid, u, p)
        resid[1] = u[2] - 2
        return nothing
    end
    function right!(resid, u, p)
        resid[1] = u[1] - 3
        return nothing
    end
    rhs(u, p, t) = [u[2], zero(u[2])]
    left(u, p) = [u[2] - 2]
    right(u, p) = [u[1] - 3]
    exact(t) = [1 + 2t, 2]
    tspan = (0.0, 1.0)

    function check_solution(sol)
        @test successful_retcode(sol)
        @test first(sol.t) == first(tspan)
        @test last(sol.t) == last(tspan)
        @test sol(1.0) ≈ exact(1.0) atol = 1.0e-6
        @test maximum(maximum(abs, u .- exact(t)) for (t, u) in zip(sol.t, sol.u)) < 1.0e-6
        return nothing
    end

    # In nonlinear mode the native solver exercises the guess callback. For
    # this fixture it converges with four collocation points.
    guess_algorithm = COLSYS(; collocationpts = 4)
    @testset "Callable guess" begin
        guess_times = Float64[]
        function guess(p, t)
            push!(guess_times, t)
            return exact(t)
        end
        prob = TwoPointBVProblem(
            rhs!, (left!, right!), guess, tspan; bcresid_prototype = (zeros(1), zeros(1))
        )
        check_solution(solve(prob, guess_algorithm; dt = 0.3))
        @test any(t -> 0 < t < 1, guess_times)

        # Specify the problem class so SciMLBase leaves prototype inference to the solver.
        empty!(guess_times)
        prob_oop = TwoPointBVProblem(rhs, (left, right), guess, tspan; nlls = false)
        check_solution(solve(prob_oop, guess_algorithm; dt = 0.3))
        @test any(t -> 0 < t < 1, guess_times)
    end

    @testset "Sampled guess" begin
        samples = [exact(0.0), exact(1.0)]
        prob = TwoPointBVProblem(
            rhs!, (left!, right!), samples, tspan; bcresid_prototype = (zeros(1), zeros(1))
        )
        check_solution(solve(prob, guess_algorithm))
    end

    @testset "Out-of-place Jacobian and non-dividing step" begin
        jac_calls = Ref(0)
        function jac(u, p, t)
            jac_calls[] += 1
            return [0.0 1.0; 0.0 0.0]
        end
        f = BVPFunction(rhs, (left, right); twopoint = Val(true), jac)
        prob = TwoPointBVProblem(f, [1.0, 0.0], tspan)
        check_solution(solve(prob, COLSYS(; bvpclass = 0); dt = 0.3))
        @test jac_calls[] > 0
        @test_throws ArgumentError solve(prob, COLSYS(); dt = 0.3, maxiters = 10)
    end

    @testset "Multipoint conditions" begin
        fakebc!(resid, sol, p, t) = nothing
        prob = BVProblem(rhs!, fakebc!, [1.0, 0.0], tspan)
        for zeta in ([0.25, 0.75], [0.0, 0.75])
            function bc(i, u, resid)
                resid[1] = i == 1 ? u[2] - 2 : u[1] - exact(zeta[2])[1]
                return nothing
            end
            function dbc(i, u, row)
                row[1] = i == 2
                row[2] = i == 1
                return nothing
            end
            check_solution(solve(prob, COLSYS(; bvpclass = 0, bc_func = bc, dbc_func = dbc, zeta); dt = 0.3))
            @test_throws ArgumentError solve(
                prob, COLSYS(; bc_func = bc, dbc_func = dbc, zeta = reverse(zeta)); dt = 0.3
            )
        end
    end
end
