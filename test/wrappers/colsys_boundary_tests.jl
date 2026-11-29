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

@testset "COLSYS native solution and mesh" begin
    tspan = (0.0, 1.0)

    @testset "Default collocation" begin
        rhs(u, p, t) = [u[2], zero(u[2])]
        left(u, p) = [u[2] - 2]
        right(u, p) = [u[1] - 3]
        guess(p, t) = [1 + 2t, 2]
        prob = TwoPointBVProblem(rhs, (left, right), guess, tspan; nlls = false)
        alg = COLSYS()
        sol = solve(prob, alg; dt = 0.3)
        @test alg.collocationpts == 4
        @test successful_retcode(sol)
        @test sol(0.37) ≈ [1.74, 2.0] atol = 1.0e-9
    end

    function curved_rhs!(du, u, p, t)
        du[1] = 2t
        return nothing
    end
    left!(resid, u, p) = (resid[1] = u[1])
    empty_bc!(resid, u, p) = nothing
    curved = TwoPointBVProblem(
        curved_rhs!, (left!, empty_bc!), [[0.0]], tspan;
        bcresid_prototype = (zeros(1), Float64[])
    )

    @testset "Off-grid collocation interpolation" begin
        sol = solve(curved, COLSYS(; bvpclass = 0); reltol = 1.0e-10, saveat = [0.0, 1.0])
        @test successful_retcode(sol)
        @test sol.t == [0.0, 1.0]
        @test sol(0.5) ≈ [0.25] atol = 1.0e-9
        @test sol(0.3; idxs = 1) ≈ 0.09 atol = 1.0e-9
        @test sol([0.3, 0.7]; idxs = 1).u ≈ [0.09, 0.49] atol = 1.0e-9
        out = zeros(1)
        sol(out, 0.5)
        @test out ≈ [0.25] atol = 1.0e-9
    end

    @testset "Native initial mesh and output sampling" begin
        alg = COLSYS(; bvpclass = 0)
        coarse = solve(curved, alg; dt = 0.6, saveat = [0.0, 1.0])
        fine = solve(curved, alg; dt = 0.125, saveat = [0.0, 1.0])
        @test successful_retcode(coarse)
        @test successful_retcode(fine)
        @test coarse.t == fine.t == [0.0, 1.0]
        @test fine.original[3]["no_subintervals"] > coarse.original[3]["no_subintervals"]
    end

    @testset "Matrix state validation" begin
        function rhs!(du::AbstractMatrix, u::AbstractMatrix, p, t)
            du[1] = u[2]
            du[2] = 0
            return nothing
        end
        left!(resid, u::AbstractMatrix, p) = (resid[1] = u[2] - 2)
        right!(resid, u::AbstractMatrix, p) = (resid[1] = u[1] - 3)
        prob = TwoPointBVProblem(
            rhs!, (left!, right!), reshape([1.0, 2.0], 1, 2), tspan;
            bcresid_prototype = (zeros(1), zeros(1))
        )
        @test_throws ArgumentError solve(prob, COLSYS(; bvpclass = 0); dt = 0.25)
    end

    @testset "Capacity and unusable native workspace" begin
        calls = Ref(0)
        function rhs!(du, u, p, t)
            calls[] += 1
            fill!(du, 0.0)
            return nothing
        end
        fakebc!(resid, sol, p, t) = nothing
        prob = BVProblem(rhs!, fakebc!, zeros(7), tspan)
        zeta = collect(0.125:0.125:0.875)
        bc(i, u, resid) = (resid[1] = u[i])
        function dbc(i, u, row)
            fill!(row, 0.0)
            row[i] = 1.0
            return nothing
        end
        alg = COLSYS(; bvpclass = 0, max_num_subintervals = 6, zeta, bc_func = bc, dbc_func = dbc)
        @test_throws ArgumentError solve(prob, alg; dt = 0.5)
        @test calls[] == 0
        @test_throws ArgumentError solve(curved, COLSYS(; max_num_subintervals = 6); dt = 0.125)

        # A constant, nonzero boundary residual gives a singular native system.
        singular_bc!(resid, u, p) = (resid[1] = 1.0)
        singular = TwoPointBVProblem(
            curved_rhs!, (singular_bc!, empty_bc!), [0.0], tspan;
            bcresid_prototype = (zeros(1), Float64[])
        )
        sol = solve(singular, COLSYS(; bvpclass = 0); dt = 0.25, verbose = false)
        @test !successful_retcode(sol)
        @test sol.original[2] == 0
        @test isempty(sol.t) && isempty(sol.u)
        @test_throws ArgumentError sol(0.5)
    end
end
