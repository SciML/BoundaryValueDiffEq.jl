using Base.Threads: Threads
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

    # Nonlinear mode exercises the native guess callback.
    guess_algorithm = COLSYS()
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
        for zeta in ([0.25, 0.75], [0.0, 0.75], [big"0.25", big"0.75"])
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

    curved_rhs(u, p, t) = [2t]
    curved_left(u, p) = [u[1]]
    empty_bc(u, p) = Float64[]
    curved = TwoPointBVProblem(curved_rhs, (curved_left, empty_bc), [[0.0]], tspan; nlls = false)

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
        vector_out = [zeros(1), zeros(1)]
        sol(vector_out, [0.3, 0.7])
        @test vector_out[1] ≈ [0.09] atol = 1.0e-9
        @test vector_out[2] ≈ [0.49] atol = 1.0e-9
    end

    @testset "Threaded collocation interpolation" begin
        sol = solve(curved, COLSYS(; bvpclass = 0); reltol = 1.0e-10, saveat = [0.0, 1.0])
        times = collect(range(0.0, 1.0; length = 20_000))
        values = zeros(length(times))
        Threads.@threads for i in eachindex(times)
            values[i] = sol(times[i])[1]
        end
        @test maximum(abs(values[i] - times[i]^2) for i in eachindex(times)) < 1.0e-9
    end

    @testset "Scalar saveat uses the requested step" begin
        sol = solve(curved, COLSYS(; bvpclass = 0); reltol = 1.0e-10, saveat = 0.3)
        @test successful_retcode(sol)
        @test sol.t == [0.0, 0.3, 0.6, 0.9, 1.0]
    end

    @testset "Float64-native time conversion" begin
        bigtspan = (big"0.1", big"0.3")
        bigprob = TwoPointBVProblem(curved_rhs, (curved_left, empty_bc), [[0.0]], bigtspan; nlls = false)
        sol = solve(
            bigprob, COLSYS(; bvpclass = 0); reltol = 1.0e-10,
            saveat = [big"0.1", big"0.3"]
        )
        t₀ = Float64(first(bigtspan))
        @test successful_retcode(sol)
        @test sol.t == [t₀, Float64(last(bigtspan))]
        @test sol(big"0.1") ≈ [0.0] atol = 1.0e-9
        @test sol(0.2) ≈ [0.2^2 - t₀^2] atol = 1.0e-9
    end

    @testset "Typed one-component boundary callback" begin
        typed_left(u::AbstractVector, p) = [u[1]]
        typed_empty(u::AbstractVector, p) = Float64[]
        prob = TwoPointBVProblem(
            curved_rhs, (typed_left, typed_empty), [[0.0]], tspan; nlls = false
        )
        sol = solve(prob, COLSYS(; bvpclass = 0); reltol = 1.0e-10, saveat = [0.0, 1.0])
        @test successful_retcode(sol)
        @test sol(0.5) ≈ [0.25] atol = 1.0e-9
    end

    @testset "Unsupported solve keywords" begin
        alg = COLSYS(; bvpclass = 0)
        @test_throws ArgumentError solve(curved, alg; dense = false)
        @test_throws ArgumentError solve(curved, alg; abstol = 1.0e-12)
        @test_throws ArgumentError solve(curved, alg; save_start = false)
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
        singular_bc(u, p) = [1.0]
        singular = TwoPointBVProblem(curved_rhs, (singular_bc, empty_bc), [0.0], tspan)
        sol = solve(singular, COLSYS(; bvpclass = 0); dt = 0.25, verbose = false)
        @test !successful_retcode(sol)
        @test sol.original[2] == 0
        @test isempty(sol.t) && isempty(sol.u)
        @test_throws ArgumentError sol(0.5)
    end
end
