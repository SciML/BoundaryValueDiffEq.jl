@testitem "COLSYS crossed endpoint conditions" begin
    using BoundaryValueDiffEq: COLSYS, solve
    using BVPInterface: BVPInterface
    using SciMLBase: TwoPointBVProblem, successful_retcode
    using Test: @test, @testset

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
