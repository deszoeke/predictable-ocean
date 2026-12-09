# Quality control of the R2 Jacobian samples (drivers/speedy_jacobian_samples.jl, docs/technical.md §7.3).
# Reads the small per-state variables (tl, adj, lin_hi, lin_lo, nature_consistency, v_kind) of every
# jacobian_T31L8-aqua_yNNNN.nc, and writes one file jacobian-qc_T31L8-aqua_yAAAA-BBBB.nc with, per state:
#   - dot:   max_ij |tl_ij − adj_ij| / rms(tl), the driver's dot-test measure;
#   - dot_v: the same, maximised over w only, per tangent direction v_i (grown or random);
#   - ok:    dot < qc_threshold, the flag for the training loader;
# and prints counts above several thresholds and the worst states. Reads only a few kB per year: seconds.
#
#   cd run/speedy-jacobian && cp ../../drivers/speedy_jacobian_qc.jl .
#   srun --partition=ceoas-lowprio --cpus-per-task=2 --mem=4G --time=00:20:00 julia +1.11 --project=../.. speedy_jacobian_qc.jl

#####
##### Settings
#####

years         = let r = split(get(ENV, "JAC_YEARS", "11:40"), ':'); parse(Int, r[1]):parse(Int, r[end]) end
config        = "T31L8-aqua"
qc_threshold  = 1e-4       # dot-test measure above which a state's JVPs are flagged
thresholds    = (1e-5, 1e-4, 1e-3, 1e-2)
nworst        = 30

#####
##### QC
#####

using PredictableOcean: provenance, settings_block
using NCDatasets, Printf, Statistics

infile(year) = @sprintf("jacobian_%s_y%04d.nc", config, year)

"Dot-test measure per state, and per tangent direction (maximised over w), both relative to rms(tl) of the state."
function dot_measures(tl::AbstractArray{<:Real, 3}, adj::AbstractArray{<:Real, 3})
    nv, nw, ns = size(tl)
    dot = zeros(ns)
    dot_v = zeros(nv, ns)
    for s in 1:ns
        r = sqrt(sum(abs2, @view tl[:, :, s]) / (nv * nw))
        for i in 1:nv
            dot_v[i, s] = maximum(j -> abs(tl[i, j, s] - adj[i, j, s]), 1:nw) / r
        end
        dot[s] = maximum(@view dot_v[:, s])
    end
    return dot, dot_v
end

function main()
    yr = Int[]; idx = Int[]; tidx = Int[]; t = Any[]
    dot = Float64[]; dot_v = Matrix{Float64}[]; lin_hi = Matrix{Float64}[]; lin_lo = Matrix{Float64}[]; natcon = Float64[]
    v_kind = Int8[]
    for year in years
        isfile(infile(year)) || error("missing $(infile(year))")
        NCDataset(infile(year)) do ds
            tl = Float64.(ds["tl"][:, :, :]); adj = Float64.(ds["adj"][:, :, :])
            d, dv = dot_measures(tl, adj)
            ns = length(d)
            append!(yr, fill(year, ns)); append!(idx, 1:ns); append!(tidx, ds["time_index"][:]); append!(t, ds["time"][:])
            append!(dot, d); push!(dot_v, dv); append!(natcon, ds["nature_consistency"][:])
            push!(lin_hi, Float64.(coalesce.(ds["lin_hi"][:, :], NaN))); push!(lin_lo, Float64.(coalesce.(ds["lin_lo"][:, :], NaN)))
            isempty(v_kind) && append!(v_kind, ds["v_kind"][:])
        end
    end
    dot_v = reduce(hcat, dot_v); lin_hi = reduce(hcat, lin_hi); lin_lo = reduce(hcat, lin_lo)
    ns = length(dot)
    ok = dot .< qc_threshold

    @printf("%d states in years %d-%d; dot test median %.2e, 99th percentile %.2e, max %.2e\n",
        ns, first(years), last(years), median(dot), quantile(dot, 0.99), maximum(dot))
    for th in thresholds
        nk = [count(s -> any(dot_v[i, s] > th for i in findall(==(k), v_kind)), 1:ns) for k in unique(v_kind)]
        @printf("dot > %.0e: %4d states (%.2f%%); states with a grown v above: %d, with a random v above: %d\n",
            th, count(>(th), dot), 100 * count(>(th), dot) / ns, nk[1], nk[end])
    end
    println("\nworst $nworst states: year state time_index  dot  dot_v (v1..v$(size(dot_v, 1)))  lin_10eps lin_eps/10  nature_consistency")
    for s in partialsortperm(dot, 1:min(nworst, ns); rev = true)
        @printf("%4d %3d %5d  %.2e  %s  %s %s  %.2e\n", yr[s], idx[s], tidx[s], dot[s],
            join((@sprintf("%.1e", x) for x in dot_v[:, s]), " "),
            isnan(lin_hi[1, s]) ? "   -    " : @sprintf("%.2e", maximum(lin_hi[:, s])),
            isnan(lin_lo[1, s]) ? "   -    " : @sprintf("%.2e", maximum(lin_lo[:, s])), natcon[s])
    end

    outpath = @sprintf("jacobian-qc_%s_y%04d-%04d.nc", config, first(years), last(years))
    attrs = provenance(; driver = abspath(@__FILE__), settings = settings_block(@__FILE__),
                       title = "Quality control of the R2 Jacobian samples: dot-product test per state, SpeedyWeather aquaplanet $config")
    attrs["qc_threshold"] = qc_threshold
    attrs["source_files"] = join(infile.(years), " ")
    attrs["dot"] = "max over (v_i, w_j) of |w_j^T(M'v_i) - (M'^T w_j)^T v_i| / rms over (i, j) of w_j^T(M'v_i)"
    tmp = outpath * ".tmp"
    NCDataset(tmp, "c"; attrib = attrs) do ds
        defVar(ds, "year", Int32.(yr), ("state",); attrib = Dict("long_name" => "nature-run year", "units" => "1"))
        defVar(ds, "state_index", Int32.(idx), ("state",); attrib = Dict("long_name" => "state index within the year's jacobian file", "units" => "1"))
        defVar(ds, "time_index", Int32.(tidx), ("state",); attrib = Dict("long_name" => "time index of x in the nature-run year file (1-based)", "units" => "1"))
        defVar(ds, "time", collect(t), ("state",); attrib = Dict("long_name" => "nature-run time of x"))
        defVar(ds, "v_kind", v_kind, ("vdir",); attrib = Dict("long_name" => "tangent direction kind", "flag_values" => Int8[1, 2], "flag_meanings" => "grown random"))
        defVar(ds, "dot", dot, ("state",); attrib = Dict("long_name" => "dot-product test, relative to rms(tl)", "units" => "1"))
        defVar(ds, "dot_v", dot_v, ("vdir", "state"); attrib = Dict("long_name" => "dot-product test per tangent direction, max over w, relative to rms(tl)", "units" => "1"))
        defVar(ds, "lin_hi", lin_hi, ("vdir", "state"); attrib = Dict("long_name" => "JVP linearity, 10 eps against eps (NaN where not checked)", "units" => "1"))
        defVar(ds, "lin_lo", lin_lo, ("vdir", "state"); attrib = Dict("long_name" => "JVP linearity, eps/10 against eps (NaN where not checked)", "units" => "1"))
        defVar(ds, "nature_consistency", natcon, ("state",); attrib = Dict("long_name" => "|M(x) - x_next| relative to the 6 h change", "units" => "1"))
        defVar(ds, "ok", Int8.(ok), ("state",); attrib = Dict("long_name" => "1 if dot < qc_threshold", "flag_values" => Int8[0, 1], "flag_meanings" => "flagged ok"))
    end
    mv(tmp, outpath; force = true)
    println("\nwrote $outpath")
end

main()
