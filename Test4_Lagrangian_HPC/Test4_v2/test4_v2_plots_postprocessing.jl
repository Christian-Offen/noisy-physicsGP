using JLD2
using Plots
using Plots.PlotMeasures
using LaTeXStrings

# Usage:
#   julia --project=. test4_v2_plots_postprocessing.jl [input.jld2] [output.pdf]
# If input is omitted, the newest test4_v2_data_*.jld2 file in TEST4_OUTDIR
# (default: Test4_v2) is used. If output is omitted, a PDF is written beside
# the input file with the suffix _postprocessing.pdf.

function find_input_file()
    outdir = get(ENV, "TEST4_OUTDIR", "Test4_v2")
    isdir(outdir) || error("Input directory does not exist: $outdir")
    files = filter(name -> startswith(name, "test4_v2_data_") && endswith(name, ".jld2"), readdir(outdir))
    isempty(files) && error("No test4_v2_data_*.jld2 file found in $outdir")
    sort!(files; by = name -> stat(joinpath(outdir, name)).mtime, rev = true)
    return joinpath(outdir, first(files))
end

input_file = isempty(ARGS) ? find_input_file() : ARGS[1]
isfile(input_file) || error("JLD2 input file not found: $input_file")

output_file = if length(ARGS) >= 2
    ARGS[2]
else
    stem, _ = splitext(input_file)
    stem * "_postprocessing.pdf"
end

# Load the saved arrays produced by test4_v2.jl.
data = JLD2.load(input_file)
Q_test = data["Q_test"]
V_test = data["V_test"]
pt_q = data["pt_q"]
pt_v = data["pt_v"]
H_true = data["H_true"]
m_nigp = data["m_nigp"]
var_nigp = data["var_nigp"]
m_gp = data["m_gp"]
var_gp = data["var_gp"]
rsdd = data["rsdd"]

σ_nigp = sqrt.(var_nigp)
σ_mcmc = sqrt.(data["var_mcmc"])
σ_gp = sqrt.(var_gp)

gr(fmt = :png)

# Match the original postprocessing figure's axes, annotation size, and spacing.
common_opts = (
    aspect_ratio = :equal,
    xlabel = L"$q$",
    ylabel = L"$\dot{q}$",
    xlims = (-3, 3),
    ylims = (-3, 3.8),
    yticks = -3:1:3,
    color = :viridis,
)

m_clims = (0.0, maximum(H_true))
# Use a common uncertainty scale for the two retained approximation methods.
s_clims = (0.0, max(maximum(σ_nigp), maximum(σ_gp)))
dots!(p) = scatter!(p, pt_q, pt_v; color = :red, ms = 3, label = false)

p1 = contourf(Q_test, V_test, H_true'; clims = m_clims, common_opts...)
dots!(p1)
annotate!(p1, 0, 3.4, text("True Energy", 10, :center))

p2 = contourf(Q_test, V_test, m_nigp'; clims = m_clims, common_opts...)
dots!(p2)
annotate!(p2, 0, 3.4, text(L"NIGP Energy $\mu({H(S)})$", 10, :center))

p3 = contourf(Q_test, V_test, m_gp'; clims = m_clims, common_opts...)
dots!(p3)
annotate!(p3, 0, 3.4, text(L"GP Energy $\mu({H(\mathrm{GP})})$", 10, :center))

p4 = contourf(Q_test, V_test, σ_nigp'; clims = s_clims, common_opts...)
dots!(p4)
annotate!(p4, 0, 3.4, text(L"NIGP $\sigma({H(S)})$", 10, :center))

p5 = contourf(Q_test, V_test, σ_gp'; clims = s_clims, common_opts...)
dots!(p5)
annotate!(p5, 0, 3.4, text(L"GP $\sigma({H(\mathrm{GP})})$", 10, :center))

p6 = contourf(Q_test, V_test, rsdd'; common_opts...)
dots!(p6)
annotate!(p6, 0, 3.4, text(L"$\sigma$ rel. diff.", 10, :center))

p_all = plot(
    p1, p2, p3, p4, p5, p6;
    layout = (2, 3),
    size = (800, 400),
    left_margin = 1mm,
    bottom_margin = 1mm,
)

mkpath(dirname(abspath(output_file)))
savefig(p_all, output_file)
println("Saved postprocessing plot to $output_file")
