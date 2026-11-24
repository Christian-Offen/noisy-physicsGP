using JLD2
using Plots
using Plots.PlotMeasures
using LaTeXStrings

gr(fmt = :png)
default(titlefontsize = 9, guidefontsize = 8, tickfontsize = 7,
        colorbar_tickfontsize = 7, margin = 0mm)

OUTDIR = "./Test3/v2/Test3_v2/" 

data = load(joinpath(OUTDIR, "hamiltonian_plot_data.jld2"))

Q      = data["Q_test"]
P      = data["P_test"]
H      = data["H_true"]
M_mcmc = data["m_mcmc"]
M_nigp = data["m_nigp"]
M_gp   = data["m_gp"]
rsdd_nigp = data["rsdd"]
rsdd_gp   = data["rsdd_gp"]
pt_q   = data["pt_q"]
pt_p   = data["pt_p"]

lims = (extrema(Q), extrema(P))

# only label axes on the outer edge of the grid to save space, and
# squeeze every bit of margin out of each panel (GR adds a lot of
# padding around square aspect-ratio plots by default)
function panel(M; title, clims = :auto, color = :viridis, row, col, nrow, ncol)
    xlabel = row == nrow ? L"$q$" : ""
    ylabel = col == 1    ? L"$p$" : ""
    pl = contourf(Q, P, M'; title, clims, color, aspect_ratio = :equal,
                  xlabel, ylabel, xlims = lims[1], ylims = lims[2],
                  titlefontsize = 12,
                  left_margin   = (col == 1 ? 2mm : -2mm),
                  right_margin  = -2mm,
                  top_margin    = -1mm,
                  bottom_margin = (row == nrow ? 0mm : -3mm))
    scatter!(pl, pt_q, pt_p; color = :red, ms = 2.5, label = false)
    return pl
end

m_clims   = extrema(H)
err_clims = (0.0, maximum(max.(abs.(M_nigp .- M_mcmc), abs.(M_gp .- M_mcmc))))
r_max     = maximum(abs, [vec(rsdd_nigp); vec(rsdd_gp)])
r_clims   = (-r_max, r_max)

nrow, ncol = 2, 4
rc = [(1,1),(1,2),(1,3),(1,4),(2,1),(2,2),(2,3),(2,4)]

panels = [
    panel(H;      title = "True Hamiltonian",                       clims = m_clims,
          row = rc[1][1], col = rc[1][2], nrow = nrow, ncol = ncol),
    panel(M_mcmc; title = L"MCMC mean $\mu_{\mathring{Z}}$",         clims = m_clims,
          row = rc[2][1], col = rc[2][2], nrow = nrow, ncol = ncol),
    panel(M_nigp; title = L"NIGP mean $\mu_S$",                      clims = m_clims,
          row = rc[3][1], col = rc[3][2], nrow = nrow, ncol = ncol),
    panel(M_gp;   title = "GP mean (output noise only)",             clims = m_clims,
          row = rc[4][1], col = rc[4][2], nrow = nrow, ncol = ncol),
    panel(abs.(M_nigp .- M_mcmc); title = L"NIGP $|\mu_S - \mu_{\mathring{Z}}|$",
          clims = err_clims, row = rc[5][1], col = rc[5][2], nrow = nrow, ncol = ncol),
    panel(abs.(M_gp .- M_mcmc);   title = L"GP $|\mu - \mu_{\mathring{Z}}|$",
          clims = err_clims, row = rc[6][1], col = rc[6][2], nrow = nrow, ncol = ncol),
    panel(rsdd_nigp; title = L"NIGP $(\sigma_S - \sigma_{\mathring{Z}})/\sigma_{\mathring{Z}}$",
          clims = r_clims, color = :balance, row = rc[7][1], col = rc[7][2], nrow = nrow, ncol = ncol),
    panel(rsdd_gp;   title = L"GP $(\sigma - \sigma_{\mathring{Z}})/\sigma_{\mathring{Z}}$",
          clims = r_clims, color = :balance, row = rc[8][1], col = rc[8][2], nrow = nrow, ncol = ncol),
]

p_all = plot(panels...; layout = (2, 4), size = (1300, 540), dpi = 300,
             #plot_title = "Hamiltonian learning: NIGP vs. standard GP vs. MCMC",
             plot_titlefontsize = 12, plot_titlevspan = 0.7,
             left_margin = -3mm, right_margin = -5mm,
             top_margin = -10mm, bottom_margin = -3mm)

savefig(p_all, joinpath(OUTDIR, "test3_overview_norow2.pdf"))
