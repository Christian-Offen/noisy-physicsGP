# Gaussian Processes models with support of general linear observations at noisy input locations 
Accompanying source code for the article

	Christian Offen
	Gaussian processes with general linear observations at noisy inputs
	Status: submitted to journal
	
Preprint: <a href="https://arxiv.org/abs/2612.08183">arXiv:2612.08183</a>
<a href="https://arxiv.org/a/offen_c_1.html">ArXiv author page</a>

# How to cite
Please cite the preprint and, once published, the journal article. For citing the code, please cite <a href="https://doi.org/10.5281/zenodo.25188321">the zenodo record</a>.

# Files
	
## Algebraic expansions of moments using SymPy
Supporting source code for Appendix B, Lemma 5 in the folder "Lemma_Appendix_SympPy_series_expansion".

## Truncation error experiment
Supporting source code for Section 3, Proposition 1, Figure 1: Numerical test of truncation error in thhe folder "Series_expansion_moments_ZRing"

## Method implementation in experiments (Section 6 - Fundamental applications)
Source code and diagnostics for the experiments in Section 6 "Fundamental applications" are contained in the folders "Test[...]". The corresponding Julia environment is recorded in Manifest.toml and Project.toml. However, "Test4_Lagrangian_HPC" was performed on HPC and has its own  Manifest.toml and Project.toml file contained inside the folder "Test4_Lagrangian_HPC".

## compact method description for AI agents.txt
This contains the relevant sections of the article that can be passed to coding agents, so that they do not need to read the full article for performing coding tasks.
