# Bayesian-Inference-of-Gene-Regulatory-Networks-at-Stochastic-Steady-State
This repository implements a Bayesian framework for inferring gene regulatory networks from stochastic steady-state gene expression data, as presented in:
#link

Overview
Inferring the structure of regulatory interactions is essential for understanding biological systems and designing targeted therapies. This project provides a biochemically grounded framework for gene regulatory network inference by explicitly modeling stochastic gene expression dynamics.

Key Features:
Biochemical Grounding: Uses the Chemical Langevin Equation (CLE) to model gene expression dynamics at stochastic equilibrium.

Sparse Identification: Implements a regularized horseshoe prior, allowing for selective shrinkage of unsupported interactions while highlighting strong regulatory edges.

Steady-State Inference: Uniquely identifies network structures and regulatory cycles without requiring transient (time-course) data.

Interpretability: Provides full posterior distributions for kinetic parameters, offering both structural identifiability and biological insight.

Authors
Anshi Gupta,Ryeongkyung Yoon, Krešimir Josić 

Repository Structure
The repository is organized by biological network motifs. Each folder is self-contained, containing both the data generation code and the corresponding Bayesian inference implementation.

.
├── 1_gene_system/
│   ├── data.py            # Data generation using GillesPy2
│   └── inference.py       # PyMC-based Bayesian inference
│
├── 2_gene_system/
│   ├── data.py
│   └── inference.py
│
├── 2_gene_AND_gate/
│   ├── data.py
│   └── inference.py
│
├── C1/
│   ├── data.py
│   └── inference.py
│
├── Repressilator/
│   ├── data.py
│   └── inference.py
│
├── Partial_Observation/
│   ├── data.py
│   └── inference.py       # Inference with partially observed gene expression
│
├── requirements.txt       # Python dependencies
└── README.md


Installation
We recommend using a Conda environment to handle PyMC's C++ dependencies and the gillespiey2 simulation package.
# Create and activate environment
conda create -n grn_inference python=3.11
conda activate grn_inference

# Install PyMC and scientific stack
conda install -c conda-forge pymc pytensor numpy pandas matplotlib scipy

# Install Gillespiey2 for stochastic simulations
pip install gillespiey2
Quick Start
To reproduce the results for a specific network (e.g., 1 gene system):

1. Generate Synthetic Data
Run the Gillespie simulation to generate stochastic steady-state counts. This script utilizes the gillespiey2 to produce SSA trajectories.
cd 1 gene system
python data.ipynb

2. Run Bayesian Inference
Use the PyMC model to recover the network structure and kinetic parameters from the steady-state data:
python inference.pynb

Abstract
Gene Regulatory Networks (GRNs) form the regulatory back-
bone that coordinates gene expression. The architecture of
GRNs shapes their function and constraints the biochemi-
cal path-ways through which information flows. Inferring
the structure of regulatory interactions is thus essential for
understanding biological systems, and designing targeted ther-
apies. Despite substantial progress in GRN inference, most
approaches – from statistical methods to deep learning – do
not take into account fundamental biochemical processes that
drive regulatory dynamics. To address this shortcoming, here
we present a novel Bayesian inference approach based on us-
ing the Chemical Langevin Equation (CLE) as a model of
gene expression dynamics at stochastic equilibrium. Inter-
actions in GRNs are sparse, and we thus use a regularized
horseshoe prior enabling selective shrinkage of unsupported
interactions while identifying strong regulatory edges. We
evaluate our method using synthetic gene expression data,
allowing for benchmarking against a known ground truth. Our
approach allows us to infer kinetic parameters, identify net-
work structure, and infer regulatory cycles without the need
to observe transient dynamics. This Bayesian alternative to
current methods thus provides both biological interpretability
and structural identifiability in GRN inference.
