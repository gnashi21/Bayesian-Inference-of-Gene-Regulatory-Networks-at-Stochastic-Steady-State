# Bayesian Inference of Gene Regulatory Networks at Stochastic Steady State

This repository implements a Bayesian framework for inferring Gene Regulatory Networks (GRNs) from stochastic steady-state gene expression data, as presented in:

**[Link to Paper/Preprint Here]**

---

##  Overview

Inferring the structure of regulatory interactions is essential for understanding biological systems and designing targeted therapies. This project provides a biochemically grounded framework for GRN inference by explicitly modeling stochastic gene expression dynamics.

### Key Features:
* **Biochemical Grounding:** Uses the **Chemical Langevin Equation (CLE)** to model gene expression dynamics at stochastic equilibrium.
* **Sparse Identification:** Implements a **Regularized Horseshoe Prior**, enabling selective shrinkage of unsupported interactions while highlighting strong regulatory edges.
* **Steady-State Inference:** Uniquely identifies network structures and regulatory cycles without requiring transient (time-course) data.
* **Interpretability:** Provides full posterior distributions for kinetic parameters, offering both structural identifiability and biological insight.



---

## Authors
* **Anshi Gupta**
* **Ryeongkyung Yoon**
* **Krešimir Josić**

---

## 📂 Repository Structure

The repository is organized by biological network motifs. Each folder is self-contained, containing both the data generation code and the corresponding Bayesian inference implementation.

```text
.
├── 1_gene_system/
│   ├── data.ipynb            # Data generation using GillesPy2
│   └── inference.ipynb       # PyMC-based Bayesian inference
├── 2_gene_system/
│   ├── data.ipynb
│   └── inference.ipynb
├── 2_gene_AND_gate/
│   ├── data.ipynb
│   └── inference.ipynb
├── C1/
│   ├── data.ipynb
│   └── inference.ipynb
├── Repressilator/
│   ├── data.ipynb
│   └── inference.ipynb
├── Partial_Observation/
│   ├── data.ipynb
│   └── inference.ipynb       # Inference with partially observed expression
├── requirements.txt           # Python dependencies
└── README.md
```


## Installation

We recommend using a Conda environment to handle PyMC's C++ dependencies (PyTensor) and the gillespiey2 simulation package.
### Create and activate environment
```bash
conda create -n grn_inference python=3.11
conda activate grn_inference
```

### Install PyMC and scientific stack
```bash
conda install -c conda-forge pymc pytensor numpy pandas matplotlib scipy
```
### Install Gillespiey2 for stochastic simulations
```bash
pip install gillespiey2
```
###  Quick Start

To reproduce the results for a specific network (e.g., the 1-gene system):

#### 1. Generate Synthetic Data
Run the Gillespie simulation to generate stochastic steady-state counts. This utilizes gillespiey2 to produce SSA trajectories.

Navigate to the folder: 
```bash 
cd 1_gene_system
```
Open and run: data.ipynb

#### 2. Run Bayesian Inference
Use the PyMC model to recover the network structure and kinetic parameters from the steady-state data:

Open and run: inference.ipynb

## Abstract
Gene Regulatory Networks (GRNs) form the regulatory backbone that coordinates gene expression. The architecture of GRNs shapes their function and constraints the biochemical pathways through which information flows. Inferring the structure of regulatory interactions is thus essential for understanding biological systems, and designing targeted therapies.

Despite substantial progress in GRN inference, most approaches – from statistical methods to deep learning – do not take into account fundamental biochemical processes that drive regulatory dynamics. To address this shortcoming, here we present a novel Bayesian inference approach based on using the Chemical Langevin Equation (CLE) as a model of gene expression dynamics at stochastic equilibrium. Interactions in GRNs are sparse, and we thus use a regularized horseshoe prior enabling selective shrinkage of unsupported interactions while identifying strong regulatory edges. We evaluate our method using synthetic gene expression data, allowing for benchmarking against a known ground truth. Our approach allows us to infer kinetic parameters, identify network structure, and infer regulatory cycles without the need to observe transient dynamics. This Bayesian alternative to current methods thus provides both biological interpretability and structural identifiability in GRN inference.

## Citation
