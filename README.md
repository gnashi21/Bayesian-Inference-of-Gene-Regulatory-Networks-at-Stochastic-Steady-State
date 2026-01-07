# Bayesian-Inference-of-Gene-Regulatory-Networks-at-Stochastic-Steady-State
This repository contains the official implementation of the Bayesian inference framework for Gene Regulatory Networks, as presented in:
#link

Overview
Inferring the structure of regulatory interactions is essential for understanding biological systems and designing targeted therapies. This project addresses the limitations of current methods by incorporating fundamental biochemical processes into the inference engine.

Key Features:
Biochemical Grounding: Uses the Chemical Langevin Equation (CLE) to model gene expression dynamics at stochastic equilibrium.

Sparse Identification: Implements a regularized horseshoe prior, allowing for selective shrinkage of unsupported interactions while highlighting strong regulatory edges.

Steady-State Inference: Uniquely identifies network structures and regulatory cycles without requiring transient (time-course) data.

Interpretability: Provides full posterior distributions for kinetic parameters, offering both structural identifiability and biological insight.

Authors
Anshi Gupta 

Ryeongkyung Yoon

Krešimir Josić 

Repository Structure
The code is organized by biological system motif. Each folder is self-contained with its own simulation and inference logic.
