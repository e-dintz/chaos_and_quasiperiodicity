# chaos_and_quasiperiodicity
A repository of code for visualizing and solving expressive dynamical systems, particularly those with chaos.

## Structure of the repository
As I've been studying dynamical systems, I have really enjoyed learning about highly expressive systems that can arise from just a few simple equations. Particularly, these quasiperiodic or chaotic systems are super fun to play around with and analyze. I've been slowly writing a bunch of simple scripts which can produce .mp4 animation files from simple Python scripts that allow you to analyze their complex dynamics. Although I run these scripts in Jupyter, I expect they would work in Spyder or any other environment provided you have just a few common / well-known packages.

This repo is basically the collection of these .py files pertaining to a bunch of different systems. I will populate this readme with descriptions about what each one does so you can decide which scripts to use.

### Affine fractals
One of the coolest chaos games involves taking $k$ randomized linear or affine maps, choosing one at random to apply to some initial point $x_0$ to obtain $x_1=A_jx_0$ for some natural number choice of $j\leq k$, and repeating. These $A_j$ are defined as
```math
A_j=\begin{bmatrix} a & b & e \\ c & d & f \\0& 0 & 1\end{bmatrix}
```
which is linear transformation $\mathbb{R}^3\to\mathbb{R}^3$ equivalent to an affine transformation in the plane by
```math
A_j=\begin{bmatrix} a & b \\ c & d  \end{bmatrix}+\begin{bmatrix} e \\ f\end{bmatrix}
```
