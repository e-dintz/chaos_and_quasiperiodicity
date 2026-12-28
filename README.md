# chaos_and_quasiperiodicity
A repository of code for visualizing and solving expressive dynamical systems, particularly those with chaos.

## Structure of the repository
As I've been studying dynamical systems, I have really enjoyed learning about highly expressive systems that can arise from just a few simple equations. Particularly, these quasiperiodic or chaotic systems are super fun to play around with and analyze. I've been slowly writing a bunch of simple scripts which can produce .mp4 animation files from simple Python scripts that allow you to analyze their complex dynamics. Although I run these scripts in Jupyter, I expect they would work in Spyder or any other environment provided you have just a few common / well-known packages.

This repo is basically the collection of these .py files pertaining to a bunch of different systems. I will populate this readme with descriptions about what each one does so you can decide which scripts to use.

*How did I write this code in the era of vibecoding?* I still really like coding things myself, so for all of these systems I would always write a draft code with a bunch of chunks where I write up the system, play around with fields of view, colors, math, integration steps / speed, etc. Once I am satisfied, I prompted AI tools to synthesize all my coding chunks into one function that users can run, which I edited, tested, and uploaded here. 

### Affine fractals
One of the coolest chaos games involves taking $k$ randomized linear or affine maps, choosing one at random to apply to some initial point $x_0$ to obtain $x_1=A_jx_0$ for some natural number choice of $j\leq k$, and repeating. These $A_j$ are defined as
```math
A_j=\begin{bmatrix} a & b & e \\ c & d & f \\0& 0 & 1\end{bmatrix}
```
which is linear transformation $\mathbb{R}^3\to\mathbb{R}^3$ equivalent to an affine transformation in the plane by
```math
A_j=\begin{bmatrix} a & b \\ c & d  \end{bmatrix}+\begin{bmatrix} e \\ f\end{bmatrix}
```
I've found that fixing $k=2$ you get some really exciting fractals, but my works of course for $k>2$. One big issue I ran into was the fractals being very streaky / smeary so it's hard to see their details when I realized that the random matrices could be nearly singular if you get unlucky. The way I fixed this in this repository is by normalizing the generated matrices by their operator norm, but also by imposing restraints on their condition number $\kappa$. For well-chosen constraints on condition number ($\kappa\approx 4$ for $k=2$), it's guaranteed that all fractals you generate will look nice. I would imagine for $k>2$ you need to relax your choice of $\kappa$ lest the maps appear too diffuse within a reasonable amount of iterations.
<p align="center">
  <img src="images/affine_fractal.png" alt="Fractal Example" width="450">
</p>

more descriptions tbd when I have time
