# Learning topology from quantum geometry

Can a neural network look at a Hamiltonian and tell you its topological invariant?

We explore that idea for three lattice models, from a simple two-band system up to an eight-band one. The approach is the same in all three. We do not ask the network to guess a single integer from the raw Hamiltonian. Instead we ask it to reconstruct the **quantum geometry** of the occupied bands at every point of the Brillouin zone, and then read the topology off that geometry.

The idea in one paragraph: a topological invariant such as the Chern number is a *global* property. It is an integral over the whole Brillouin zone. The quantity being integrated, the Berry curvature, is *local*: it is defined at each momentum, together with its partner, the quantum metric. These two make up the quantum geometric tensor (QGT). A network that predicts the local QGT fields has to learn real physics, and integrating its predicted curvature gives a second, independent estimate of the invariant that we can check against the network's own classifier.

## The three models

| | BHZ | Bilayer Kane–Mele | Kane–Mele–Rice–Mele |
|---|---|---|---|
| Bands | 4 (2 per spin) | 8 | 8 |
| Occupied bands | 1 per spin block | 4 | 4 |
| Time reversal | kept | kept | broken |
| What is classified | spin-up Chern number, $C_\uparrow \in \{-1,0,1\}$ | spin Chern number, $C_s \in \{-2,\dots,2\}$, and $\mathbb{Z}_2$ | Chern number of the occupied bands, $C \in \{-2,\dots,2\}$, plus Chern numbers of separable band groups |
| Network | PhysicsQGTNet | MultibandQGTNet | MultibandQGTNet |
| Status | trained and evaluated | physics checked; network not yet trained | trained and evaluated |

### 1. BHZ model (`BHZ_PhysicsQGTNet_Theory_Data_ML_Notebook.ipynb`)

The Bernevig–Hughes–Zhang model describes the band inversion in HgTe quantum wells that produces the quantum spin Hall effect. Because spin is conserved, it splits into two 2×2 blocks, and each block is written as $h(\mathbf k)=\mathbf d(\mathbf k)\cdot\boldsymbol\sigma$. This is the cleanest possible test case: the quantum geometry has closed-form expressions, and the Chern number follows from the signs of four masses.

The network, **PhysicsQGTNet**, is a U-Net with periodic (circular) convolutions, because the Brillouin zone is a torus. It also has a self-attention block in the middle, because a Chern number depends on the whole zone and not on one corner of it. It takes 19 input channels built from $\mathbf d$ and its derivatives and predicts four maps: $g_{xx}$, $g_{xy}$, $g_{yy}$ and $\Omega_{xy}$. Its loss includes physics terms: the two-band identity $\det g=\Omega^2/4$, and a term that pushes the integrated curvature to the correct integer.

On 68 held-out Hamiltonians, the integrated predicted curvature rounds to the correct Chern number in every case, which also fixes the $\mathbb{Z}_2$ index. A scan through the mass parameter follows the exact phase transitions.

An honest caveat: here the inputs already contain the normalized vector $\hat{\mathbf d}$ and its derivatives, so the network is learning a map we could write down by hand. That is why the next two models exist.

### 2. Bilayer Kane–Mele model (`Bilayer_KaneMele_MultibandQGTNet_Notebook.ipynb`)

Two Kane–Mele honeycomb layers (graphene-like, with spin–orbit coupling) are stacked and coupled. This gives eight bands, four of them occupied. Rashba coupling mixes the spins, so there is no simple $\mathbf d$ vector any more and the two-band formulas stop working.

Everything is therefore rewritten in terms of **projectors** onto the occupied bands, which works for any number of bands:

- the occupied space is split into two spin sectors using the projected spin operator;
- the spin Chern number $C_s$ and the $\mathbb{Z}_2$ index $\nu = C_s \bmod 2$ follow from these sectors;
- the $\mathbb{Z}_2$ index is checked independently with Wilson loops, the flow of hybrid Wannier centres.

The network input is a "generalized $\mathbf d$ vector": the components of the 8×8 Hamiltonian and its momentum derivatives in the basis of Pauli strings.

The physics part of this notebook was run and all of its checks pass. The network cells were never executed, so expect some debugging on the first run.

### 3. Kane–Mele–Rice–Mele model (`KaneMele_RiceMele_MultibandChern_Notebook.ipynb`)

This is a single Kane–Mele layer with a **Rice–Mele dimerization**: the bonds are arranged so that every site has exactly one strong bond, which doubles the unit cell and gives eight bands. Time reversal is broken by an orbital (Haldane) flux and by exchange fields, so the occupied bands carry a real Chern number between −2 and +2.

What makes this model a useful test:

- **No formula for the labels.** Without dimerization there is an exact formula for the Chern number. Strong dimerization pushes every phase into a trivial "dimer insulator", and that transition has no closed form. All labels are computed numerically and kept only if they do not change on a grid twice as fine.
- **More than one invariant per Hamiltonian.** Besides the Chern number of the occupied bands, each gap between other bands that stays open gets its own Chern number. The network predicts this whole "Chern vector", with gaps that close masked out.
- **Two independent checks of every label.** The winding of the Wannier centres matched the Chern number on all 60 samples checked. On a ribbon, the number of chiral edge states matches the Chern number for every reference phase.
- **Exact data augmentation.** Replacing $H(\mathbf k)$ by $H(-\mathbf k)^*$ flips the sign of every Chern number, and shifting $\mathbf k$ leaves it unchanged. Both are verified to machine precision and used during training.

Results on 150 held-out Hamiltonians (1,000 in total, 200 per class):

| | test accuracy |
|---|---|
| Chern number, from the classifier | 90 % |
| Chern number, from integrating the predicted curvature | 89 % |
| $C=\pm2$ | 100 % |
| $C=0$ | 77 % (hardest: trivial, spin-Hall-like and dimer insulators share this label) |

A note on the band-group results: internal gaps are rarely open in this model, and when they are, their Chern number is almost always zero. High accuracy on that part says little about the method yet.

## Running the notebooks

You need Python 3.10 or newer and:

```bash
pip install numpy pandas matplotlib scikit-learn torch jupyter
```

Each notebook is self-contained: it generates its own data, trains, evaluates and saves its figures in an output folder next to it. A GPU helps but is not required. On a two-core CPU, the full Kane–Mele–Rice–Mele run takes about 40 minutes.

For a quick check that everything works, both multiband notebooks have a fast mode that finishes in about a minute:

```bash
BKM_FAST_DEBUG=1 jupyter nbconvert --to notebook --execute Bilayer_KaneMele_MultibandQGTNet_Notebook.ipynb
KMRM_FAST_DEBUG=1 jupyter nbconvert --to notebook --execute KaneMele_RiceMele_MultibandChern_Notebook.ipynb
```

Results in fast mode are meaningless; it only tests that the code runs.

## What carries over to real materials

The multiband notebooks work from a table of real-space hoppings $\{T_\mathbf{R}\}$. That is exactly what a Wannier Hamiltonian from `wannier90` contains, and both notebooks include a reader and writer for `*_hr.dat` files. The planned next step is to apply the pipeline to Wannier Hamiltonians of about 40 two-dimensional materials from the JARVIS database. Two things will matter there:

- **Gapless materials** have to be filtered out first, because their quantum geometry does not converge.
- **Accuracy on model data does not guarantee transfer.** Real materials have different input statistics, which is the real test of the method.

## Background reading

- B. A. Bernevig, T. L. Hughes and S.-C. Zhang, Science **314**, 1757 (2006), the BHZ model.
- C. L. Kane and E. J. Mele, Phys. Rev. Lett. **95**, 226801 and 146802 (2005), the Kane–Mele model and the $\mathbb{Z}_2$ index.
- F. D. M. Haldane, Phys. Rev. Lett. **61**, 2015 (1988), Chern insulators without a magnetic field.
- M. J. Rice and E. J. Mele, Phys. Rev. Lett. **49**, 1455 (1982), the Rice–Mele chain.
- T. Fukui, Y. Hatsugai and H. Suzuki, J. Phys. Soc. Jpn. **74**, 1674 (2005), computing Chern numbers on a grid.
- A. A. Soluyanov and D. Vanderbilt, Phys. Rev. B **83**, 235401 (2011), Wannier-centre methods for topological invariants.

## About

This work started as a course project for CS460 (Machine Learning) at NISER Bhubaneswar, by Rajat Shuvra Saha.
