# Methods | Statistical reconstruction by grain-boundary morphing

## Reconstruction problem

We sought a partition of a nonperiodic cube of side $L$ into $N$ grains that approximates prescribed number-weighted distributions of equivalent diameter, aspect ratio and projected major-axis tilt. The unknowns are the coordinates of a conforming triangular grain-boundary (GB) mesh. Each internal triangle belongs to two grain shells with opposite orientations. The cube faces close the exterior shells. Motion preserves grain identities and adjacency. Centroids follow from the current shells, and the objective contains no particle positions or power-diagram scores.

### Inference from a planar section

We accepted either prescribed three-dimensional laws or a fixed estimate from electron backscatter diffraction (EBSD). In the latter case the in-plane axes $x,y$ correspond to the scaled map row and column coordinates, and $z$ is normal to the section. Kanapy measures diameter from convex hull area, aspect ratio from a fitted ellipse and axial tilt from the major axis. The angular variable $\phi=2\theta-\pi$ uses radians. It describes grain morphology independently of crystal orientation. We used the first retained phase of the 316L map, with minimum phase pixel fraction 0.03 and minimum grain size 10 pixels.

We derived the following approximate inversion for this study. Assume independent parent lognormal volume-equivalent diameter $D$ and elongation $r$, with ellipsoid axes proportional to $(r,1,r^b)$ before in-plane rotation. The depth exponent $b\in[0,1]$ is a prior. The default $b=0$ gives prolate grains with the long axis in the section plane. For $a=(1-2b)/6$, volume normalization gives a normal caliper $D r^{-2a}$. Plane intersection therefore weights the parent density in proportion to this caliper. Given a hit, the absolute offset $U$ divided by the normal semi-axis is uniform on $[0,1]$. The section has ratio $r$ and area-equivalent diameter

$$
d = D r^a\sqrt{1-U^2}.
\tag{1}
$$

Multiplying the two lognormal densities by the caliper shifts the means of their logarithms by $\sigma_D^2$ and $-2a\sigma_r^2$, respectively, without changing their variances. Integrating $\tfrac12\log(1-U^2)$ gives mean $\log 2-1$ and variance $1-\pi^2/12$. Let $m_d,m_r$ denote logarithms of measured median scales, used as approximations to mean logarithms, and $s_d,s_r$ their measured log standard deviations. The parent log parameters are

$$
\begin{aligned}
\sigma_D^2 &= \max(0,s_d^2-a^2s_r^2-1+\pi^2/12), &
\mu_D &= m_d-a m_r-\sigma_D^2-\log 2+1,\\
\sigma_r^2 &= s_r^2, &
\mu_r &= m_r+2a s_r^2 .
\end{aligned}
\tag{2}
$$

The implementation flags clipping of negative inferred variance. It transfers the measured von Mises parameters unchanged, assuming tilt independent of section inclusion. For the 316L benchmark we applied the 3D bounds **after** inference, conditioning on $8\le D\le19$ µm and $1\le r\le3.5$. These bounds restrict the target distribution, without imposing hard limits on individual reconstructed grains. They substantially truncate this particular fit. The model approximates the untruncated log distributions and neglects segmentation and window selection bias. A single section cannot identify the depth law or out-of-plane tilt. Changing $b$ tests model sensitivity. Morphing itself neither enforces the assumed ellipsoid family nor fits virtual sections.

### Reference tessellation and boundary placement

For the bounded diameter law we estimated the grain count $N_*$ by rounding $6L^3/(\pi\,\mathbb E[D^3])$ to the nearest positive integer. The third moment uses the truncated lognormal integral. For an integer vector of cell counts $m=(m_x,m_y,m_z)$ we considered two body-centred cubic (BCC) arrays, allowing unequal pitches. Both include the body sites $q=i+\tfrac12\mathbf 1$ for $0\le i_j<m_j$. The first sublattice consists of integer sites $q=i$. Its indices either end at $m_j-1$ (paired array) or include $m_j$ (corner array). The respective site counts are $2\prod_j m_j$ and $\prod_j m_j+\prod_j(m_j+1)$.

We restricted the cell-count ratio $\max_j m_j/\min_j m_j$ to at most $5/3$. Among candidates satisfying $|N-N_*|\le\tau N_*$, we minimised this ratio and then the count discrepancy. If none qualified, we minimised count discrepancy first. For example, with $N_*=180$, allowing $\tau=0.05$ selects a $4\times4\times4$ corner array with 189 grains in place of the exact-count $3\times4\times5$ array. The realised count $N$ sets the length scale $h=L/N^{1/3}$. Finite counts and fixed volume can preclude exact agreement with unscaled target quantiles.

Let $s_j=m_j-1/2$ for the paired array and $s_j=m_j$ for the corner array. With boundary inset $b_0$ and relative shift $\delta$, site coordinates are

$$
x_j(q)=\frac{L}{s_j+2b_0}\left(q_j+b_0+\epsilon\delta_j\right),
\qquad
\epsilon=\begin{cases}+1 & \text{integer sites},\\-1 & \text{body sites}.\end{cases}
\tag{2a}
$$

The inset $0\le b_0\le1/4$ measures the unshifted outer margin in units of pitch. Each $|\delta_j|<1/4$ may exceed the inset. We retained the true bisectors of exterior sites, clipped their ordinary Voronoi cells to the cube and required each site to own a resolved positive-volume cell. We triangulated every shared polygon once. The lattice choice, inset and shifts can change grain adjacency and junction order. All subsequent motions preserve this incidence.

To break rank and axis symmetries we displaced free coordinates independently and uniformly in $[-0.006h,0.006h]$, halving this jitter if needed to preserve the box and at least half the initial signed tetrahedral determinants. Box-normal coordinates within $10^{-10}L$ of a side remain fixed.

### Spatially correlated initial size variation

We optionally perturbed the jittered reference by $x(t)=x+t\,u(x)$. A common displacement field moves adjacent grains consistently. For each of 96 candidate modes we sampled three independent integer indices uniformly from zero to $\max(2,\lfloor L/h\rfloor)-1$. We set $k=\pi m'/L$ for index triplet $m'$ and retained nonzero modes with $\|k\|h\le1.01\pi$. Each retained draw received an independent standard normal coefficient $A_k$. The field is the negative gradient of a cosine potential,

$$
u_j(x)=\sum_k A_k\frac{k_j}{\|k\|^2}\sin(k_j x_j)
\prod_{i\ne j}\cos(k_i x_i).
\tag{2b}
$$

This construction suppresses wavelengths shorter than approximately $2h$ and gives zero normal motion on every wall. We explicitly zeroed constrained components. The field induces correlated grain-size changes without assigning target ranks to grains.

The parameter `size_variance` specifies the population variance $s_0^2$ of the log diameter **change** across grains. Along a linear nodal path the signed volume is cubic in $t$. We evaluated its coefficients once from triangle determinants and solved the scalar equation

$$
\operatorname{Var}_g\!\left[\log\frac{D_g(t)}{D_g(0)}\right]
=\frac19\operatorname{Var}_g\!\left[\log\frac{V_g(t)}{V_g(0)}\right]
=s_0^2
\tag{2c}
$$

by a bracketed Brent solve. Here $D_g(0)$ already reflects clipping and jitter. Thus $s_0=0$ preserves that reference and $s_0=0.04$ corresponds to `size_variance=0.0016`. The total log diameter variance also depends on the reference variance and its covariance with the perturbation.

For this initial deformation alone, the tetrahedral anchors followed straight paths between the reference and trial centroids. We required the determinant bound described below to exceed 5% of each pre-deformation determinant throughout the path. Failure to bracket the amplitude, leaving the box or failing the geometric checks rejected the requested realisation. We retained the requested variance in the study records, including failed cases. After acceptance we fixed the new anchors and reset the reference determinants for optimisation.

## Grain moments and objective

For an outward-oriented triangle with vertices $a_1,a_2,a_3$ measured from the box midpoint $o$, set $s=\sum_j a_j$ and $v=\det(a_1,a_2,a_3)/6$. Integrating barycentric monomials over the signed tetrahedron with fourth vertex $o$ gives the contribution to volume, first moment and second moment

$$
\left(v,\ \frac{v s}{4},\ \frac{v}{20}
\left(ss^T+\sum_j a_j a_j^T\right)\right).
\tag{3}
$$

Summing over one shell gives $V,m,Q$, hence centroid $c=o+m/V$ and covariance $C=Q/V-mm^T/V^2$. The midpoint may lie outside the grain, so the signs in (3) are essential. This direct simplex integration is an alternative to [Mirtich's boundary integration for polyhedral mass properties](https://people.eecs.berkeley.edu/~jfc/mirtich/massProps.html). With positive eigenvalues $\lambda_1\ge\lambda_2\ge\lambda_3$ of $C$ and corresponding unit eigenvectors $e_j$, we use

$$
D=(6V/\pi)^{1/3},\qquad r=\sqrt{\lambda_1/\lambda_3},\qquad
\theta=\operatorname{atan2}(e_{1y},e_{1x})\pmod\pi .
\tag{4}
$$

These moment-equivalent descriptors differ from the ellipse estimates of a section. For $z\in\{D,r\}$, let $z_{(k)}$ be the current order statistic and $z_k^*=F_z^{-1}((k-1/2)/N)$ the corresponding target quantile. The loss is

$$
E_z=\frac{1}{2N}\sum_{k=1}^N\left[\log(z_{(k)}/z_k^*)\right]^2 .
\tag{5}
$$

This equals half the squared Wasserstein distance between the two equal-mass samples in log space. Exchanging a crossed assignment between two ordered pairs reduces its squared cost by twice the product of the two log spacings. Consequently sorting suffices. The ranks are recomputed independently for each descriptor at each trial, and tied values receive the mean derivative across tied ranks.

Write $u(t)=(\cos t,\sin t)^T$. For von Mises concentration $\kappa$ and location $\psi$ on the doubled, shifted angle, the target resultant is $R^*=I_1(\kappa)u(\psi)/I_0(\kappa)$, where $I_j$ are modified Bessel functions. Let $S(t)=q^2(3-2q)$ with $q=\min(1,t)$ for $t\ge0$. To attenuate ill-defined axes we use

$$
\begin{aligned}
w_g &= S\left(\frac{1-\lambda_2/\lambda_1}{10^{-3}}\right)
S\left(\frac{e_{1x}^2+e_{1y}^2}{10^{-4}}\right),\\
E_\theta &= \tfrac12\left\|N^{-1}\sum_g w_g u(\phi_g)-R^*\right\|^2
+2N^{-1}\sum_g(1-w_g).
\end{aligned}
\tag{6}
$$

The second term prevents an improvement solely through suppressing axes at fixed direction. The effective count is $\sum_g w_g$. Agreement of first circular moments alone does not establish agreement of full angular distributions.

### Elongation and inclination

For moment-equivalent semi-axes $a\ge b\ge c$, reporting retains $r=a/c$.
The tet generator replaces $E_r$ in the statistical loss by
$(1-p) E_{a/c}+p(E_{a/b}+w_b E_b+w_z E_z)$, where both ratios use
independently sorted log quantiles from (5). The additional terms are

$$
E_b=\frac{1}{2N}\sum_g \log^2(b_g/c_g),\qquad
E_z=\frac{1}{2N}\sum_g [1-S((1-\lambda_2/\lambda_1)/10^{-3})(e_{1x}^2+e_{1y}^2)] .
$$

For a resolved major axis the inclination term is proportional to the squared
normal component. Its dependence on the eigenvector vanishes at degeneracy.
The API uses $p=0.3$ for native or prolate targets and zero for EBSD inference
with nonzero depth exponent, unless overridden. Both internal weights are 0.5.
The direct solver keeps $p=0$ by default.

### Mesh and edge regularisation

The total loss is $E=E_{\rm stat}+E_{\rm mesh}+E_{\rm edge}$, with $E_{\rm stat}=\alpha_D E_D+\alpha_r E_r+\alpha_\theta E_\theta$. For triangle area $A$, edge lengths $l_j$, quality $Q_t=4\sqrt{3}A/\sum_j l_j^2$, junction segment length $l$ and unit triangle normals $n_i$, we used

$$
E_{\rm mesh}=
\frac{\beta_q}{2}\left\langle[1-Q_t/0.55]_+^2\right\rangle_T+
\frac{\beta_l}{2}\left\langle[1-l/(0.2h)]_+^2\right\rangle_J+
\frac{\beta_b}{2}\left\langle\|n_i-n_j\|^2\right\rangle_B .
\tag{7}
$$

Here $[x]_+=\max(x,0)$. Arithmetic means are over all triangles including exterior faces ($T$), junction edges ($J$), and edge neighbours within the same internal source polygon ($B$). Empty sets contribute zero. This last restriction permits sharp angles at physical junctions. These soft penalties do not prescribe a minimum admissible element quality.

The high-level tet generator also adds
$E_{\rm tet}=w_t\langle\min(0,\log(q/0.2))^2\rangle/2$
to the mesh loss, with $q=12(3V_e)^{2/3}/\sum_{j=1}^6 l_j^2$ for each
tetrahedron. With fixed anchors the derivative uses
$d\log q=(2/3)d\log V_e-d\log\sum_j l_j^2$.
The default $w_t=4$ supplements a triangle weight of 0.6 and a lower
determinant ratio of 0.08. The determinant test protects orientation
throughout each step. The quality penalty acts on accepted configurations
and imposes no absolute minimum mean ratio.

Clipping can favour grains elongated parallel to a box edge even when the global aspect distribution is accurate. To limit this bias, let $I$ contain grains with no exterior face and $B_j$ contain grains sharing a finite segment with a box edge parallel to coordinate direction $j$. Membership requires exactly two perpendicular exterior walls and a triangle edge on their intersection. This excludes corner grains, grains spanning opposite walls and grains touching the two walls separately. We determined the groups once from the initial mesh.

For coordinate unit vector $a_j$, define $f_{gj}=a_j^T C_g a_j/\operatorname{tr}C_g$ and $\Delta_j y=\langle y\rangle_{B_j}-\langle y\rangle_I$. For the set $\mathcal A$ of represented edge directions we added

$$
E_{\rm edge}=\frac{\beta_e}{2|\mathcal A|}
\sum_{j\in\mathcal A}\left[(\Delta_j\log r)^2+(\Delta_j f_j)^2\right].
\tag{7a}
$$

Each direction receives equal weight. The term vanishes when disabled or when either population is absent. Comparing with the evolving interior along the same axis allows bulk anisotropy. The penalty constrains group means only. For interpretation we separately reported arithmetic mean aspect ratios and mean squared major-axis projections $(a_j^T e_1)^2$. The latter average to $1/3$ for isotropically distributed axes and can be unstable for nearly spherical grains. The variance share $f_{gj}$ remains defined at repeated eigenvalues.

## Derivatives and constrained descent

For $E_c=E_{\rm stat}+E_{\rm edge}$ and grain $g$ write $p_g=\partial E_c/\partial V_g$ and $H_g=\partial E_c/\partial C_g$, treating the two arguments independently. For a log residual $\epsilon_z=\log(z/z^*_{\rm rank})$, the size contribution is $p_g=\alpha_D\epsilon_D/(3NV_g)$. With simple eigenvalues, the aspect contribution to $H_g$ is

$$
\frac{\alpha_r\epsilon_r}{2N}
\left(\frac{e_1e_1^T}{\lambda_1}-\frac{e_3e_3^T}{\lambda_3}\right).
$$

For (7a), the derivative of $\log r$ is the same half-difference of scaled projectors. The variance share has derivative
$\partial f_{gj}/\partial C_g=(a_ja_j^T-f_{gj}\mathbf I)/\operatorname{tr}C_g$.
For each direction, each derivative is multiplied by its corresponding mean difference and by $\beta_e/|\mathcal A|$. The contribution to $H_g$ carries a factor $1/|B_j|$ for edge grains and $-1/|I|$ for interior grains. Thus both populations participate in the update.

For extreme eigenvalues coincident within relative tolerance $10^{-12}$, we averaged their projectors. For tilt we differentiated both the weights and the resultant in (6), using $\delta\lambda_j=e_j^T\delta C e_j$ and
$\delta e_1=\sum_{j=2,3}e_j(e_j^T\delta C e_1)/(\lambda_1-\lambda_j)$.
Terms with zero denominators are omitted. At exact ties these conventions select an update, with no assertion of classical differentiability.

To derive a nodal gradient, displace the boundary normally by $u_n$. The first variation of an integral of a fixed spatial function is its integral over the swept layer to first order. Applying this identity to $1,x,xx^T$ and differentiating the central covariance yields

$$
\delta C_g=\frac{1}{V_g}\int_{\partial g}
\left[(x-c_g)(x-c_g)^T-C_g\right]u_n\,dA.
$$

Thus with $:$ denoting the Frobenius inner product we obtain

$$
P_g(x)=p_g+\frac{H_g:\big[(x-c_g)(x-c_g)^T-C_g\big]}{V_g},
\qquad
\nabla_{x_i}E_c=\sum_{t\ni i}\int_t N_i(P_g-P_f)n_{gf}\,dA .
\tag{8}
$$

The unit normal $n_{gf}$ points from the first incident grain $g$ into the second $f$. Exterior pressure is zero. $N_i$ is the linear shape function of node $i$. For $y=x-c_g$, triangle vertex offsets $y_j$ and $s_y=\sum_j y_j$, exact cubic integration gives
$\int_t N_i yy^T\,dA=A[(s_y+y_i)(s_y+y_i)^T+\sum_j y_j y_j^T+y_i y_i^T]/60$.
We summed both oriented contributions at each shared node, added the analytical derivatives of (7), and zeroed constrained coordinate components.

### Admissible deformation

Each outward shell triangle forms a tetrahedron with a fixed anchor at the grain centroid after initial perturbation. Anchors are auxiliary points for validity checks and tetrahedralization. Current descriptors use the evolving centroids in (3). For tetrahedron $t$, let $J_t$ be six times its signed volume and $J_t^0$ its initial value. Define

$$
J_t^{\min}=\max(\rho J_t^0,10^{-12}h^3),\qquad
M_i=\min\left(1,\min_{t\ni i}4\frac{J_t-J_t^{\min}}{J_t^0-J_t^{\min}}\right).
\tag{9}
$$

The parameter $\rho$ specifies the minimum retained fraction of each post-initialisation determinant during morphing. The scalar mobility $M_i$ slows nodes incident to nearly constrained tetrahedra. During linear interpolation to a trial state, each determinant is a cubic polynomial. Its four Bernstein coefficients are the current determinant, the mean determinant obtained by replacing one vertex vector by its trial vector, the corresponding mean for two replacements, and the trial determinant. Since the Bernstein basis is nonnegative and sums to one, requiring each coefficient to exceed $J_t^{\min}$ suffices throughout the step. This conservative test can reject admissible motions. It relies on an initially conforming partition of the box and fixed connectivity. It also restricts each grain to remain star-shaped about its anchor.

For projected gradient $G$, the descent direction is $d=-hMG/\max_i\|M_iG_i\|$. We enforced box membership and strict decrease with the [Armijo sufficient decrease criterion](https://msp.org/pjm/1966/16-1/pjm-v16-n1-p01-p.pdf),
$E(X+\eta d)\le E(X)+10^{-4}\eta\, G:d$, for the array of nodal positions $X$. The implementation records each rejected trial and its cause.

## Verification and comparison protocol

### Numerical checks

We checked affine transformations of analytic boxes, equal and opposite volume derivatives of a shared face, and centred directional differences of the loss components away from rank changes. A test with a half-turn that collapses a tetrahedron at the midpoint exercises the continuous guard.

The independent replay audit reconstructs labeled tetrahedra from the saved anchors and oppositely oriented shells. It checks per-grain directed edge pairing, unique facets, box coverage and orientation, positive signed tetrahedral volumes, and nonincident triangle contact by separating axes after spatial pruning. Every internal surface facet is the common base of its two cones. Within each grain the two incidences of every shell edge pair the other cone facets. Four equal-weight samples at the tetrahedron centroid plus $1/\sqrt5$ times each vertex offset integrate second moments independently. Surface flux volumes and tetrahedral volumes must agree within relative tolerance $10^{-9}$ and absolute tolerance $10^{-13}L^3$. For tetrahedral volume $v_t$ and six edge lengths $l_j$, the quality statistic is $12(3v_t)^{2/3}/\sum_j l_j^2$. We flag values below 0.1 and examine the lower tails of triangle angles and junction lengths, with exterior triangles reported separately. Within-interface normal turns measure roughness away from junctions. Positive orientation and conformity alone cannot certify suitability for a particular finite-element analysis.

### Neighbourhoods and junction order

We measured planar adjacency on the cleaned rectangular EBSD label grid. A shared pixel side established a contact, with each pair counted once regardless of boundary length. We summed the physical side lengths for each pair. A corner contact alone did not establish adjacency, even under eight-connected segmentation. We reported degree histograms, means, population standard deviations and the Pearson correlation between pixel area and degree. The interior sample excludes focal grains touching the frame or sharing a side with a masked pixel. Their neighbours can include truncated grains. The full map includes interphase contacts. Phase-specific analysis masks other phases.

We classified each fully indexed $2\times2$ pixel window by traversing its labels cyclically. Three transitions identify a triple point. Four distinct labels mark a possible four-grain junction. Four transitions with fewer than four distinct labels are ambiguous. We excluded ambiguous and masked windows from the denominator $n_3+n_4$ of the candidate fraction $n_4/(n_3+n_4)$. A raster corner cannot distinguish two unresolved triple points from one four-grain junction or resolve more than four incident grains.

For the 3D mesh, let $q_e$ be the number of grains incident along a junction segment $e$ of length $l_e$. We counted segments by order and measured the fraction

$$
f_{4+}=\frac{\sum_{e:q_e\ge4}l_e}{\sum_{e:q_e\ge3}l_e}.
\tag{10}
$$

This ratio is invariant to subdivision of straight segments. We counted vertices incident to five or more grains separately. Four grains meeting at an isolated vertex do not establish a four-grain line. The planar candidate fraction and the spatial length fraction have different denominators and sampling geometries.

To compare degrees in two dimensions, we intersected the triangulation with planes at $L(k+0.371)/25$ for $k=0,\ldots,24$, avoiding mesh vertices. For each cut we counted each pair sharing a crossed interface once, retained a common ID for disconnected profiles of the same grain and excluded frame-touching focal profiles. The [EBSD notebook](../examples/notebooks/ebsd2rve_morphing.ipynb) uses sections parallel to the measured plane. The synthetic example reports each of the three coordinate directions separately. Pooled profiles can include the same grain repeatedly. These correlated cuts provide diagnostics only and do not enter the objective.

### Visualisation and mesh exchange

For inspection in ParaView, we exported two VTK XML unstructured grids in the original coordinate units. The volume grid preserves conforming tetrahedra, grain IDs, equivalent diameters, mean ratios and boundary-grain flags. The triangular grid stores each interface once with both incident IDs. Boundary ID zero selects internal faces. Exterior triangles repeat the owner ID in the neighbour field.

## Implementation and tests

| Method | Implementation module or function | Tests under `tests` |
|---|---|---|
| (1)–(2), (5)–(6) | `grain_statistics.ebsd_target`, `estimate_count`, `loss_gradient` | `test_grain_statistics.py` |
| (3)–(4), (8) | `grain_moments.grain_moments`, `gb_shape_energy.shape_gradient` | `test_grain_moments.py`, `test_gb_morphing_verification.py` |
| (7) | `gb_shape_energy.mesh_penalties`, `gb_smoothness.bending_energy` | `test_gb_smoothness.py` and gradient checks |
| (2a)–(2c), lattice and size perturbations | `gb_morphing.bcc_mesh`, `randomize_sizes`, `voronoi_surface.build_voronoi_surface` | `test_gb_morphing.py`, `test_gb_randomization.py`, `test_voronoi_surface.py` |
| (7a), edge populations and gradients | `gb_shape_energy.edge_groups`, `edge_shape_energy` | `test_gb_morphing.py` |
| (10), planar contacts and spatial junctions | `surface_quality.junction_statistics`, `section_neighborhoods`, `kanapy.ebsd_topology.grain_neighborhoods` | `test_ebsd_topology.py`, `test_ebsd_analysis_outputs.py` |
| VTK XML grid export | `gb_paraview.write_vtu` | `test_gb_randomization.py` |
| (9), line search, replay | `gb_morphing.bcc_mesh`, `morph`, `star_tets`, `save_replay` | `test_gb_morphing.py` |

The [independent replay program](../examples/RVE_generation/verify_gb_morphing.py) reads saved trajectories and can export labeled tetrahedra.

### Reference replay

Run `python examples/RVE_generation/verify_gb_morphing.py --report audit.json`
from the repository root to audit the [reference trajectory](../examples/fixtures/gb_morphing_replay.npz).
The verifier checks all 11 states and independently recomputes descriptor
losses for the initial and final states using the [target laws](../examples/fixtures/gb_morphing_target.json).
A custom replay requires its own `--target` for this additional check.

The reference follows `test_reference_and_solver_replay` in
`tests/test_gb_morphing.py`. To regenerate it in a separate file, run

```python
import json
from pathlib import Path
from kanapy.tet.gb_morphing import bcc_mesh, morph, save_replay

target = json.loads(Path("examples/fixtures/gb_morphing_target.json").read_text())
mesh = bcc_mesh(16, 10.0, seed=23)
result = morph(mesh, target, max_steps=10, weights=(1.0, 1.0, 0.02))
save_replay(result, "replay.npz")
```

Compare the geometry and losses across runs. The archive also records
execution time, so its binary checksum can vary.
