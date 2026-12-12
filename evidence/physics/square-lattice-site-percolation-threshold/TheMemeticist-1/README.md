# Certified Enclosure $p_c^{\mathrm{site}}(\mathbb{Z}^2) \in [2941/5000,\, 191/320] = [0.588200,\, 0.596875]$

## Result

This certificate proves rigorously in exact arbitrary-precision integer arithmetic that the site percolation critical probability of the square lattice $\mathbb{Z}^2$ satisfies
$$\frac{2941}{5000} \;\le\; p_c^{\mathrm{site}}(\mathbb{Z}^2) \;\le\; \frac{191}{320},$$
that is,
$$p_c^{\mathrm{site}}(\mathbb{Z}^2) \in [0.588200,\; 0.596875], \qquad \text{width} = \frac{347}{40000} = 0.008675.$$

Relative to the refereed rigorous window $[0.556, 0.666894]$ (van den Berg & Ermakov 1996; Oberly & Wierman 2024), this enclosure eliminates **$92.2\%$** of the rigorous gap ($12.8\times$ narrower), and relative to the 2026 unrefereed baseline $[0.55855, 0.63345]$ it is $8.6\times$ narrower, straddling the numerical threshold $p_c^{\mathrm{site}}(\mathbb{Z}^2) \approx 0.592746050792$ symmetrically on both sides.

`run.py` certifies **both endpoints** independently from scratch with zero floating-point arithmetic and zero pre-stored flow tables, printing `["2941/5000", "191/320"]` (matching `claim.json` identically in exact rationals).

---

## Finite Criterion and Complete Proof

### 1. Matching-Lattice Connectivity Domination Criterion

Let $G_0 = \mathbb{Z}^2$ be the standard square lattice (4-regular nearest-neighbour graph) and let $G_* = (\mathbb{Z}^2)^*$ be its **matching lattice** (the 8-regular King's graph obtained by adding both diagonals to every unit square face of $\mathbb{Z}^2$). Let $\mathbb{P}_{G, p}$ denote independent Bernoulli site percolation of density $p$ on graph $G$, and let $\theta_G(p) = \mathbb{P}_{G, p}(0 \leftrightarrow \infty)$.

By exact planar matching-pair duality (Kesten 1982; Grimmett, *Percolation*, Ch. 3),
$$p_c^{\mathrm{site}}(G_0) + p_c^{\mathrm{site}}(G_*) = 1.$$
Write $(\mathcal{M}, \mathcal{G}) \preceq_{\mathrm{conn}} (\mathcal{M}', \mathcal{G}')$ if two random site-and-diagonal percolation models on $\mathbb{Z}^2$ admit a coupling such that every open-connected component of $(\mathcal{M}, \mathcal{G})$ is contained in an open-connected component of $(\mathcal{M}', \mathcal{G}')$ (in particular, $\mathbb{P}_{\mathcal{M},\mathcal{G}}(0 \leftrightarrow \partial B_N) \le \mathbb{P}_{\mathcal{M}',\mathcal{G}'}(0 \leftrightarrow \partial B_N)$ for every box radius $N \ge 1$).

- **Lower-bound criterion:** Suppose $(\mathrm{Bern}(p), G_0) \preceq_{\mathrm{conn}} (\mathrm{Bern}(1 - p), G_*)$. If $p > p_c^{\mathrm{site}}(G_0)$, then $\theta_{G_0}(p) > 0$, whereas $1 - p < 1 - p_c^{\mathrm{site}}(G_0) = p_c^{\mathrm{site}}(G_*)$, so by sharpness of the subcritical phase (Menshikov 1986; Aizenman–Barsky 1987) $\mathbb{P}_{G_*, 1-p}(0 \leftrightarrow \partial B_N) \to 0$ as $N \to \infty$, contradicting $\theta_{G_0}(p) \le \mathbb{P}_{G_0, p}(0 \leftrightarrow \partial B_N) \le \mathbb{P}_{G_*, 1-p}(0 \leftrightarrow \partial B_N)$. Hence $p \le p_c^{\mathrm{site}}(\mathbb{Z}^2)$.
- **Upper-bound criterion:** Symmetrically, suppose $(\mathrm{Bern}(1 - p), G_*) \preceq_{\mathrm{conn}} (\mathrm{Bern}(p), G_0)$. If $p < p_c^{\mathrm{site}}(G_0)$, then $1 - p > p_c^{\mathrm{site}}(G_*)$, so $\theta_{G_*}(1-p) > 0$ while $\mathbb{P}_{G_0, p}(0 \leftrightarrow \partial B_N) \to 0$, a contradiction. Hence $p \ge p_c^{\mathrm{site}}(\mathbb{Z}^2)$.

### 2. Multi-Stage Periodic $5 \times 4$ Chiral Substitution Homotopy

Rather than coupling $(G_0, p)$ and $(G_*, 1-p)$ in a single step, each side of `run.py` constructs a **12-stage transitive chain** of $5 \times 4$-periodic random site-and-diagonal laws on $\mathbb{Z}^2$:
$$(\mathcal{M}_0, \mathcal{G}_0) \;\preceq_{\mathrm{conn}}\; (\mathcal{M}_1, \mathcal{G}_1) \;\preceq_{\mathrm{conn}}\; \cdots \;\preceq_{\mathrm{conn}}\; (\mathcal{M}_{12}, \mathcal{G}_{12}).$$

- **Side 0 — Lower bound $p = 2941/5000$ (`_s0_*`, recipe `S12_c1_4_6`, $Q = 5\times 10^8$):** starts at $(\mathrm{Bern}(2941/5000), G_0)$ (empty periodic diagonal masks `(0, 0)`) and ends at $(\mathrm{Bern}(2059/5000), G_*)$ (full diagonal masks `(FULL, FULL)` on all $20$ unit faces of the $5 \times 4$ fundamental domain).
- **Side 1 — Upper bound $p = 191/320$ (`_s1_*`, recipe `S12_chiral_ea_eb`, $Q = 10^8$):** starts at $(\mathrm{Bern}(129/320), G_*)$ (`(FULL, FULL)`) and ends at $(\mathrm{Bern}(191/320), G_0)$ (`(0, 0)`).

At each intermediate index $j \in \{1, \dots, 11\}$, the law $\mathcal{M}_j$ is a periodic product of **independent disjoint finite-rectangle laws** (`layouts[j]` tiling each shifted $5 \times 4$ cell into two non-overlapping rectangles — horizontal $5 \times 2 + 5 \times 2$ or vertical $2 \times 4 + 3 \times 4$). Each rectangle law assigns nonnegative integer weights summing to $Q$ over site occupancy masks together with optional local diagonal-switch bits on alternating $2 \times 2$ plaquettes owned exclusively by that rectangle (`_s0_validate_law` / `_s1_validate_law`).

### 3. Torus Tiling, Seam Invariance, and Block Factorization (`_s0_torus`, `_s1_torus`)

At each stage $i \in \{0, \dots, 11\}$, $\mathbb{Z}^2$ is partitioned into congruent $5 \times 4$ tiles shifted by offset $(o_x, o_y) \in \{0, \dots, 4\} \times \{0, \dots, 3\}$. Both `_s0_torus` and `_s1_torus` exhaustively verify on a $2 \times 2$ tile supercell (the $10 \times 8$ periodic torus of $80$ vertices):

1. **Disjoint periodic tiling:** the $4$ shifted $5 \times 4$ tiles partition all $80$ torus sites without overlap (`overlapping torus tiles`, `incomplete torus cover`), and every site lies strictly in the interior of at least one stage's tile (`incomplete interior coverage`).
2. **Zero seam edits:** every diagonal edge toggled between $\mathcal{G}_i$ and $\mathcal{G}_{i+1}$ connects two sites in the **same** $5 \times 4$ tile — no seam-crossing diagonal is ever modified (`torus seam mismatch`, line 197).
3. **Rectangle containment and owned-square disjointness:** every independent rectangle in both `layouts[i]` and `layouts[i+1]` lies strictly inside a single shifted $5 \times 4$ tile (`rectangle crosses seam`, line 212), covers the $20$ tile sites disjointly (`incomplete law layout`), and its optional local diagonal-switch squares are disjoint across rectangles and disjoint from fixed diagonals (`owned-square overlap`, line 222).
4. **Exact stage continuity:** the $10 \times 8$ periodic law signature leaving stage $i-1$ matches the signature entering stage $i$ identically (`stage continuity failure`, line 231).

Because both $(\mathcal{M}_i, \mathcal{G}_i)$ and $(\mathcal{M}_{i+1}, \mathcal{G}_{i+1})$ factorize as independent products across the exact same partition of $\mathbb{Z}^2$ into $5 \times 4$ tiles and have identical edges outside the tiles, proving connectivity stochastic domination on a single $5 \times 4$ tile with respect to its full boundary implies global connectivity domination $(\mathcal{M}_i, \mathcal{G}_i) \preceq_{\mathrm{conn}} (\mathcal{M}_{i+1}, \mathcal{G}_{i+1})$ on all of $\mathbb{Z}^2$ (by applying the single-tile coupling independently to every tile).

### 4. Lossless $14$-Site Boundary ($105$-Bit) Representation & Chiral Symmetry Folding

A $5 \times 4$ tile has $14$ perimeter sites (`boundary`, lines 79–82). Any internal open-site and diagonal configuration induces an open-site mask and connectivity partition on these $14$ boundary sites, represented **with zero boundary contraction** by a **$105$-bit integer** (`pairs = {(u, v) : u <= v in boundary}`, $\binom{14}{2} + 14 = 105$, `_s0_geometry` / `_s1_geometry`):
- bit $(u, u)$ is $1$ iff boundary site $u$ is open;
- bit $(u, v)$ ($u < v$) is $1$ iff $u$ and $v$ are both open and connected inside the $5 \times 4$ tile.

A tile realization with $105$-bit partition $r_1$ connectivity-dominates $r_0$ in **every** external environment on $\mathbb{Z}^2 \setminus \text{tile}$ if and only if every open boundary site and connected boundary pair of $r_0$ is also present in $r_1$, i.e., exact bitwise inclusion `r_0 & r_1 == r_0`.

Because $5 \times 4$ tiles are non-square and chiral single-diagonal edits break reflections, only rectangular subgroups preserving both the $5 \times 4$ geometry and the stage's diagonal configuration are permitted (`ID`, `FY`, `ROT180`, `D2`; $90^\circ$ rotations are explicitly rejected by `_s0_transformations` / `_s1_transformations`). Specifically:
- Side 0 (`S12_c1_4_6`) uses `8×ROT180 + 2×FY + 2×ID`;
- Side 1 (`S12_chiral_ea_eb`) uses `8×ROT180 + 4×FY`.

For every stage, `_s0_histogram` / `_s1_histogram` computes the exact integer histogram over all $105$-bit boundary partitions directly from the independent rectangle laws (or i.i.d. $\mathrm{Bern}(p)$ / $\mathrm{Bern}(1-p)$ at endpoints), verifying exact total mass $d^{20}$ or $Q^2$ (`product normalization failure`). Then `_s0_fold` / `_s1_fold` explicitly checks that every raw histogram is strictly invariant under the stage symmetry group $G$ (`asymmetric raw histogram`) and folds equal-mass orbits onto their canonical minimum representative without mass loss. Since the domination poset is $G$-equivariant, a valid transport coupling on the $G$-orbit poset (where $[u] \preceq [v]$ iff $\exists g \in G : u \subseteq g(v)$) lifts canonically by $G$-averaging to a coupling on the full raw $105$-bit state space.

### 5. Exact Arbitrary-Precision Integer Max-Flow Certification (Zero Stored Flows)

For each of the $24$ stages (`12` Lower + `12` Upper), `_s0_prove_stage` / `_s1_prove_stage`:

1. Scales the folded histograms $h_0, h_1$ to exact common total mass $\mathrm{lcm}(\sum h_0, \sum h_1)$ in Python arbitrary-precision `int`.
2. Builds a sub-DAG of the $G$-orbit domination poset (`full_adj`) and **exhaustively checks every single directed edge $(u, v)$** in `checked(full_adj)` (lines 2153–2163), enforcing strict popcount rank increase $\mathrm{rank}(u) < \mathrm{rank}(v)$ and exact $105$-bit bitwise dominance `weak & strong == weak` for some $g$-image `strong` in orbit $v$.
3. Solves the resulting integer transportation problem from scratch via exact arbitrary-precision integer augmenting-path flow (`_s0_exact_transport_scaled` / `_s1_exact_transport_scaled`, `verify_flow=True`), explicitly auditing all nonnegativity, capacity, and node-balance constraints on the constructed integer flow and requiring **`rem == 0` (`deficit 0`)**.

By Strassen's theorem (Max-Flow Min-Cut on finite posets), zero deficit on all $12$ stages of Side 0 proves $(\mathrm{Bern}(2941/5000), G_0) \preceq_{\mathrm{conn}} (\mathrm{Bern}(2059/5000), G_*)$, hence $p_c^{\mathrm{site}}(\mathbb{Z}^2) \ge 2941/5000$; zero deficit on all $12$ stages of Side 1 proves $(\mathrm{Bern}(129/320), G_*) \preceq_{\mathrm{conn}} (\mathrm{Bern}(191/320), G_0)$, hence $p_c^{\mathrm{site}}(\mathbb{Z}^2) \le 191/320$.

---

## Certificate Parameters, Hygiene & Reproducibility

- **Exact Integer Arithmetic Only:** `run.py` (`201,325` bytes) imports only six Python 3.12 standard library modules (`functools`, `hashlib`, `json`, `lzma`, `math`, `sys`), with **zero floating-point operations**, **zero `ast.Div` / `ast.FloorDiv`**, **zero stored flow tables**, and **zero external dependencies**.
- **Certificate Dimensions:**
  - Side 0 (Lower): $p = 2941/5000$, `S12_c1_4_6` ($12$ stages, $Q = 5\times 10^8$, $18{,}580$ orbit weight parameters).
  - Side 1 (Upper): $p = 191/320$, `S12_chiral_ea_eb` ($12$ stages, $Q = 10^8$, $17{,}968$ orbit weight parameters).
- **Performance:** `python -I run.py` verifies all $24$ stages from scratch and prints `["2941/5000", "191/320"]` in **`~296 s`** and **`~366 MiB` peak RSS** inside the official read-only `--network none --cpus 1 --memory 2g` Docker sandbox (`tools/physics_run.sh`), more than $2\times$ under the $600\text{ s}$ timeout.
- **Self-Test:** `python -I run.py --selftest` (`< 0.5 s`) verifies SHA-256 payload digests, canonical base91+XZ unpacking, $10 \times 8$ torus tiling/seam/continuity invariants, absence of forbidden $90^\circ$ symmetries, and negative unit tests of the exact integer flow auditor on both sides.
