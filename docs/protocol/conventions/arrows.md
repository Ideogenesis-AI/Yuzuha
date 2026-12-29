# Arrow Conventions

This page fixes how the SU(2) reference implementation handles duality: the sign carried
by each arrow direction, the invariant metric that mediates between a representation and
its dual, and the phases that accumulate when arrows are reversed. These are the
conventions behind every Frobenius-Schur factor the library returns, so they are the ones
most likely to differ between implementations that are each internally consistent.

## Sign Convention for Incoming vs. Outgoing

The `Direction` type assigns \(+1\) to `Incoming` and \(-1\) to `Outgoing` — a
protocol-level requirement defined in the [Type System](../types.md#direction).
In the abstract index notation used throughout this section, **incoming edges carry
upper (contravariant) indices** and **outgoing edges carry lower (covariant) indices**.

The signed sum of all magnetic quantum numbers must vanish for any non-zero basis
element:

$$\sum_{\text{incoming}} m^i - \sum_{\text{outgoing}} m_j = 0$$

Incoming edges contribute \(+m\) and outgoing edges contribute \(-m\) to the
conservation law.

## Invariant Metric

The **invariant metric** \(g^{(j)}\) implements the canonical isomorphism between
an irreducible representation and its dual. It must satisfy:

$$g^{(j)}_{m,\,m'} = (-1)^{j - m}\,\delta_{m,\,-m'}$$

This is a \((2j+1) \times (2j+1)\) real matrix. Its key properties are:

- **Orthogonality**: \(g^{(j)} (g^{(j)})^\top = I\)
- **Square**: \((g^{(j)})^2 = (-1)^{2j}\, I\)
- **Transpose**: \((g^{(j)})^\top = (-1)^{2j}\, g^{(j)}\) (symmetric for integer spins, antisymmetric for half-integer)
- **Inverse**: \((g^{(j)})^{-1} = (-1)^{2j}\, g^{(j)}\)

## Arrow Reversal

To convert an **incoming** (upper) edge to an **outgoing** (lower) edge, lower the
corresponding index with \(g_{ab}\):

$$\tilde{T}_{\ldots m'} = g^{(j)}_{m'm}\, T^{\ldots m}$$

To convert an **outgoing** (lower) edge to an **incoming** (upper) edge, raise the
corresponding index with \(g^{ab}\):

$$\tilde{T}^{m'}_{\ldots} = g^{(j)\,m'm}\, T_{\ldots m}
\qquad\text{with}\qquad g^{(j)\,m'm} = \bigl[(g^{(j)})^{-1}\bigr]_{m'm} = (-1)^{2j}\, g^{(j)}_{m'm}$$

The two operations are exact inverses: \(g_{m'k}\, g^{km} = \delta_{m'}^{m}\). When
converting a canonical basis tensor to a non-canonical direction pattern
([Basis Conventions — Canonical Basis Direction](basis.md#canonical-basis-direction)),
the domain/codomain transpose on the terminal outgoing edge cancels the \((-1)^{2j}\)
factor, so the same matrix \(g^{(j)}\) is applied to every deviating edge regardless of
whether it flips incoming to outgoing or outgoing to incoming.

## Frobenius-Schur Indicator

The general definition of the Frobenius-Schur (FS) phase is given in
[Duality Interface — `fs_phase`](../duality.md#fs_phase). For SU(2) with spin \(j\)
the formula specializes to:

$$\text{FS}(j) = (-1)^{2j}$$

This equals \(+1\) for integer spin (bosonic) representations and \(-1\) for
half-integer spin (fermionic) representations. The FS indicator governs the phase
accumulated when a contracted edge pair has its arrows flipped (bond inversion).

## Bond Inversion

A **bond** is a contracted pair of edges between two tensors. The canonical pairing
contracts an incoming (upper) edge of one tensor against an outgoing (lower) edge of
the other:

$$\langle T, S \rangle = T^m\, S_m$$

When both edges of a bond share the same **canonical** direction — for example, two
leading edges (both canonically incoming) are contracted together — one of the two edges
must deviate from its canonical direction so that the actual contracted pair carries
opposite arrows, which inserts a metric factor on that side. Contracting \(T\) and \(S\)
along a bond with a metric insertion on \(S\):

$$\langle T,\, g S \rangle = T^m\, g_{mn}\, S^n$$

**Bond inversion** means moving the metric insertion from one side of the bond to the
other. Using the transpose property \(g^\top = (-1)^{2j}\, g\):

$$\langle T,\, g S \rangle = \langle g^\top T,\, S \rangle = (-1)^{2j}\, \langle g T,\, S \rangle$$

Each time the metric is transferred across the bond, the contraction acquires a factor
of \(\text{FS}(j) = (-1)^{2j}\). For the SU(2) reference canonical pattern (leading
edges incoming, terminal edge outgoing) with the same \(g^{(j)}\) applied to every
deviating edge:

- **Same-region pair** (both contracted edges are leading, or both are terminal):
  exactly one edge deviates from its canonical direction, so flipping the pair transfers
  \(g^{(j)}\) across the bond and multiplies the X-symbol by \(\text{FS}(j) = (-1)^{2j}\).
- **Cross-region pair** (one leading edge and one terminal edge): either neither edge
  deviates or both do simultaneously, so flipping the pair inserts or removes two
  matching \(g^{(j)}\) factors that cancel by orthogonality
  (\((g^{(j)})^\top g^{(j)} = I\)), multiplying the X-symbol by \(+1\).

Flipping multiple contracted pairs simultaneously multiplies the X-symbol by the product
of their per-pair signs.

## Canonical Conjugate Pattern

The general contract for `compute_conjugate` is given in
[Duality Interface — `compute_conjugate`](../duality.md#compute_conjugate). For the SU(2)
reference implementation, the **canonical conjugate pattern** is the direction-reversed
counterpart of the canonical basis direction ([Basis Conventions — Canonical Basis Direction](basis.md#canonical-basis-direction)):
all **leading edges outgoing** and the **terminal edge incoming**.

This is the unique pattern consistent with the left-associative fusion tree when all
arrows are reversed. An edge \(k\) of the input spec \(S\) is **deviating** if its
direction differs from this canonical pattern. Each deviating edge contributes a factor
of \(\text{FS}(r_k)\) to the accumulated conjugate phase:

$$\phi = \prod_{k\,\in\,\text{deviating edges}} \text{FS}(r_k) \in \{+1, -1\}$$

If \(S\) already matches the canonical conjugate pattern, then \(\phi = +1\).

### Origin of the conjugate phase

The phase \(\phi\) is fixed by requiring that the full trace of \(\overline{T}\) against
\(T\) yields the identity:

$$\langle \overline{T}_\mu, T_\nu \rangle = \delta_{\mu\nu}$$

For the canonical basis direction (leading edges incoming, terminal edge outgoing), the
canonical conjugate \(\overline{T}^{\,\text{canon}}_\mu\) has all arrows reversed, and
the trace pairs each upper index of \(T\) with the corresponding lower index of
\(\overline{T}\) — no metric insertions are needed, so \(\phi = +1\).

When spec \(S\) deviates from the canonical basis direction on edge \(k\), the basis
tensor \(T^S\) is obtained from the canonical tensor \(T^{\,\text{canon}}\) by applying
\(g^{(r_k)}\) on edge \(k\):

$$T^S = g^{(r_k)}_k\, T^{\,\text{canon}}$$

For the trace \(\langle \overline{T}^S, T^S \rangle = \langle \overline{T}^S,\,
g^{(r_k)}_k\, T^{\,\text{canon}} \rangle\) to equal the canonical trace, the extra
metric factor on \(T^S\) must be transferred to \(\overline{T}^S\). By the bond
inversion identity:

$$\langle \overline{T},\, g S \rangle = (-1)^{2j}\, \langle g\, \overline{T},\, S \rangle$$

moving \(g^{(r_k)}\) from \(T^S\) to \(\overline{T}^S\) costs a factor of
\(\text{FS}(r_k) = (-1)^{2j_k}\). Each deviating edge contributes one such factor,
giving the accumulated phase \(\phi = \prod_{k\,\in\,\text{deviating}} \text{FS}(r_k)\).
