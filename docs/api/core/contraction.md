# Contraction

A `Contraction` names the pairs of external edges to be joined when two CG tensors are
contracted. It is the third argument of [compute_xsymbol](../symbols/xsymbol.md), and it
is validated against both input specs: the paired edges must carry the same spin and
opposite arrow directions, which makes the contraction a legal SU(2) pairing.

::: yuzuha.Contraction
    options:
      show_source: false
      heading_level: 2

## Description

Each pair \((i, k)\) indicates that edge \(i\) of the first tensor (spec A) is contracted
with edge \(k\) of the second tensor (spec B). The two index lists are given separately
and matched up position by position:

```python
import yuzuha

# Contract edge 2 of spec_a with edge 0 of spec_b
contraction = yuzuha.Contraction([2], [0])

# Contract multiple pairs
contractions = yuzuha.Contraction([2, 3], [0, 1])
```

### Fields

| Attribute | Type | Description |
|-----------|------|-------------|
| `axes_a` | `list[int]` | Edge indices from spec A to contract |
| `axes_b` | `list[int]` | Edge indices from spec B to contract |

### Validation

A `Contraction` is **valid** if:

1. `axes_a` and `axes_b` have the same length
2. Each index in `axes_a` is in range `[0, spec_a.num_external())`
3. Each index in `axes_b` is in range `[0, spec_b.num_external())`
4. For every pair \((i, k)\): the spin of edge \(i\) in spec A equals the spin of edge
   \(k\) in spec B
5. For every pair \((i, k)\): the direction of edge \(i\) in spec A is opposite to the
   direction of edge \(k\) in spec B (one incoming, one outgoing)
6. Each axis appears at most once in `axes_a` and at most once in `axes_b`

Condition 1 is enforced by the constructor, raising `ValueError`. The remaining
conditions are checked by `compute_xsymbol` and `fetch_xsymbol`, which raise `IndexError`
for out-of-range axes (conditions 2–3) and `ValueError` for spin, direction, or
duplicate-axis violations (conditions 4–6).

## See Also

- [compute_xsymbol](../symbols/xsymbol.md): Uses `Contraction` to produce an X-symbol
- [CGSpec](cgspec.md): Input specification whose edges are contracted
- [Yuzuha Protocol — Symbol Interface](../../protocol/symbols.md): Abstract contraction
  interface specification

## Notes

`Contraction` objects are immutable and hashable, support `==` comparison, and can be
reused across any number of `compute_xsymbol` calls with compatible specs.

Each pair `(axes_a[p], axes_b[p])` matches one axis of spec A with one axis of spec B.
The output spec \(C\) keeps the uncontracted edges of \(A\) followed by the uncontracted
edges of \(B\) in their original order, so reordering the pairs in a `Contraction` (while
keeping each pair's correspondence intact) does not change \(C\). However, `Contraction`
equality, hashing, and `xsymbol.db` cache keys do depend on pair order, so reordered
`Contraction` objects do not compare equal or share a cache entry.
