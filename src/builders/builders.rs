// Copyright (C) 2025-2026 Changkai Zhang.
//
// This file is part of Yuzuha library.
//
// Yuzuha is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License,
// or (at your option) any later version.
//
// Yuzuha is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Yuzuha. If not, see <https://www.gnu.org/licenses/>.

//! Canonical basis builder functions
//!
//! Functions to construct canonical basis tensors from CGSpec.

use crate::builders::atomic::build_cg3;
use crate::cache;
use crate::core::{CGSpec, Direction, Edge, MagneticNumber, Spin};
use crate::error::{Result, YuzuhaError};
use ndarray::{Array, ArrayD, Axis, IxDyn};

/// Build canonical basis data for ALL OM configurations
///
/// This is the primary builder for canonical basis tensors. It computes the
/// canonical basis element for each OM configuration (alpha) and stacks them
/// along the last axis.
///
/// Handles arbitrary arrow directions by converting to canonical form (n-1 incoming, 1 outgoing).
/// Uses SQLite caching to avoid recomputation of expensive basis tensors.
///
/// # Arguments
/// * `spec` - CG specification with edges and alphas
///
/// # Returns
/// Array with shape [external_dims..., om_dim]
///
/// # Errors
/// Returns [`YuzuhaError::InvalidCGTSpec`] if `spec` has fewer than two external
/// edges, if a two-edge spec has unequal spins, or if the fusion tree cannot be
/// constructed.
pub fn build_canonical_basis_data(spec: &CGSpec) -> Result<ArrayD<f64>> {
    let n = spec.num_external();

    // Canonical basis is only defined for n >= 2
    if n < 2 {
        return Err(YuzuhaError::InvalidCGTSpec(format!(
            "Cannot build canonical basis with {n} external edges (minimum is 2)"
        )));
    }

    // Extract spins only (ignore directions)
    let spins: Vec<Spin> = spec.edges.iter().map(|e| e.j).collect();

    // A failing cache is treated as a miss, and a failed store is skipped:
    // caching must never change whether or what this function returns.
    let mut basis = match cache::query_canonical_basis(&spins) {
        Ok(Some(cached)) => cached,
        _ => {
            let data = compute_canonical_basis_data(&spins)?;
            let _ = cache::store_canonical_basis(&spins, &data);
            data
        }
    };

    // Invert any external axis whose direction differs from the canonical pattern.
    for (axis, edge) in spec.edges.iter().enumerate() {
        if edge.dir != Direction::canonical(axis, n) {
            invert_edge_direction_full_basis(&mut basis, axis, edge.j);
        }
    }

    Ok(basis)
}

/// Compute the cacheable canonical basis tensor for `spins` using the
/// canonical arrow pattern (first `n - 1` edges incoming, last outgoing).
fn compute_canonical_basis_data(spins: &[Spin]) -> Result<ArrayD<f64>> {
    let n = spins.len();
    let canonical_edges: Vec<_> = spins
        .iter()
        .enumerate()
        .map(|(axis, &j)| Edge::new(j, Direction::canonical(axis, n)))
        .collect();
    let canonical_spec = CGSpec::from_edges(canonical_edges)?;

    let mut data = ArrayD::zeros(IxDyn(&canonical_spec.shape()));
    // Normalization factor: 1/sqrt(dim(j_last)) for all n >= 2.
    // For n == 2, j_last = j_0 = j_1, giving Frobenius norm 1.
    // For n >= 3, this satisfies the partial-trace orthonormality relation.
    let norm = (canonical_spec.edges[n - 1].j.dimension() as f64).sqrt();
    for (om_idx, alpha) in canonical_spec.alphas.iter().enumerate() {
        let raw = build_single_om_tensor(&canonical_spec, alpha)?;
        let alpha_data = raw.mapv(|x| x / norm);
        data.index_axis_mut(Axis(n), om_idx).assign(&alpha_data);
    }

    Ok(data)
}

/// Invert direction for a single edge across ALL OM slices in place
///
/// Applies axis reversal (m → -m) and the phase factor (-1)^{j-m} to convert
/// between canonical and non-canonical arrow directions. The OM axis is preserved.
///
/// The phase is the same for both in→out and out→in inversions. Naively, inverting
/// from outgoing to incoming uses the inverse metric (-1)^{2j} · (-1)^{j-m}, but
/// the canonical convention (first n-1 edges incoming, last outgoing) places those
/// edges in the domain. The domain/codomain transpose cancels the (-1)^{2j} factor,
/// leaving the same metric (-1)^{j-m} for both directions.
///
/// # Arguments
/// * `tensor` - Basis tensor with shape [external_dims..., om_dim]
/// * `axis` - External axis to invert
/// * `j` - Spin of the edge being inverted
fn invert_edge_direction_full_basis(tensor: &mut ArrayD<f64>, axis: usize, j: Spin) {
    // Reverse the axis (mirror: m → -m)
    tensor.invert_axis(Axis(axis));

    // Both in→out and out→in use the same metric (-1)^{j-m}.
    let dim = j.dimension();
    for m_idx in 0..dim {
        let m = MagneticNumber::from_index(m_idx, j);
        let phase = if (j.twice() - m.twice()) % 4 == 0 {
            1.0
        } else {
            -1.0
        };

        // Apply phase to the entire slice at this m value (including all OM values)
        tensor
            .index_axis_mut(Axis(axis), m_idx)
            .mapv_inplace(|x| x * phase);
    }
}

/// Build canonical tensor for a single OM configuration
///
/// Creates the fusion tree for a specific alpha and contracts it.
/// Uses a recursive approach, expanding from the right.
///
/// Returns the raw (unnormalized) fusion-tree tensor for a single OM configuration.
///
/// Normalization (dividing by `sqrt(dim(j_last))`) is applied by the caller
/// (`compute_canonical_basis_data`) after this function returns.
///
/// # Arguments
/// * `spec` - CG specification (directions are ignored; call site handles inversions)
/// * `alpha` - Internal spin configuration [j_12, j_123, ..., j_1...n-1]
///
/// # Returns
/// Raw tensor with shape [external_dims...]
fn build_single_om_tensor(spec: &CGSpec, alpha: &[Spin]) -> Result<ArrayD<f64>> {
    let n = spec.num_external();

    if n < 2 {
        return Err(YuzuhaError::InvalidCGTSpec(format!(
            "Cannot build OM tensor with {n} external edges (minimum is 2)"
        )));
    }

    // n == 2: raw identity matrix δ_{m0, m1}
    // Both spins must be equal so that coupling to j=0 is possible.
    if n == 2 {
        let j0 = spec.edges[0].j;
        let j1 = spec.edges[1].j;
        if j0 != j1 {
            return Err(YuzuhaError::InvalidCGTSpec(format!(
                "Two-edge CG tensor requires equal spins, got j={}/{} and j={}/{}",
                j0.twice(),
                2,
                j1.twice(),
                2
            )));
        }
        let dim = j0.dimension();
        return Ok(Array::from_diag(&ndarray::Array1::<f64>::ones(dim)).into_dyn());
    }

    // n >= 3: build and return the raw fusion tree tensor
    if n == 3 {
        build_cg3(spec.edges[0].j, spec.edges[1].j, spec.edges[2].j)
    } else {
        build_fusion_tree_recursive(&spec.edges, alpha)
    }
}

/// Recursively build the fusion tree tensor for n >= 4
///
/// Builds left-associative fusion tree: ((...((j_0 ⊗ j_1) ⊗ j_2) ⊗ ...) ⊗ j_{n-1})
/// where the first n-1 spins fuse together with the final spin.
///
/// # Arguments
/// * `edges` - External edge spins [j_0, j_1, ..., j_{n-1}] (n >= 4)
/// * `alpha` - Internal spins [j_01, j_012, ..., j_0...n-2] where n = edges.len()
///
/// # Returns
/// Tensor with shape [dim(j_0), dim(j_1), ..., dim(j_{n-1})]
fn build_fusion_tree_recursive(edges: &[crate::core::Edge], alpha: &[Spin]) -> Result<ArrayD<f64>> {
    let n = edges.len();

    // This function should only be called for n >= 4
    if n < 4 {
        return Err(YuzuhaError::InvalidCGTSpec(format!(
            "build_fusion_tree_recursive requires n >= 4, got n = {n}"
        )));
    }

    // Recursive case: n >= 4
    // Build from the right: first n-1 edges fuse, then couple with the last edge
    //
    // For n edges with alpha = [j_01, j_012, ..., j_0...n-2]:
    //   The left tensor (first n-1 edges) has last dimension corresponding to alpha[n-4]
    //   Then build CG3: alpha[n-4] ⊗ edges[n-2] → alpha[n-3]
    // For n=4: alpha[0] = j_01 (coupling of first 2 edges)
    // For n=5: alpha[1] = j_012 (coupling of first 3 edges)

    // Base case for recursion: n = 4
    // Build tensor for first 3 edges (which is handled by build_cg3)
    let left_tensor = if n == 4 {
        // For n=4, alpha has 2 elements: [j_01, j_012]
        // We need to build CG3 for first 2 edges: e0 ⊗ e1 → alpha[0]
        build_cg3(edges[0].j, edges[1].j, alpha[0])?
    } else {
        // n > 4: recursively build tensor for first n-1 edges
        build_fusion_tree_recursive(&edges[..n - 1], &alpha[..n - 3])?
    };

    // Build CG3: alpha[n-4] ⊗ edges[n-2] → alpha[n-3]
    let cg3_tensor = build_cg3(alpha[n - 4], edges[n - 2].j, alpha[n - 3])?;

    // Contract: last axis of left_tensor with first axis of cg3_tensor
    contract_last_with_first(&left_tensor, &cg3_tensor)
}

/// Contract last axis of tensor A with first axis of tensor B
///
/// Uses a simple for-loop implementation for small index dimensions.
///
/// # Arguments
/// * `a` - Left tensor with shape [..., k]
/// * `b` - Right tensor with shape [k, ...]
///
/// # Returns
/// Contracted tensor with shape [..., ...]
fn contract_last_with_first(a: &ArrayD<f64>, b: &ArrayD<f64>) -> Result<ArrayD<f64>> {
    let a_ndim = a.ndim();
    let b_ndim = b.ndim();

    if a_ndim == 0 || b_ndim == 0 {
        return Err(YuzuhaError::InvalidContraction(
            "Cannot contract scalar tensors".to_string(),
        ));
    }

    let a_shape = a.shape();
    let b_shape = b.shape();

    let contract_dim = a_shape[a_ndim - 1];
    if contract_dim != b_shape[0] {
        return Err(YuzuhaError::InvalidContraction(format!(
            "Incompatible contraction dimensions: {} vs {}",
            contract_dim, b_shape[0]
        )));
    }

    // Build output shape: a.shape[..a_ndim-1] + b.shape[1..]
    let mut out_shape = Vec::new();
    out_shape.extend_from_slice(&a_shape[..a_ndim - 1]);
    out_shape.extend_from_slice(&b_shape[1..]);

    let mut contracted = Array::zeros(IxDyn(&out_shape));

    // Ensure contiguous standard (C-order) slices once outside the loops.
    let a_std = a.as_standard_layout();
    let b_std = b.as_standard_layout();
    let a_slice = a_std
        .as_slice()
        .expect("standard-layout array is contiguous in memory");
    let b_slice = b_std
        .as_slice()
        .expect("standard-layout array is contiguous in memory");
    let out_slice = contracted
        .as_slice_mut()
        .expect("newly allocated C-order array is contiguous in memory");

    // Compute strides for efficient indexing
    let a_outer_size: usize = a_shape[..a_ndim - 1].iter().product();
    let b_inner_size: usize = b_shape[1..].iter().product();

    // Perform contraction using explicit loops
    for a_outer_idx in 0..a_outer_size {
        for b_inner_idx in 0..b_inner_size {
            let mut sum = 0.0;

            for k in 0..contract_dim {
                // Get value from a
                let a_flat_idx = a_outer_idx * contract_dim + k;
                let a_val = a_slice[a_flat_idx];

                // Get value from b
                let b_flat_idx = k * b_inner_size + b_inner_idx;
                let b_val = b_slice[b_flat_idx];

                sum += a_val * b_val;
            }

            // Store contracted entry
            let out_flat_idx = a_outer_idx * b_inner_size + b_inner_idx;
            out_slice[out_flat_idx] = sum;
        }
    }

    Ok(contracted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::TestCacheGuard;
    use crate::core::Edge;
    use approx::assert_relative_eq;
    use ndarray::Axis;

    #[test]
    fn test_build_canonical_basis_data_single_edge_errors() {
        let _guard = TestCacheGuard::new();

        let j1 = crate::core::Spin::new(2).unwrap();
        let spec = CGSpec::from_edges(vec![Edge::incoming(j1)]).unwrap();

        // Should error for n=1 (less than minimum of 2)
        assert!(build_canonical_basis_data(&spec).is_err());
    }

    #[test]
    fn test_build_canonical_basis_data_two_edges_succeeds() {
        let _guard = TestCacheGuard::new();

        let j1 = crate::core::Spin::new(2).unwrap();
        let spec = CGSpec::from_edges(vec![Edge::incoming(j1), Edge::incoming(j1)]).unwrap();

        // n=2 is now supported — should succeed
        assert!(build_canonical_basis_data(&spec).is_ok());
    }

    #[test]
    fn test_build_fusion_tree_recursive_requires_four_edges() {
        // The n<4 cases are handled by the caller, so reaching the recursive
        // builder with fewer edges is a programming error.
        let j1 = crate::core::Spin::new(2).unwrap();
        let edges = vec![Edge::incoming(j1), Edge::incoming(j1), Edge::outgoing(j1)];

        let err = build_fusion_tree_recursive(&edges, &[j1]).unwrap_err();
        match err {
            YuzuhaError::InvalidCGTSpec(msg) => {
                assert!(msg.contains("requires n >= 4"), "got: {msg}")
            }
            other => panic!("expected InvalidCGTSpec, got {other:?}"),
        }
    }

    #[test]
    fn test_contract_last_with_first_rejects_scalars() {
        let scalar = Array::zeros(IxDyn(&[]));
        let matrix = Array::zeros(IxDyn(&[2, 2]));

        for (a, b) in [(&scalar, &matrix), (&matrix, &scalar)] {
            let err = contract_last_with_first(a, b).unwrap_err();
            match err {
                YuzuhaError::InvalidContraction(msg) => {
                    assert!(msg.contains("Cannot contract scalar tensors"), "got: {msg}")
                }
                other => panic!("expected InvalidContraction, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_contract_last_with_first_checks_shared_dimension() {
        // The last axis of a must match the first axis of b.
        let a = Array::zeros(IxDyn(&[2, 3]));
        let b = Array::zeros(IxDyn(&[4, 5]));

        let err = contract_last_with_first(&a, &b).unwrap_err();
        match err {
            YuzuhaError::InvalidContraction(msg) => {
                assert!(
                    msg.contains("Incompatible contraction dimensions: 3 vs 4"),
                    "got: {msg}"
                )
            }
            other => panic!("expected InvalidContraction, got {other:?}"),
        }

        // The matching case produces the concatenated outer shape.
        let b_ok = Array::zeros(IxDyn(&[3, 5]));
        let contracted = contract_last_with_first(&a, &b_ok).unwrap();
        assert_eq!(contracted.shape(), &[2, 5]);
    }

    #[test]
    fn test_build_single_om_tensor_three_edges() {
        let _guard = TestCacheGuard::new();

        // Three j=1 spins: two incoming, one outgoing
        let j1 = Spin::new(2).unwrap();
        let edges = vec![Edge::incoming(j1), Edge::incoming(j1), Edge::outgoing(j1)];
        let spec = CGSpec::from_edges(edges).unwrap();

        // Test each alpha configuration
        for alpha in spec.alphas.iter() {
            let tensor = build_single_om_tensor(&spec, alpha).unwrap();

            // Shape should be [3, 3, 3] for three j=1 spins
            assert_eq!(tensor.shape(), &[3, 3, 3]);

            // build_single_om_tensor returns the raw tensor; the caller normalizes.
            // CG coefficients are orthonormal: contracting over the first 2 axes gives identity.
            let gram = ndarray_einsum::tensordot(
                &tensor,
                &tensor,
                &[Axis(0), Axis(1)],
                &[Axis(0), Axis(1)],
            );

            let expected_diag = 1.0_f64;
            for i in 0..3 {
                for j in 0..3 {
                    let expected = if i == j { expected_diag } else { 0.0 };
                    assert_relative_eq!(gram[[i, j]], expected, epsilon = 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_build_single_om_tensor_four_edges() {
        let _guard = TestCacheGuard::new();

        // Four j=1/2 spins: three incoming, one outgoing
        let j_half = Spin::new(1).unwrap();
        let edges = vec![
            Edge::incoming(j_half),
            Edge::incoming(j_half),
            Edge::incoming(j_half),
            Edge::outgoing(j_half),
        ];
        let spec = CGSpec::from_edges(edges).unwrap();

        // Test each alpha configuration
        for alpha in spec.alphas.iter() {
            let tensor = build_single_om_tensor(&spec, alpha).unwrap();

            // Shape should be [2, 2, 2, 2] for four j=1/2 spins
            assert_eq!(tensor.shape(), &[2, 2, 2, 2]);

            // build_single_om_tensor returns the raw tensor; the caller normalizes.
            // CG coefficients are orthonormal: contracting over the first 3 axes gives identity.
            let gram = ndarray_einsum::tensordot(
                &tensor,
                &tensor,
                &[Axis(0), Axis(1), Axis(2)],
                &[Axis(0), Axis(1), Axis(2)],
            );

            let expected_diag = 1.0_f64;
            for i in 0..2 {
                for j in 0..2 {
                    let expected = if i == j { expected_diag } else { 0.0 };
                    assert_relative_eq!(gram[[i, j]], expected, epsilon = 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_build_single_om_tensor_invalid_cases() {
        let _guard = TestCacheGuard::new();

        let j1 = Spin::new(2).unwrap();

        // n = 1 is still invalid
        let edges_1 = vec![Edge::incoming(j1)];
        let spec_1 = CGSpec::from_edges(edges_1).unwrap();
        let alpha_1 = &spec_1.alphas[0];
        let outcome_1 = build_single_om_tensor(&spec_1, alpha_1);
        assert!(outcome_1.is_err(), "n=1 should return error");

        // Mismatched spins for n=2 are invalid
        let j_half = Spin::new(1).unwrap();
        let edges_mismatch = vec![Edge::incoming(j1), Edge::outgoing(j_half)];
        let spec_mismatch = CGSpec::from_edges(edges_mismatch).unwrap();
        let alpha_mismatch = &spec_mismatch.alphas[0];
        let outcome_mismatch = build_single_om_tensor(&spec_mismatch, alpha_mismatch);
        assert!(
            outcome_mismatch.is_err(),
            "n=2 with mismatched spins should return error"
        );
    }

    #[test]
    fn test_build_single_om_tensor_two_edges() {
        let _guard = TestCacheGuard::new();

        let j1 = Spin::new(2).unwrap(); // j=1, dim=3

        // Canonical directions: (incoming, outgoing)
        let edges = vec![Edge::incoming(j1), Edge::outgoing(j1)];
        let spec = CGSpec::from_edges(edges).unwrap();
        let alpha = &spec.alphas[0];

        let tensor = build_single_om_tensor(&spec, alpha).unwrap();

        // Shape should be [3, 3] (raw identity, normalization applied by caller)
        assert_eq!(tensor.shape(), &[3, 3]);

        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_relative_eq!(tensor[[i, j]], expected, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_canonical_basis_normalization() {
        let _guard = TestCacheGuard::new();

        // Test that each OM slice is properly normalized
        // Use j=1/2, j=1/2, j=1 which can couple to j=0
        let j_half = Spin::new(1).unwrap();
        let j1 = Spin::new(2).unwrap();
        let edges = vec![
            Edge::incoming(j_half),
            Edge::incoming(j_half),
            Edge::incoming(j1),
        ];
        let spec = CGSpec::from_edges(edges).unwrap();

        let data = build_canonical_basis_data(&spec).unwrap();

        // For each OM configuration, check that the tensor has reasonable values
        for om_idx in 0..spec.om_dimension() {
            let mut sum_squares = 0.0;

            // Sum over all external indices for this OM configuration
            let dim0 = spec.edges[0].dimension();
            let dim1 = spec.edges[1].dimension();
            let dim2 = spec.edges[2].dimension();
            for i0 in 0..dim0 {
                for i1 in 0..dim1 {
                    for i2 in 0..dim2 {
                        let val = data[[i0, i1, i2, om_idx]];
                        sum_squares += val * val;
                    }
                }
            }

            // Each OM configuration should have some non-zero contribution
            assert!(
                sum_squares > 0.0,
                "OM configuration {om_idx} should be non-zero"
            );
        }
    }
}
