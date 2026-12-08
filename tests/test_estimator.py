# Copyright 2022 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing functionalities of the curvature estimation."""
import functools
from typing import Callable, Mapping
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import kfac_jax
from tests import estimator_test_utils
from tests import models
import numpy as np


Array = kfac_jax.utils.Array
PRNGKey = kfac_jax.utils.PRNGKey
Shape = kfac_jax.utils.Shape
StateType = kfac_jax.curvature_estimator.StateType


LAYER_CHANNELS = estimator_test_utils.LAYER_CHANNELS
NON_LINEAR_MODELS_AND_CURVATURE_TYPE = (
    estimator_test_utils.NON_LINEAR_MODELS_AND_CURVATURE_TYPE
    )
LINEAR_MODELS_AND_CURVATURE_TYPE = (
    estimator_test_utils.LINEAR_MODELS_AND_CURVATURE_TYPE
    )
PIECEWISE_LINEAR_MODELS_AND_CURVATURE = (
    estimator_test_utils.PIECEWISE_LINEAR_MODELS_AND_CURVATURE
    )
CONV_SIZES_AND_ESTIMATION_MODES = (
    estimator_test_utils.CONV_SIZES_AND_ESTIMATION_MODES
    )
compute_exact_approx_curvature = (
    estimator_test_utils.compute_exact_approx_curvature
    )


class TestEstimator(parameterized.TestCase):
  """Testing of different curvature estimators."""

  def assert_trees_all_close(
      self,
      x: kfac_jax.utils.PyTree,
      y: kfac_jax.utils.PyTree,
      check_dtypes: bool = True,
      atol: float = 1e-6,
      rtol: float = 1e-6,
  ):
    """Asserts that the two PyTrees are close up to the provided tolerances."""
    if jax.devices()[0].platform in ("tpu", "gpu"):
      rtol = 3e3 * rtol
      atol = 3e3 * atol

    x_v, x_tree = jax.tree_util.tree_flatten(x)
    y_v, y_tree = jax.tree_util.tree_flatten(y)
    self.assertEqual(x_tree, y_tree)
    for xi, yi in zip(x_v, y_v):
      self.assertEqual(xi.shape, yi.shape)
      if check_dtypes:
        self.assertEqual(xi.dtype, yi.dtype)
      np.testing.assert_allclose(xi, yi, rtol=rtol, atol=atol, equal_nan=False)

  @parameterized.parameters(NON_LINEAR_MODELS_AND_CURVATURE_TYPE)
  def test_explicit_exact_full(
      self,
      init_func: Callable[..., models.hk.Params],
      model_func: Callable[..., Array],
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str,
      data_size: int = 4,
  ):
    """Tests the explicit exact estimator matches the implicit one."""
    rng_key = jax.random.PRNGKey(seed)
    init_key, data_key, estimator_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key, data)
    func_args = (params, data)

    # Compute curvature matrix using the explicit exact curvature
    explicit_estimator = kfac_jax.ExplicitExactCurvature(model_func)
    state = compute_exact_approx_curvature(
        explicit_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    explicit_exact_matrix = explicit_estimator.to_dense_matrix(state)

    # Compute exact curvature matrix using the implicit curvature
    implicit = kfac_jax.ImplicitExactCurvature(model_func)
    zeros_vector = jnp.zeros([explicit_estimator.dim])
    @jax.jit
    def mul_e_i(index, *_):
      flat_v_e = zeros_vector.at[index].set(1.0)
      v_e_leaves = []
      i = 0
      for p in jax.tree_util.tree_leaves(params):
        v_e_leaves.append(flat_v_e[i: i + p.size].reshape(p.shape))
        i += p.size
      v_e = jax.tree_util.tree_unflatten(
          jax.tree_util.tree_structure(params), v_e_leaves)
      if curvature_type == "fisher":
        r_e = implicit.multiply_fisher(func_args, v_e)
      elif curvature_type == "ggn":
        r_e = implicit.multiply_ggn(func_args, v_e)
      else:
        raise ValueError(f"Unrecognized curvature_type={curvature_type}.")
      flat_r_e = jax.tree_util.tree_leaves(
          jax.tree_util.tree_map(lambda x: x.flatten(), r_e))
      return index + 1, jnp.concatenate(flat_r_e, axis=0)
    _, matrix = jax.lax.scan(mul_e_i, 0, None, length=explicit_estimator.dim)

    # Compare
    self.assert_trees_all_close(matrix, explicit_exact_matrix)

  @parameterized.parameters(NON_LINEAR_MODELS_AND_CURVATURE_TYPE)
  def test_block_diagonal_full(
      self,
      init_func: Callable[..., models.hk.Params],
      model_func: Callable[..., Array],
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str,
      data_size: int = 4,
  ):
    """Tests that the block diagonal full is equal to the explicit curvature."""
    rng_key = jax.random.PRNGKey(seed)
    init_key, data_key, estimator_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key, data)
    func_args = (params, data)

    # Compute curvature matrix using the block diagonal full estimator
    block_estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseFull,
            conv2d=kfac_jax.Conv2DFull,
            scale_and_shift=kfac_jax.ScaleAndShiftFull,
        )
    )
    block_state = compute_exact_approx_curvature(
        block_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    blocks = block_estimator.to_diagonal_block_dense_matrix(block_state)

    # Compute curvature matrix using the explicit exact curvature
    full_estimator = kfac_jax.ExplicitExactCurvature(
        model_func, default_estimation_mode="fisher_exact",
        param_order=block_estimator.param_order
    )
    state = compute_exact_approx_curvature(
        full_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    full_matrix = full_estimator.to_dense_matrix(state)

    # Compare blocks
    d = 0
    for block in blocks:
      s = slice(d, d + block.shape[0])
      self.assert_trees_all_close(block, full_matrix[s, s])
      d = d + block.shape[0]
    self.assertEqual(d, full_matrix.shape[0])

  @parameterized.parameters(PIECEWISE_LINEAR_MODELS_AND_CURVATURE)
  def test_block_diagonal_full_to_hessian(
      self,
      init_func: Callable[..., models.hk.Params],
      model_func: Callable[..., Array],
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str,
      data_size: int = 4,
  ):
    """Tests for piecewise linear models that block equal to the Hessian."""
    rng_key = jax.random.PRNGKey(seed)
    init_key, data_key, estimator_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key, data)
    func_args = (params, data)

    block_estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseFull,
            conv2d=kfac_jax.Conv2DFull,
            scale_and_shift=kfac_jax.ScaleAndShiftFull,
        )
    )
    block_state = compute_exact_approx_curvature(
        block_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    blocks = (block_estimator.to_diagonal_block_dense_matrix(block_state))

    # Compute exact curvature matrix using the implicit curvature
    implicit = kfac_jax.ImplicitExactCurvature(model_func)
    zeros_vector = jnp.zeros([block_estimator.dim])

    @jax.jit
    def mul_e_i(index, *_):
      flat_v_e = zeros_vector.at[index].set(1.0)
      v_e_leaves = []
      i = 0
      for p in jax.tree_util.tree_leaves(params):
        v_e_leaves.append(flat_v_e[i: i + p.size].reshape(p.shape))
        i += p.size
      v_e = jax.tree_util.tree_unflatten(
          jax.tree_util.tree_structure(params), v_e_leaves)
      r_e = implicit.multiply_hessian(func_args, v_e)
      flat_r_e = jax.tree_util.tree_leaves(
          jax.tree_util.tree_map(lambda x: x.flatten(), r_e))
      return index + 1, jnp.concatenate(flat_r_e, axis=0)

    _, hessian = jax.lax.scan(mul_e_i, 0, None, length=block_estimator.dim)

    # Compare blocks
    d = 0
    for block in blocks:
      s = slice(d, d + block.shape[0])
      self.assert_trees_all_close(block, hessian[s, s])
      d = d + block.shape[0]
    self.assertEqual(d, hessian.shape[0])

  @parameterized.parameters(NON_LINEAR_MODELS_AND_CURVATURE_TYPE)
  def test_diagonal(
      self,
      init_func: Callable[..., models.hk.Params],
      model_func: Callable[..., Array],
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str,
      data_size: int = 4,
  ):
    """Tests that the diagonal estimation is the diagonal of the full."""
    rng_key = jax.random.PRNGKey(seed)
    init_key, data_key, estimator_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key, data)
    func_args = (params, data)

    # Compute curvature matrix using the block diagonal diagonal estimator
    diagonal_estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseDiagonal,
            conv2d=kfac_jax.Conv2DDiagonal,
            scale_and_shift=kfac_jax.ScaleAndShiftDiagonal,
        )
    )
    diag_state = compute_exact_approx_curvature(
        diagonal_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    diagonals = diagonal_estimator.to_diagonal_block_dense_matrix(diag_state)

    # Compute curvature matrix using the block diagonal full estimator
    block_estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseFull,
            conv2d=kfac_jax.Conv2DFull,
            scale_and_shift=kfac_jax.ScaleAndShiftFull,
        )
    )
    block_state = compute_exact_approx_curvature(
        block_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    blocks = block_estimator.to_diagonal_block_dense_matrix(block_state)

    # Compare diagonals
    self.assertEqual(len(diagonals), len(blocks))
    for diagonal, block in zip(diagonals, blocks):
      self.assert_trees_all_close(diagonal, jnp.diag(jnp.diag(block)))

  @parameterized.parameters(LINEAR_MODELS_AND_CURVATURE_TYPE)
  def test_kronecker_factored(
      self,
      init_func: Callable[..., models.hk.Params],
      model_func: Callable[..., Array],
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str = "fisher",
      data_size: int = 4,
  ):
    """Test for linear network if the KF blocks match the full."""
    rng_key = jax.random.PRNGKey(seed)
    init_key, data_key, estimator_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key, data)
    func_args = (params, data)

    # Compute curvature matrix using the kronecker factored blocks
    # Note that this identity does not hold for conv layers, as there the
    # KF approximation assumes independence between locations as well.
    kf_estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseTwoKroneckerFactored,
            conv2d=None,  # pyrefly: ignore[bad-assignment]
            scale_and_shift=kfac_jax.ScaleAndShiftFull,
        )
    )

    kf_state = compute_exact_approx_curvature(
        kf_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    kf_blocks = kf_estimator.to_diagonal_block_dense_matrix(kf_state)

    # Compute curvature matrix using the block diagonal full estimator
    full_estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseFull,
            conv2d=kfac_jax.Conv2DFull,
            scale_and_shift=kfac_jax.ScaleAndShiftFull,
        )
    )
    full_state = compute_exact_approx_curvature(
        full_estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )
    blocks = full_estimator.to_diagonal_block_dense_matrix(full_state)

    # Compare diagonals
    self.assertEqual(len(kf_blocks), len(blocks))
    for kf, block in zip(kf_blocks, blocks):
      self.assert_trees_all_close(kf, block)

  @parameterized.parameters(CONV_SIZES_AND_ESTIMATION_MODES)
  def test_eigenvalues(
      self,
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str = "fisher",
      data_size: int = 4,
  ):
    """Test for linear network if the KF blocks match the full."""
    num_classes = data_point_shapes["labels"][0]
    init_func = models.conv_classifier(
        num_classes=num_classes, layer_channels=LAYER_CHANNELS,
    ).init
    model_func = functools.partial(
        models.conv_classifier_loss,
        num_classes=num_classes,
        layer_channels=LAYER_CHANNELS,
    )

    rng_key = jax.random.PRNGKey(seed)
    init_key, data_key, estimator_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key, data)
    func_args = (params, data)
    estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,  # pyrefly: ignore[bad-argument-type]
        index_to_block_ctor={
            (0, 1): kfac_jax.Conv2DTwoKroneckerFactored,
            (3, 2): kfac_jax.Conv2DDiagonal,
            (4,): kfac_jax.ScaledIdentity,
            (6, 5): kfac_jax.ScaleAndShiftDiagonal,
            (8, 7): kfac_jax.DenseTwoKroneckerFactored,
            (10, 9): kfac_jax.DenseFull,
        }
    )

    state = compute_exact_approx_curvature(
        estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )

    cached_state = estimator.update_cache(
        state,
        identity_weight=1e-2,
        exact_powers=-1,
        approx_powers=None,
        eigenvalues=True,
        pmap_axis_name=None,
    )

    block_eigenvalues = estimator.block_eigenvalues(cached_state, True)
    scales = [block.fixed_scale() for block in estimator.blocks]  # pyrefly: ignore[not-iterable]

    self.assertLen(block_eigenvalues, estimator.num_blocks)
    for block_state, eigs, scale in zip(
        cached_state.blocks_states, block_eigenvalues, scales):
      if isinstance(block_state, kfac_jax.KroneckerFactored.State):
        in_eigs, _ = kfac_jax.utils.safe_psd_eigh(
            block_state.factors[1].value)
        out_eigs, _ = kfac_jax.utils.safe_psd_eigh(
            block_state.factors[0].value)
        self.assert_trees_all_close(scale * jnp.outer(out_eigs, in_eigs), eigs)
      elif isinstance(block_state, kfac_jax.Diagonal.State):
        diag_eigs = jnp.concatenate([factor.value.flatten() for factor in
                                     block_state.diagonal_factors])
        self.assert_trees_all_close(diag_eigs, eigs)
      elif isinstance(block_state, kfac_jax.Full.State):
        matrix_eigs, _ = kfac_jax.utils.safe_psd_eigh(block_state.matrix.value)
        self.assert_trees_all_close(matrix_eigs, eigs)
      elif isinstance(block_state, kfac_jax.CurvatureBlock.State):
        # ScaledIdentity
        self.assert_trees_all_close(jnp.ones_like(eigs), eigs)
      else:
        raise NotImplementedError()

  @parameterized.parameters(CONV_SIZES_AND_ESTIMATION_MODES)
  def test_matmul(
      self,
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str,
      data_size: int = 4,
      e: float = 1.0,
  ):
    """Test for linear network if the KF blocks match the full."""
    num_classes = data_point_shapes["labels"][0]
    init_func = models.conv_classifier(
        num_classes=num_classes, layer_channels=LAYER_CHANNELS
    ).init
    model_func = functools.partial(
        models.conv_classifier_loss,
        num_classes=num_classes,
        layer_channels=LAYER_CHANNELS,
    )

    rng_key = jax.random.PRNGKey(seed)
    init_key1, init_key2, data_key, estimator_key = jax.random.split(rng_key, 4)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key1, data)
    func_args = (params, data)
    estimator = kfac_jax.BlockDiagonalCurvature(
        model_func,  # pyrefly: ignore[bad-argument-type]
        index_to_block_ctor={
            (1, 0): kfac_jax.Conv2DTwoKroneckerFactored,
            (3, 2): kfac_jax.Conv2DDiagonal,
            (4,): kfac_jax.ScaledIdentity,
            (6, 5): kfac_jax.ScaleAndShiftDiagonal,
            (8, 7): kfac_jax.DenseTwoKroneckerFactored,
            (10, 9): kfac_jax.DenseFull,
        }
    )

    state = compute_exact_approx_curvature(
        estimator,
        estimator_key,
        func_args,
        data_size,
        curvature_type,
    )

    cached_state = estimator.update_cache(
        state,
        identity_weight=e,
        exact_powers=-1,
        approx_powers=None,
        eigenvalues=True,
        pmap_axis_name=None,
    )

    v = init_func(init_key2, data)
    m_v = estimator.multiply(state, v, e, True, True, None)
    m_inv_v = estimator.multiply_inverse(cached_state, v, e, True, True, None)

    # Check cached and non-cached are the same
    m_inv_v2 = estimator.multiply_inverse(state, v, e, True, False, None)
    self.assert_trees_all_close(m_inv_v, m_inv_v2, atol=5e-6)

    block_vectors = estimator.params_vector_to_blocks_vectors(v)
    results = estimator.params_vector_to_blocks_vectors(m_v)
    results_inv = estimator.params_vector_to_blocks_vectors(m_inv_v)
    block_matrices = estimator.to_diagonal_block_dense_matrix(state)

    for i in range(estimator.num_blocks):
      # In all modules the parameters are in reverse canonical order
      v_i_flat = jnp.concatenate([x.flatten() for x in block_vectors[i][::-1]])
      r_i_flat = jnp.concatenate([x.flatten() for x in results[i][::-1]])
      r2_i_flat = jnp.concatenate([x.flatten() for x in results_inv[i][::-1]])

      # Matrix multiplication
      computed = block_matrices[i] @ v_i_flat + e * v_i_flat
      self.assert_trees_all_close(computed, r_i_flat)

      # Matrix inverse multiplication
      m_i_plus_eye = block_matrices[i] + e * jnp.eye(block_matrices[i].shape[0])
      computed2 = jnp.linalg.solve(m_i_plus_eye, v_i_flat)
      self.assert_trees_all_close(computed2, r2_i_flat, atol=5e-6)

  @parameterized.parameters(CONV_SIZES_AND_ESTIMATION_MODES)
  def test_implicit_factor_products(
      self,
      data_point_shapes: Mapping[str, Shape],
      seed: int,
      curvature_type: str,
      data_size: int = 4,
  ):
    """Tests that the products of the curvature factors are correct."""
    num_classes = data_point_shapes["labels"][0]
    init_func = models.conv_classifier(
        num_classes=num_classes, layer_channels=LAYER_CHANNELS
    ).init
    model_func = functools.partial(
        models.conv_classifier_loss,
        num_classes=num_classes,
        layer_channels=LAYER_CHANNELS,
    )
    rng_key = jax.random.PRNGKey(seed)
    init_key1, init_key2, data_key = jax.random.split(rng_key, 3)

    # Generate data
    data = {}
    for name, shape in data_point_shapes.items():
      data_key, key = jax.random.split(data_key)
      data[name] = jax.random.uniform(key, (data_size, *shape))
      if name == "labels":
        data[name] = jnp.argmax(data[name], axis=-1)

    params = init_func(init_key1, data)
    func_args = (params, data)
    estimator = kfac_jax.ImplicitExactCurvature(model_func)  # pyrefly: ignore[bad-argument-type]

    v = init_func(init_key2, data)
    if curvature_type == "fisher":
      c_factor_v = estimator.multiply_fisher_factor_transpose(func_args, v)
      c_v_1 = estimator.multiply_fisher_factor(func_args, c_factor_v)
      c_v_2 = estimator.multiply_fisher(func_args, v)
    elif curvature_type == "ggn":
      c_factor_v = estimator.multiply_ggn_factor_transpose(func_args, v)
      c_v_1 = estimator.multiply_ggn_factor(func_args, c_factor_v)
      c_v_2 = estimator.multiply_ggn(func_args, v)
    else:
      raise NotImplementedError()

    self.assert_trees_all_close(c_v_1, c_v_2)

  def test_fallback_to_outputs_if_no_losses(self):
    """Tests BlockDiagonalCurvature with fallback_to_outputs_if_no_losses."""
    def model_fn(params, data):
      x, y = data["x"], data["y"]
      logits = x @ params["w"] + params["b"]
      return jnp.mean((logits - y) ** 2)

    rng = jax.random.PRNGKey(0)
    data = {
        "x": jax.random.normal(rng, (4, 3)),
        "y": jax.random.normal(rng, (4, 2)),
    }
    params = {
        "w": jax.random.normal(rng, (3, 2)),
        "b": jnp.zeros((2,)),
    }
    func_args = (params, data)

    # Without fallback, finalize should raise ValueError about no registered
    # losses
    estimator_no_fb = kfac_jax.BlockDiagonalCurvature(
        model_fn,
    )
    with self.assertRaisesRegex(
        ValueError, "No registered losses have been found during tracing."
    ):
      estimator_no_fb.finalize(func_args)

    # With fallback, init/finalize works
    estimator_fb = kfac_jax.BlockDiagonalCurvature(
        model_fn,
        auto_register_kwargs=dict(fallback_to_outputs_if_no_losses=True),
        default_estimation_mode="fisher_empirical_direct",
        layer_tag_to_block_ctor=dict(dense=kfac_jax.NaiveDiagonal),
    )
    state = estimator_fb.init(
        rng=rng,
        func_args=func_args,
        exact_powers_to_cache=None,
        approx_powers_to_cache=None,
    )
    self.assertEqual(estimator_fb.num_blocks, 1)

    # fisher_empirical_direct succeeds
    new_state = estimator_fb.update_curvature_matrix_estimate(
        state=state,
        ema_old=0.9,
        ema_new=0.1,
        identity_weight=1e-3,
        batch_size=4,
        rng=rng,
        func_args=func_args,
        estimation_mode="fisher_empirical_direct",
    )
    self.assertIsNotNone(new_state)

    # fisher_empirical_direct_synced succeeds
    new_state_synced = estimator_fb.update_curvature_matrix_estimate(
        state=state,
        ema_old=0.9,
        ema_new=0.1,
        identity_weight=1e-3,
        batch_size=4,
        rng=rng,
        func_args=func_args,
        estimation_mode="fisher_empirical_direct_synced",
    )
    self.assertIsNotNone(new_state_synced)

    # Modes requiring registered losses should raise ValueError
    loss_dependent_modes = (
        "fisher_gradients",
        "fisher_empirical",
        "fisher_curvature_prop",
        "ggn_curvature_prop",
        "fisher_exact",
        "ggn_exact",
    )
    for mode in loss_dependent_modes:
      with self.assertRaisesRegex(
          ValueError,
          f"Estimation mode '{mode}' requires at least one registered loss tag,"
          " but none were found.",
      ):
        estimator_fb.update_curvature_matrix_estimate(
            state=state,
            ema_old=0.9,
            ema_new=0.1,
            identity_weight=1e-3,
            batch_size=4,
            rng=rng,
            func_args=func_args,
            estimation_mode=mode,
        )

  def test_optimizer_fallback_to_outputs_if_no_losses(self):
    """Tests Optimizer with fallback_to_outputs_if_no_losses."""
    def model_fn(params, data):
      x, y = data["x"], data["y"]
      logits = x @ params["w"] + params["b"]
      return jnp.mean((logits - y) ** 2)

    rng = jax.random.PRNGKey(0)
    data = {
        "x": jax.random.normal(rng, (4, 3)),
        "y": jax.random.normal(rng, (4, 2)),
    }
    params = {
        "w": jax.random.normal(rng, (3, 2)),
        "b": jnp.zeros((2,)),
    }

    opt = kfac_jax.Optimizer(
        value_and_grad_func=jax.value_and_grad(model_fn),
        l2_reg=0.0,
        fallback_to_outputs_if_no_losses=True,
        estimation_mode="fisher_empirical_direct",
        layer_tag_to_block_ctor=dict(dense=kfac_jax.NaiveDiagonal),
        learning_rate_schedule=lambda step: 1e-3,
        momentum_schedule=lambda step: 0.9,
        damping_schedule=lambda step: 1e-3,
        multi_device=False,
        num_burnin_steps=0,
    )
    opt_state = opt.init(params, rng, data)
    step_key, rng = jax.random.split(rng)
    new_params, new_opt_state, stats = opt.step(  # pyrefly: ignore[bad-unpacking]
        params, opt_state, step_key, batch=data
    )
    self.assertIsNotNone(new_params)
    self.assertIsNotNone(new_opt_state)
    self.assertIsNotNone(stats)

  @parameterized.named_parameters(
      dict(
          testcase_name="fisher_empirical_direct",
          estimation_mode="fisher_empirical_direct",
          expect_l2_in_identity_weight=False,
      ),
      dict(
          testcase_name="fisher_empirical_direct_synced",
          estimation_mode="fisher_empirical_direct_synced",
          expect_l2_in_identity_weight=False,
      ),
      dict(
          testcase_name="fisher_empirical",
          estimation_mode="fisher_empirical",
          expect_l2_in_identity_weight=True,
      ),
      dict(
          testcase_name="ggn_curvature_prop",
          estimation_mode="ggn_curvature_prop",
          expect_l2_in_identity_weight=True,
      ),
  )
  def test_optimizer_l2_reg_identity_weight(
      self,
      estimation_mode: str,
      expect_l2_in_identity_weight: bool,
  ):
    """Tests L2 reg is not added to estimator identity_weight for direct modes."""
    l2_reg = 10.0
    precon_damping = 1e-1

    def model_fn(params, data):
      x, y = data["x"], data["y"]
      logits = x @ params["w"] + params["b"]
      kfac_jax.register_squared_error_loss(logits, y, weight=0.5)
      data_loss = 0.5 * jnp.mean(jnp.sum((logits - y) ** 2, axis=-1))
      return data_loss + 0.5 * l2_reg * kfac_jax.utils.squared_norm(params)

    rng = jax.random.PRNGKey(0)
    data = {
        "x": jax.random.normal(jax.random.PRNGKey(1), (4, 3)),
        "y": jax.random.normal(jax.random.PRNGKey(2), (4, 2)),
    }
    params = {
        "w": jax.random.normal(jax.random.PRNGKey(3), (3, 2)),
        "b": jax.random.normal(jax.random.PRNGKey(4), (2,)),
    }

    opt = kfac_jax.Optimizer(
        value_and_grad_func=jax.value_and_grad(model_fn),
        l2_reg=l2_reg,
        estimation_mode=estimation_mode,
        layer_tag_to_block_ctor=dict(dense=kfac_jax.NaiveFull),
        inverse_update_period=2,
        learning_rate_schedule=lambda step: 1.0,
        momentum_schedule=lambda step: 0.0,
        damping_schedule=lambda step: precon_damping,
        multi_device=False,
        debug=True,
        num_burnin_steps=0,
    )
    opt_state = opt.init(params, rng, data)

    expected_identity_weight = (
        l2_reg + precon_damping
        if expect_l2_in_identity_weight
        else precon_damping
    )

    recorded_weights: dict[str, list[float]] = {
        "update_curvature_matrix_estimate": [],
        "update_cache": [],
        "multiply_matpower": [],
    }
    estimator_cls = type(opt._estimator)  # pylint: disable=protected-access

    def _make_recorder(method_name: str):
      orig_fn = getattr(estimator_cls, method_name)

      def _wrapped(self_est, *args, **kwargs):
        recorded_weights[method_name].append(float(kwargs["identity_weight"]))
        return orig_fn(self_est, *args, **kwargs)

      return _wrapped

    step_key = jax.random.PRNGKey(5)
    with (
        mock.patch.object(
            estimator_cls,
            "update_curvature_matrix_estimate",
            autospec=True,
            side_effect=_make_recorder("update_curvature_matrix_estimate"),
        ),
        mock.patch.object(
            estimator_cls,
            "update_cache",
            autospec=True,
            side_effect=_make_recorder("update_cache"),
        ),
        mock.patch.object(
            estimator_cls,
            "multiply_matpower",
            autospec=True,
            side_effect=_make_recorder("multiply_matpower"),
        ),
    ):
      new_params, new_opt_state, _ = opt.step(  # pyrefly: ignore[bad-unpacking]
          params, opt_state, step_key, batch=data
      )

    for method_name, weights in recorded_weights.items():
      self.assertNotEmpty(weights, msg=f"{method_name} was not called")
      for weight in weights:
        np.testing.assert_allclose(
            weight,
            expected_identity_weight,
            rtol=1e-6,
            err_msg=f"Wrong identity_weight in {method_name}",
        )

    # Numerically verify the cached inverse preconditioning step for direct
    # modes using Sherman-Morrison: (g g^T + w I)^-1 g = g / (||g||^2 + w).
    grads = jax.grad(model_fn)(params, data)
    if not expect_l2_in_identity_weight:
      grad_sq_norm = kfac_jax.utils.squared_norm(grads)
      expected_precon_grads = kfac_jax.utils.scalar_div(
          grads, grad_sq_norm + expected_identity_weight
      )
      expected_new_params = jax.tree_util.tree_map(
          jnp.subtract, params, expected_precon_grads
      )
      self.assert_trees_all_close(
          new_params, expected_new_params, rtol=1e-4, atol=1e-4
      )

    # Verify approximate quadratic model omits L2 reg R for direct modes and
    # includes it otherwise, while exact quadratic model always includes R.
    _, d_approx, r_approx, _ = opt._compute_approx_quad_model(  # pylint: disable=protected-access
        new_opt_state, [grads], grads
    )
    if expect_l2_in_identity_weight:
      np.testing.assert_allclose(r_approx, d_approx, rtol=1e-6)
    else:
      np.testing.assert_allclose(r_approx, np.zeros_like(d_approx), atol=1e-7)

    _, d_exact, r_exact, _ = opt._compute_exact_quad_model(  # pylint: disable=protected-access
        [grads], grads, (params, data), state=new_opt_state
    )
    np.testing.assert_allclose(r_exact, d_exact, rtol=1e-6)

  def test_accounts_for_unregistered_loss_terms(self):
    """Tests accounts_for_unregistered_loss_terms on BlockDiagonalCurvature."""
    def model_fn(params, data):
      x, y = data["x"], data["y"]
      logits = x @ params["w"] + params["b"]
      kfac_jax.register_squared_error_loss(logits, y, weight=0.5)
      return 0.5 * jnp.mean(jnp.sum((logits - y) ** 2, axis=-1))

    est_direct = kfac_jax.BlockDiagonalCurvature(
        model_fn, default_estimation_mode="fisher_empirical_direct"
    )
    self.assertTrue(est_direct.accounts_for_unregistered_loss_terms())
    self.assertTrue(
        est_direct.accounts_for_unregistered_loss_terms(
            "fisher_empirical_direct_synced"
        )
    )
    for mode in (
        "fisher_gradients",
        "fisher_empirical",
        "fisher_exact",
        "fisher_curvature_prop",
        "ggn_exact",
        "ggn_curvature_prop",
    ):
      self.assertFalse(est_direct.accounts_for_unregistered_loss_terms(mode))

    with self.assertRaisesRegex(ValueError, "Unsupported estimation mode"):
      est_direct.accounts_for_unregistered_loss_terms("invalid_mode")



if __name__ == "__main__":
  absltest.main()
