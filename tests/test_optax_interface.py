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
"""Module for testing the optax interface to K-FAC."""
import functools
from typing import Callable, Mapping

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

NON_LINEAR_MODELS_AND_CURVATURE_TYPE = (
    estimator_test_utils.NON_LINEAR_MODELS_AND_CURVATURE_TYPE
    )

compute_exact_approx_curvature = (
    estimator_test_utils.compute_exact_approx_curvature
    )


@functools.partial(jax.jit, static_argnums=(0,))
def compute_exact_approx_curvature_precon(
    preconditioner: kfac_jax.OptaxPreconditioner,
    rng: PRNGKey,
    func_args: kfac_jax.optimizer.FuncArgsVariants,
) -> kfac_jax.OptaxPreconditionState:
  """Computes the full Fisher matrix approximation for the estimator."""
  return preconditioner.maybe_update_estimator_curvature(
      state=preconditioner.init(func_args=func_args, rng=rng),
      func_args=func_args,
      rng=rng,
      decay_old_ema=True,
      sync=True,
  )


class TestOptaxPreconditioner(parameterized.TestCase):
  """Testing the optax interface to K-FAC."""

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
    optax_estimator = kfac_jax.OptaxPreconditioner(
        model_func,
        damping=0.0,
        curvature_ema=0.0,
        layer_tag_to_block_ctor=dict(
            dense=kfac_jax.DenseFull,
            conv2d=kfac_jax.Conv2DFull,
            scale_and_shift=kfac_jax.ScaleAndShiftFull,
        ),
        pmap_axis_name="i",
        estimation_mode=f"{curvature_type}_exact",
    )

    precondition_state = compute_exact_approx_curvature_precon(
        preconditioner=optax_estimator,
        rng=estimator_key,
        func_args=func_args,
    )

    block_estimator = optax_estimator.estimator
    blocks = block_estimator.to_diagonal_block_dense_matrix(
        precondition_state.estimator_state
        )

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
  def test_l2_reg_identity_weight(
      self,
      estimation_mode: str,
      expect_l2_in_identity_weight: bool,
  ):
    """Tests L2 reg exclusion from OptaxPreconditioner identity_weight."""
    l2_reg = 10.0
    damping = 1e-1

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
    func_args = (params, data)

    precon = kfac_jax.OptaxPreconditioner(
        value_func=model_fn,
        l2_reg=l2_reg,
        damping=damping,
        estimation_mode=estimation_mode,
        layer_tag_to_block_ctor=dict(dense=kfac_jax.NaiveFull),
        inverse_update_period=2,
        pmap_axis_name=None,  # pyrefly: ignore[bad-argument-type]
    )
    state = precon.init(func_args=func_args, rng=rng)

    expected_identity_weight = (
        l2_reg + damping if expect_l2_in_identity_weight else damping
    )
    np.testing.assert_allclose(
        precon.get_identity_weight(state), expected_identity_weight, rtol=1e-6
    )

    # Also check with a damping_schedule instead of fixed damping.
    precon_sched = kfac_jax.OptaxPreconditioner(
        value_func=model_fn,
        l2_reg=l2_reg,
        damping_schedule=lambda step: damping,
        estimation_mode=estimation_mode,
        layer_tag_to_block_ctor=dict(dense=kfac_jax.NaiveFull),
        pmap_axis_name=None,  # pyrefly: ignore[bad-argument-type]
    )
    state_sched = precon_sched.init(func_args=func_args, rng=rng)
    np.testing.assert_allclose(
        precon_sched.get_identity_weight(state_sched),
        expected_identity_weight,
        rtol=1e-6,
    )

    state = precon.maybe_update(state=state, func_args=func_args, rng=rng)
    grads = jax.grad(model_fn)(params, data)
    precon_grads = precon.apply(grads, state)

    if not expect_l2_in_identity_weight:
      expected_precon = kfac_jax.utils.scalar_div(
          grads, kfac_jax.utils.squared_norm(grads) + expected_identity_weight
      )
      self.assert_trees_all_close(
          precon_grads, expected_precon, rtol=1e-4, atol=1e-4
      )


if __name__ == "__main__":
  absltest.main()
