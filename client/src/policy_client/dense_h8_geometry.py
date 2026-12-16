"""Exact EEF request geometry without an LP for invertible six-joint arms.

The projected joint box is unchanged. For a full-rank 6x6 Jacobian, the
equality has one solution, so the minimum box scale is its infinity norm.
Rank-deficient requests retain the original coupled linear program, including
its explicit infeasibility errors. No request or cost is clipped or approximated.
"""
from __future__ import annotations

import numpy as np

from policy_client._dense_h8_protocol import (
    array,
    eef_axis_limits,
    eef_requirement as linear_program_requirement,
    number,
)


def exact_eef_requirement(eef_delta, jacobians, delta_limits):
    jac = np.asarray(jacobians, np.float64)
    extents = eef_axis_limits(jac, delta_limits)
    delta = np.asarray(eef_delta, np.float64)
    if delta.shape == (2, 6):
        delta = np.broadcast_to(delta, (len(jac), 2, 6))
    delta = array(delta, (len(jac), 2, 6), 'human_eef_delta', dtype=np.float64)
    if not np.any(delta):
        return 0.
    if np.any((extents == 0) & (delta != 0)):
        raise ValueError('EEF request has a direction outside the projected joint-motion range')
    limits = np.asarray(delta_limits, np.float64)[[0,1,2,3,4,5,7,8,9,10,11,12]].reshape(2,6)
    scale = np.where(extents > 0, extents, 1.)
    matrices = (jac*limits[None,:,None,:]/scale[...,None]).reshape(-1,6,6)
    requests = (delta/scale).reshape(-1,6)
    # A zero-request arm has the exact feasible solution zero even at a
    # singular pose, so it imposes no additional minimum box scale.
    active = np.any(requests != 0, axis=1)
    matrices, requests = matrices[active], requests[active]
    if np.any(np.linalg.matrix_rank(matrices) < 6):
        return linear_program_requirement(delta, jac, delta_limits)
    solution = np.linalg.solve(matrices, requests[...,None])[...,0]
    return number(np.abs(solution).max(), 'alpha_required', minimum=0)
