"""CPU-only live-row VR feedback and projected EEF geometry. No robot is started.

Peak alpha_required/trust_valid fields are geometry telemetry only. The learner
uses per-step requests for cost returns, never peak-envelope supervision.
Alpha is advisory. Raw human requests are retained; the explicit physical joint budget bounds acknowledged commands separately.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

WIRE_PROTOCOL = 'dense_h8_assistance_wire_v11'
HUMAN_EXECUTION = 'raw_human_request_independent_budgets_chunk_handback_alpha_advisory_v4'
ACTOR_FILTER = 'causal_edit_delta_ema_v1'
HANDBACK = 'last_acknowledged_vr_delta_linear_to_zero_over_8_control_steps_per_arm_v1'
TRUST_SEMANTICS = 'minimum_alpha_from_live_eef_zonotope_h8_max_v1'
COST_SEMANTICS = 'raw_joint_request_over_frozen_stage_max_per_three_demo_steps_v1'
FEEDBACK_FORMAT = 'expo_dense_h8_feedback_v9'
PROPOSAL_FORMAT = 'expo_dense_h8_proposal_v6'
END_FORMAT = 'expo_dense_h8_episode_end_v1'
CENSORED_FORMAT = 'expo_dense_h8_censored_v9'
PATH = '/dense-h8'
HORIZON, ACTION_DIM = 8, 14


def array(value, shape, name, *, dtype=np.float32, finite=True):
    a = np.asarray(value)
    if a.shape != shape or (finite and not np.isfinite(a).all()):
        raise ValueError(f'{name}: expected finite shape {shape}, got {a.shape}')
    return a.astype(dtype, copy=False)


def number(value, name, *, minimum=None, maximum=None):
    if isinstance(value, (str,bytes,bool,np.bool_)) or np.asarray(value).ndim:
        raise ValueError(f'{name}: scalar number required')
    x = float(value)
    if not math.isfinite(x) or minimum is not None and x < minimum or maximum is not None and x > maximum:
        raise ValueError(f'{name}: invalid value {value!r}')
    return x


def text_field(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name}: nonempty string required')
    return value


def source_step(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0 or value % 8:
        raise ValueError('source_step must be an actual nonnegative H8 block boundary')
    return int(value)


def actor_delta_ema(raw, seed, beta):
    """Causal EMA in normalized joint-delta coordinates, independent of base/VR."""
    raw=array(raw,(8,14),'actor_delta_raw_normalized')
    previous=array(seed,(14,),'actor_ema_seed').copy()
    beta=number(beta,'actor_delta_ema_beta',minimum=0,maximum=1)
    if beta==0: raise ValueError('actor_delta_ema_beta must be positive; one disables filtering')
    if np.any(raw[:,[6,13]]!=0) or np.any(previous[[6,13]]!=0):
        raise ValueError('locked grippers must have zero actor delta and EMA state')
    result=np.empty_like(raw)
    for row in range(8):
        previous=beta*raw[row]+(1-beta)*previous
        result[row]=previous
    return result


def validate_actor_ema(proposal):
    """Verify raw edit, smoothed edit and actual policy under one declared filter."""
    if proposal['actor_delta_filter'] != ACTOR_FILTER:
        raise ValueError('explicit causal actor delta EMA contract required')
    limit=number(proposal['actor_edit_limit'],'actor_edit_limit',minimum=0)
    if not limit: raise ValueError('positive actor edit limit required')
    raw=array(proposal['actor_delta_raw_normalized'],(8,14),'actor_delta_raw_normalized')
    seed=array(proposal['actor_ema_seed'],(14,),'actor_ema_seed')
    if np.any(np.abs(raw)>limit+1e-7) or np.any(np.abs(seed)>limit+1e-7):
        raise ValueError('actor edit / EMA seed exceeds its declared edit limit')
    filtered=array(proposal['actor_delta_filtered_normalized'],(8,14),'actor_delta_filtered_normalized')
    expected=actor_delta_ema(raw,seed,proposal['actor_delta_ema_beta'])
    base=array(proposal['base_normalized'],(8,14),'base_normalized')
    policy=array(proposal['policy_normalized'],(8,14),'policy_normalized')
    if not np.allclose(filtered,expected,atol=1e-7,rtol=1e-6):
        raise ValueError('actor filtered delta differs from causal EMA')
    if not np.allclose(policy,base+filtered,atol=1e-7,rtol=1e-6):
        raise ValueError('policy must equal base plus filtered actor delta')
    physical_base=array(proposal['base_actions'],(8,14),'base_actions')
    physical_policy=array(proposal['policy_actions'],(8,14),'policy_actions')
    limits=array(proposal['human_delta_limits'],(14,),'human_delta_limits')
    if not np.allclose(physical_policy,physical_base+filtered*(limits/limit),atol=1e-5,rtol=1e-6):
        raise ValueError('physical policy differs from the normalized filtered edit')
    return proposal


def validate_actor_ema_seed(seed, previous, identity, start):
    """Only a closed previous actor H8 may seed the next H8 of the same clock."""
    seed=array(seed,(14,),'actor_ema_seed')
    if start==0:
        if previous is not None or np.any(seed!=0):
            raise ValueError('a fresh source clock requires a zero actor EMA seed')
    else:
        if previous is None or previous['source_step']+8!=start:
            raise ValueError('actor EMA seed requires the preceding acknowledged H8')
        if any(previous[k]!=identity[k] for k in ('original_uuid','episode_id','clock_id')):
            raise ValueError('actor EMA seed cannot cross source clocks or originals')
        expected=previous['actor_delta_filtered_normalized'][-1]
        if not np.array_equal(seed,expected):
            raise ValueError('actor EMA seed differs from the preceding actor tail')
    return seed


def apply_human_correction(policy, raw_delta):
    """Unbounded requested human target; actual execution uses the separate joint budget."""
    p = np.asarray(policy, np.float32)
    if p.ndim != 2 or p.shape[1] != ACTION_DIM:
        raise ValueError('policy_actions must contain physical command rows')
    p = array(p, p.shape, 'policy_actions')
    u = array(raw_delta, p.shape, 'human_delta_raw')
    result = p + u
    if not np.isfinite(result).all():
        raise FloatingPointError('nonfinite physical mixed H8')
    return result


def joint_requirement(raw_delta, delta_limits):
    """Minimum scalar fraction of the fixed full-scale delta box for this H8.

    Limits are physical-command differences mapped from the actor's normalized
    edit_limit. Zero limits identify locked dimensions, excluded from alpha.
    Preserve values above one. This box is a normalization/display reference,
    not a human execution bound; physical robot limits are checked separately.
    """
    raw = np.asarray(raw_delta)
    if raw.ndim != 2 or raw.shape[1] != ACTION_DIM or not 0 <= len(raw) <= HORIZON:
        raise ValueError('human_delta_raw must contain zero to eight command rows')
    raw = array(raw, raw.shape, 'human_delta_raw')
    limits = array(delta_limits, (ACTION_DIM,), 'human_delta_limits')
    editable=np.ones(ACTION_DIM,bool);editable[[6,13]]=False
    if np.any(limits[editable] <= 0) or np.any(limits[[6,13]] != 0):
        raise ValueError('positive editable delta limits and zero locked gripper limits required')
    active = limits > 0
    return float(np.max(np.abs(raw[:,active])/limits[active])) if len(raw) else 0.


def eef_axis_limits(jacobians, delta_limits):
    """Axis extents of the joint box projected through each local spatial Jacobian.

    These are display extents, not six independently attainable limits. The full
    coupled projected set is used by eef_requirement below.
    """
    jac = np.asarray(jacobians)
    if jac.ndim != 4 or jac.shape[1:] != (2,6,6) or not 0 <= len(jac) <= HORIZON:
        raise ValueError('eef_jacobians must contain zero to eight dual-arm rows')
    jac = array(jac,jac.shape,'eef_jacobians',dtype=np.float64)
    joint_requirement(np.zeros((8,14),np.float32),delta_limits)
    limits=np.asarray(delta_limits,np.float64)[[0,1,2,3,4,5,7,8,9,10,11,12]].reshape(2,6)
    return np.sum(np.abs(jac)*limits[None,:,None,:],axis=-1)


def _linear_program_eef_requirement(eef_delta, jacobians, delta_limits):
    """Minimum alpha placing the original EEF request inside J(q)*joint_box.

    xyz is in metres; the spatial rotation vector is in radians, both in the
    configured EEF reference frame. This is explicitly a local linearization.
    One coupled linear program covers the supplied rows and both arms, including
    singular but reachable directions. Unreachable directions raise explicitly.
    """
    from scipy.optimize import linprog
    jac=np.asarray(jacobians,np.float64)
    extents=eef_axis_limits(jac,delta_limits)
    delta=np.asarray(eef_delta,np.float64)
    # A fixed request can be projected across poses for numerical analysis.
    # Wire feedback always supplies the distinct factual request of every row.
    if delta.shape == (2,6): delta=np.broadcast_to(delta,(len(jac),2,6))
    delta=array(delta,(len(jac),2,6),'human_eef_delta',dtype=np.float64)
    if not np.any(delta): return 0.
    limits=np.asarray(delta_limits,np.float64)[[0,1,2,3,4,5,7,8,9,10,11,12]].reshape(2,6)
    request=delta
    if np.any((extents==0)&(request!=0)):
        raise ValueError('EEF request has a direction outside the projected joint-motion range')
    scale=np.where(extents>0,extents,1.)
    matrices=jac*limits[None,:,None,:]/scale[...,None]
    count=len(jac)*2*6
    equality=np.zeros((count,count+1))
    for index,matrix in enumerate(matrices.reshape(-1,6,6)):
        equality[index*6:(index+1)*6,index*6:(index+1)*6]=matrix
    inequalities=np.concatenate((np.eye(count),-np.eye(count)))
    inequalities=np.column_stack((inequalities,-np.ones(2*count)))
    objective=np.zeros(count+1);objective[-1]=1.
    solution=linprog(objective,A_ub=inequalities,b_ub=np.zeros(2*count),
        A_eq=equality,b_eq=(request/scale).reshape(-1),
        bounds=[(None,None)]*count+[(0,None)],method='highs')
    if not solution.success:
        raise ValueError('Projected EEF trust calculation failed: '+solution.message)
    return number(solution.x[-1],'alpha_required',minimum=0)


def eef_requirement(eef_delta, jacobians, delta_limits):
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
        return _linear_program_eef_requirement(delta, jac, delta_limits)
    solution = np.linalg.solve(matrices, requests[...,None])[...,0]
    return number(np.abs(solution).max(), 'alpha_required', minimum=0)


ARM_INDICES = np.array([0,1,2,3,4,5,7,8,9,10,11,12], np.int64)

def apply_correction_budget(base, actor, human_delta_raw, actor_limit_rad, vr_limit_rad):
    """Independent physical arm budgets; preserve raw requests and both applied deltas."""
    base, actor, human = [np.asarray(v, np.float32) for v in (base, actor, human_delta_raw)]
    if (base.ndim not in (1, 2) or base.shape[-1] != 14
            or any(v.shape != base.shape or not np.isfinite(v).all() for v in (actor, human))
            or not np.isfinite(base).all()
            or any(not np.isfinite(v) or v <= 0 for v in (actor_limit_rad, vr_limit_rad))):
        raise ValueError('finite matching14D commands and two positive independent budgets required')

    def bounded(anchor, requested, limit):
        result = requested.copy()
        center = anchor[..., ARM_INDICES].astype(np.float64)
        value = np.clip(requested[..., ARM_INDICES].astype(np.float64),
                        center-limit, center+limit).astype(np.float32)
        outside = np.abs(value.astype(np.float64)-center) > limit
        value[outside] = np.nextafter(value[outside], anchor[..., ARM_INDICES][outside])
        result[..., ARM_INDICES] = value
        return result

    actor_applied = bounded(base, actor, actor_limit_rad)
    requested = actor + human
    applied = bounded(actor_applied, actor_applied + human, vr_limit_rad)
    return dict(applied_actions=applied, actor_applied_actions=actor_applied,
                actor_delta_applied=actor_applied-base,
                human_delta_applied=applied-actor_applied,
                correction_limit_delta=applied-requested,
                requested_correction=requested-base, applied_correction=applied-base,
                correction_limit_active=bool(np.any(applied != requested)))


class ChunkHandback:
    """Preview a per-arm fade; only acknowledged publications advance state."""
    def __init__(self):
        self.delta = np.zeros(14, np.float32)
        self.active = np.zeros(2, bool)
        self.remaining = np.zeros(2, np.int64)

    def preview(self, active):
        active = np.asarray(active, bool)
        if active.shape != (2,):
            raise ValueError('one grip state per physical arm required')
        delta = np.zeros(14, np.float32)
        remaining = np.zeros(2, np.int64)
        for arm in range(2):
            if active[arm]:
                continue
            denominator = HORIZON if self.active[arm] else int(self.remaining[arm])
            if denominator:
                remaining[arm] = denominator - 1
                joints = slice(arm*7, arm*7+7)
                delta[joints] = self.delta[joints] * (remaining[arm] / denominator)
        return delta, remaining

    def acknowledge(self, active, human_delta, handback_delta, remaining):
        self.active = np.asarray(active, bool).copy()
        self.delta = np.asarray(human_delta + handback_delta, np.float32).copy()
        self.remaining = np.asarray(remaining, np.int64).copy()


def physical_delta_limits(q01, q99, edit_limit):
    """Map the normalized maximum to physical differences using the same slope."""
    lo = array(q01, (ACTION_DIM,), 'action_q01')
    hi = array(q99, (ACTION_DIM,), 'action_q99')
    limit = number(edit_limit, 'edit_limit', minimum=0)
    if not limit or np.any(hi < lo):
        raise ValueError('positive edit limit and ordered action quantiles required')
    result = np.asarray((hi-lo+1e-6)*(.5*limit),np.float32)
    result[[6,13]]=0
    return result


def validate_feedback(message, proposal, *, physical_action_tolerance, allow_partial=False):
    """Validate facts against the immutable server proposal, before any credit."""
    required = {'format', 'proposal_id', 'original_uuid', 'episode_id', 'clock_id', 'source_step',
                'human_delta_raw', 'preferred_actions', 'applied_gain', 'applied_actions',
                'executed_actions', 'source_steps', 'capture_time', 'preference_probability',
                'preference_weight', 'preference_valid', 'human_active',
                'alpha_required', 'alpha_required_rows', 'trust_valid', 'human_eef_delta', 'eef_jacobians', 'correction_limit_delta',
                'eef_reference_frame', 'kinematics_sha256', 'actor_delta_applied', 'human_delta_applied', 'handback_delta_applied',
                'handback_steps_remaining', 'human_active_arms'}
    partial=message['format']==CENSORED_FORMAT
    if partial: required=required|{'reason'}
    if set(message) != required or message['format'] not in (FEEDBACK_FORMAT,CENSORED_FORMAT) or partial and not allow_partial:
        raise ValueError(f'dense H8 feedback fields/format differ: missing={required-set(message)}, extra={set(message)-required}')
    if partial: text_field(message['reason'],'reason')
    if proposal['format'] != PROPOSAL_FORMAT:
        raise ValueError('feedback requires an immutable dense H8 proposal')
    if proposal['human_execution'] != HUMAN_EXECUTION:
        raise ValueError('full raw human correction with advisory-only alpha required')
    validate_actor_ema(proposal)
    result = dict(message)
    for key in ('proposal_id', 'original_uuid', 'episode_id', 'clock_id'):
        text_field(message[key], key)
        if message[key] != proposal[key]:
            raise ValueError(f'feedback {key} differs from proposal')
    start = source_step(message['source_step'])
    if start != proposal['source_step']:
        raise ValueError('feedback source step differs from proposal')
    count=len(message['executed_actions']) if partial else 8
    if partial and not 0<=count<8: raise ValueError('censored acknowledgement must contain fewer than eight real commands')
    steps = np.asarray(message['source_steps'])
    if steps.shape != (count+1,) or steps.dtype.kind not in 'iu' or not np.array_equal(steps, np.arange(start, start+count+1)):
        raise ValueError('feedback requires exactly one source endpoint more than its actual command count')
    times = array(message['capture_time'], (count+1,), 'capture_time', dtype=np.float64)
    if not np.all(np.diff(times) > 0) or times[0] != proposal['capture_time']:
        raise ValueError('actual source times must advance from the selected observation')
    tolerance = number(physical_action_tolerance, 'physical_action_tolerance', minimum=0)
    p = array(proposal['policy_actions'], (8, 14), 'policy_actions')
    u = array(message['human_delta_raw'], (count, 14), 'human_delta_raw')
    preferred = array(message['preferred_actions'], (count, 14), 'preferred_actions')
    gain = array(message['applied_gain'], (count,), 'applied_gain')
    if np.any(gain != 1):
        raise ValueError('applied_gain must be one: alpha is advisory and must not scale human corrections')
    applied = array(message['applied_actions'], (count, 14), 'applied_actions')
    executed = array(message['executed_actions'], (count, 14), 'executed_actions')
    actor_limit = number(proposal['actor_correction_limit_rad'], 'actor_correction_limit_rad', minimum=0)
    vr_limit = number(proposal['vr_correction_limit_rad'], 'vr_correction_limit_rad', minimum=0)
    if actor_limit != .02 or vr_limit <= 0:
        raise ValueError('actor must retain .02rad and VR must declare its own positive budget')
    base = array(proposal['base_actions'], (8,14), 'base_actions')
    budget = apply_correction_budget(base[:count], p[:count], u, actor_limit, vr_limit)
    budget_delta = array(message['correction_limit_delta'], (count,14), 'correction_limit_delta')
    actor_applied_delta = array(message['actor_delta_applied'], (count,14), 'actor_delta_applied')
    human_applied_delta = array(message['human_delta_applied'], (count,14), 'human_delta_applied')
    for field, value in (('correction_limit_delta', budget_delta),
                         ('actor_delta_applied', actor_applied_delta),
                         ('human_delta_applied', human_applied_delta)):
        if not np.allclose(value,budget[field],atol=tolerance,rtol=0):
            raise ValueError('independent correction component differs: '+field)
    handback = array(message['handback_delta_applied'], (count,14), 'handback_delta_applied')
    active_arms = np.asarray(message['human_active_arms'])
    remaining = np.asarray(message['handback_steps_remaining'])
    if active_arms.shape != (count,2) or active_arms.dtype != np.bool_:
        raise ValueError('explicit per-arm grip state required')
    if remaining.shape != (count,2) or remaining.dtype.kind not in 'iu' or np.any((remaining<0)|(remaining>=HORIZON)):
        raise ValueError('handback must finish within one eight-step chunk')
    for arm in range(2):
        joints=slice(arm*7,arm*7+7)
        if np.any(handback[active_arms[:,arm],joints]!=0) or np.any(remaining[active_arms[:,arm],arm]!=0):
            raise ValueError('active grips cannot contain automatic handback')
        if np.any(handback[remaining[:,arm]==0,joints]!=0) or np.any(u[~active_arms[:,arm],joints]!=0):
            raise ValueError('inactive grip / completed handback must have zero respective correction')
    expected_applied=budget['applied_actions']+handback
    result.update(handback_delta_applied=handback,handback_steps_remaining=remaining,human_active_arms=active_arms)
    actor_applied = budget['actor_applied_actions']
    if np.any(np.abs(actor_applied[:,ARM_INDICES].astype(np.float64)-base[:count,ARM_INDICES].astype(np.float64)) > actor_limit):
        raise ValueError('actor correction exceeds its independent .02rad budget')
    if np.any(np.abs(executed[:,ARM_INDICES].astype(np.float64)-actor_applied[:,ARM_INDICES].astype(np.float64)) > vr_limit):
        raise ValueError('VR / handback correction exceeds its declared independent budget')
    for name, a, b in [('preferred target', preferred, p[:count]+u),
                       ('applied plan', applied, expected_applied),
                       ('acknowledged execution', executed, applied[:count])]:
        if not np.allclose(a, b, atol=tolerance, rtol=0):
            raise ValueError(f'{name} differs from the factual H8 command relation')
    for key in ('human_active',):
        a = np.asarray(message[key])
        if a.shape != (count,) or a.dtype != np.bool_:
            raise ValueError(f'{key}: one explicit boolean per actual command required')
        result[key] = a
    if not np.array_equal(result['human_active'],active_arms.any(axis=1)):
        raise ValueError('human_active must match actual per-arm grips, excluding handback')
    required_alpha = number(message['alpha_required'], 'alpha_required', minimum=0)
    text_field(message['eef_reference_frame'],'eef_reference_frame')
    text_field(message['kinematics_sha256'],'kinematics_sha256')
    eef_delta=array(message['human_eef_delta'],(count,2,6),'human_eef_delta')
    inactive=~result['human_active']
    if np.any(eef_delta[inactive]!=0) or np.any(u[inactive]!=0):
        raise ValueError('inactive live VR rows must not contain a human correction')
    jacobians=array(message['eef_jacobians'],(count,2,6,6),'eef_jacobians')
    rows=array(message['alpha_required_rows'],(count,),'alpha_required_rows',dtype=np.float64)
    if np.any(rows<0): raise ValueError('alpha_required_rows must be nonnegative')
    expected_rows=np.asarray([eef_requirement(eef_delta[i:i+1],jacobians[i:i+1],proposal['human_delta_limits'])
                              for i in range(count)])
    if not np.allclose(rows,expected_rows,rtol=1e-6,atol=1e-7):
        raise ValueError('alpha_required_rows differ from the actual per-step EEF requests')
    expected_alpha = float(np.max(expected_rows)) if count else 0.
    if not np.isclose(required_alpha,expected_alpha,rtol=1e-6,atol=1e-7):
        raise ValueError('alpha_required differs from the original EEF request / projected joint limits')
    joint_ratio=joint_requirement(u,proposal['human_delta_limits'])
    if not isinstance(message['trust_valid'], (bool, np.bool_)):
        raise ValueError('trust_valid must be an explicit boolean')
    if message['trust_valid'] and (partial or not result['human_active'].any() or not 0 < required_alpha <= 1 or joint_ratio>1):
        raise ValueError('peak geometry audit requires an authorized complete H8 inside the reference box')
    result.update(alpha_required=required_alpha, trust_valid=bool(message['trust_valid']),
                  alpha_required_rows=rows,human_eef_delta=eef_delta,eef_jacobians=jacobians)
    if not isinstance(message['preference_valid'], (bool, np.bool_)):
        raise ValueError('preference_valid must be explicit boolean')
    probability = number(message['preference_probability'], 'preference_probability', minimum=0, maximum=1)
    weight = number(message['preference_weight'], 'preference_weight', minimum=0)
    if np.array_equal(preferred, p[:count]) and probability != .5:
        raise ValueError('identical H8 plans cannot have a strict preference')
    result.update(human_delta_raw=u, correction_limit_delta=budget_delta, actor_delta_applied=actor_applied_delta, human_delta_applied=human_applied_delta, preferred_actions=preferred, applied_gain=gain,
                  applied_actions=applied, executed_actions=executed, source_steps=steps.astype(np.int64),
                  capture_time=times, preference_probability=probability,
                  preference_weight=weight, source_step=start)
    return result


def validate_end(message):
    if set(message) != {'format', 'original_uuid', 'episode_id', 'clock_id', 'terminal_source_step', 'outcome', 'reason'} or message['format'] != END_FORMAT:
        raise ValueError('explicit dense H8 episode-end contract required')
    text_field(message['original_uuid'], 'original_uuid')
    text_field(message['episode_id'], 'episode_id')
    text_field(message['clock_id'], 'clock_id')
    endpoint = message['terminal_source_step']
    if isinstance(endpoint, (bool, np.bool_)) or not isinstance(endpoint, (int, np.integer)) or endpoint < 0:
        raise ValueError('terminal_source_step must be the actually observed endpoint')
    text_field(message['reason'], 'reason')
    if message['outcome'] not in ('success', 'failure', 'unknown'):
        raise ValueError('task outcome must be success/failure/unknown')
    return dict(message)


def content_hash(values):
    """Stable typed-array identity for duplicate acknowledgement detection."""
    h = hashlib.sha256()
    for key in sorted(values):
        h.update(key.encode())
        value = values[key]
        if isinstance(value, np.ndarray):
            a = np.ascontiguousarray(value)
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        else:
            if isinstance(value, np.generic): value = value.item()
            h.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
    return h.hexdigest()


def load_npz(path):
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k].item() if data[k].ndim == 0 else data[k] for k in data.files}
