"""Causal H-step RTC stitching and feedback, NumPy/stdlib only.

Vendored unchanged into EVA's policy_client package by prepare_robot_online.py.
Inference is launched on source control ticks, never wall-clock scheduling.
A response owns [request_step+delay, ...); late responses are discarded.
"""
from collections import Counter, deque
import copy
import threading
import uuid

import numpy as np


class ResidualExecution:
    def __init__(self, horizon=8, delay=5, history_stride=5, max_interval_s=.25, action_dim=14):
        if not 0 < delay < horizon or history_stride < 1:
            raise ValueError('RTC requires 0 < delay < H and causal history')
        self.h, self.delay, self.stride = horizon, delay, history_stride
        self.max_interval, self.dim = max_interval_s, action_dim
        self.lock = threading.RLock()
        self.metrics = Counter()
        self.reset()

    def reset(self, *, new_episode=True):
        with self.lock:
            if new_episode or not hasattr(self, 'episode_id'):
                self.episode_id = uuid.uuid4().hex
                self.episode_start = None
                self.takeovers = 0
            if not hasattr(self, 'clock_id'):self.clock_id = uuid.uuid4().hex
            self.step = 0
            self.plan = {}
            self.frames = deque(maxlen=max(32, self.stride+2))
            self.windows = {}
            self.requests = deque()
            self.last_observation = None
            self.pending_action = None
            self.frozen = False
            self.generation = uuid.uuid4().hex

    def seed(self, actions):
        actions = np.asarray(actions, np.float32)
        if actions.ndim == 1:
            actions = np.repeat(actions[None], 50, axis=0)
        if actions.ndim != 2 or actions.shape[1] != self.dim or not np.isfinite(actions).all():
            raise ValueError('finite joint-space seed chunk required')
        with self.lock:
            self.plan = {self.step+i: row.copy() for i,row in enumerate(actions)}

    def _frame(self, observation, capture_time):
        if not np.isfinite(capture_time):
            raise ValueError('actual source timestamp required')
        previous = self.last_observation
        if previous is not None:
            dt = capture_time-previous['capture_time']
            if dt <= 0 or dt > self.max_interval:
                self.metrics['source_time_errors'] += 1
                kind = 'duplicate' if dt == 0 else ('backward' if dt < 0 else 'gapped')
                raise ValueError(f'duplicate/backward/gapped source timestamp; stop this segment: '
                                 f'kind={kind} dt={dt:.6f}s max_interval={self.max_interval:.6f}s '
                                 f'previous={previous["capture_time"]:.9f} current={capture_time:.9f} '
                                 f'step={self.step}')
        frame = copy.deepcopy(observation)
        frame.pop('_residual_capture_time',None)
        frame.update(frame_index=self.step,capture_time=float(capture_time),
                     episode_id=self.episode_id,clock_id=self.clock_id)
        if self.episode_start is None:self.episode_start = float(capture_time)
        self.frames.append(frame)
        self.last_observation = frame
        for start,w in self.windows.items():
            if start <= self.step <= start+self.h and not w['closed']:
                w['times'].append(float(capture_time))
        return frame

    def observe(self, observation, capture_time, *, only_base=False, learn_enabled=True):
        with self.lock:
            if self.frozen:raise ValueError('resume requires a fresh stitched segment')
            if self.pending_action is not None:raise ValueError('previous command has not been acknowledged as published')
            if self.step not in self.plan:
                self.metrics['action_queue_exhausted'] += 1
                raise ValueError(f'residual action queue exhausted at source step={self.step}; '
                                 'no on-time stitched plan remains; stop this segment')
            frame = self._frame(observation,capture_time)
            if self.step % self.h:return True
            if any(self.step+i not in self.plan for i in range(self.delay)):
                self.metrics['insufficient_prefix'] += 1
                return True
            prefix = np.stack([self.plan[self.step+i] for i in range(self.delay)])
            expected = max(0,self.step-self.stride)
            history = next((f for f in self.frames if f['frame_index']==expected),None)
            if history is None:raise ValueError('causal control-tick history is missing')
            scale = np.ones((self.h,self.dim),np.float32);scale[:self.delay] = 0
            offset = np.zeros_like(scale);offset[:self.delay] = prefix
            meta = dict(decision_id=uuid.uuid4().hex,episode_id=self.episode_id,clock_id=self.clock_id,
                frame_index=self.step,capture_time=frame['capture_time'],continuity_start=0,
                history_observation=copy.deepcopy(history),committed_prefix=prefix,
                deployment_scale=scale,deployment_offset=offset,only_base=bool(only_base),
                training_enabled=bool(learn_enabled))
            previous = self.windows.get(self.step-self.h)
            if previous is not None:
                feedback = self._feedback(previous,'continue')
                if feedback is not None:meta['feedback'] = feedback
                previous['closed'] = True
            request = dict(copy.deepcopy(frame),residual=meta)
            self.windows[self.step] = dict(start=self.step,request=request,generation=self.generation,
                accepted=False,invalid=False,closed=False,actions=[],times=[float(capture_time)],expected=None)
            self.requests.append(request)
            # Only the predecessor and current windows are needed, not a rollout of RGB in RAM.
            for old in list(self.windows):
                if old < self.step-self.h:del self.windows[old]
            self.metrics['decisions_created'] += 1
            return True

    def next_request(self):
        with self.lock:
            while self.requests:
                r = self.requests.popleft();start = r['residual']['frame_index']
                if self.step > start+self.delay or (self.step==start+self.delay and self.pending_action is not None):
                    self.metrics['requests_expired'] += 1
                    continue
                return r
            return None

    def accept(self, request, response):
        with self.lock:
            meta = request['residual'];start = meta['frame_index'];w = self.windows.get(start)
            if (w is None or w['generation']!=self.generation or self.frozen or
                    meta['decision_id']!=w['request']['residual']['decision_id']):
                self.metrics['responses_stale'] += 1
                return False
            action = np.asarray(response['actions'],np.float32)
            if response.get('residual',{}).get('decision_id')!=meta['decision_id']:
                raise ValueError('response decision identity mismatch')
            if action.ndim!=2 or action.shape[1]!=self.dim or len(action)<self.h or not np.isfinite(action).all():
                raise ValueError('incomplete/nonfinite stitched response')
            if not np.allclose(action[:self.delay],meta['committed_prefix'],rtol=0,atol=1e-5):
                raise ValueError('response changed the reserved committed prefix')
            anchor = start+self.delay
            if self.step>anchor or (self.step==anchor and self.pending_action is not None):
                self.metrics['responses_late'] += 1
                return False
            self.plan = {i:a for i,a in self.plan.items() if i<anchor}
            self.plan.update({start+i:a.copy() for i,a in enumerate(action) if i>=self.delay})
            w.update(accepted=True,expected=action[:self.h].copy())
            if w['actions'] and not np.allclose(np.stack(w['actions']),action[:len(w['actions'])],rtol=0,atol=1e-4):
                w['invalid']=True
                self.metrics['execution_mismatches']+=1
            arm=np.ones(self.dim,bool);arm[[6,13]]=False
            jump=(action[self.delay]-meta['committed_prefix'][-1])[arm]
            self.metrics['handover_command_rms']=float(np.sqrt(np.mean(jump**2)))
            self.metrics['handover_command_max_abs']=float(np.abs(jump).max())
            self.metrics['responses_accepted'] += 1
            return True

    def pop(self):
        with self.lock:
            if self.pending_action is not None:raise ValueError('one pending publish at a time')
            if self.frozen or self.step not in self.plan:return None
            self.pending_action = self.plan[self.step].copy()
            return self.pending_action.copy()

    def published(self, actual):
        actual = np.asarray(actual,np.float32)
        with self.lock:
            if self.pending_action is None or actual.shape!=(self.dim,) or not np.isfinite(actual).all():
                raise ValueError('actual post-deployment command required after a successful publish')
            for start,w in self.windows.items():
                if start<=self.step<start+self.h and not w['closed']:
                    w['actions'].append(actual.copy())
                    expected = w['expected']
                    if expected is not None and not np.allclose(actual,expected[self.step-start],rtol=0,atol=1e-4):
                        w['invalid'] = True
                        self.metrics['execution_mismatches'] += 1
            self.metrics['published_steps'] += 1
            self.plan.pop(self.step,None)
            self.pending_action = None
            self.step += 1

    def _feedback(self,w,kind):
        n = len(w['actions'])
        if (not w['request']['residual']['training_enabled'] or not w['accepted'] or w['invalid'] or not n or n>self.h or len(w['times'])!=n+1 or
                (kind=='continue' and n!=self.h)):
            self.metrics['unlabelled_windows'] += 1
            return None
        return dict(decision_id=w['request']['residual']['decision_id'],
            executed_actions=np.stack(w['actions']),capture_time=np.array(w['times'],np.float64),
            human_control=np.zeros(n,bool),end_kind=kind,episode_had_takeover=bool(self.takeovers),
            episode_start_capture_time=self.episode_start)

    def freeze(self, observation, capture_time, *, kind=None):
        """Freeze before any human command; a bare pause supplies no terminal label."""
        with self.lock:
            if not self.frozen:
                if self.pending_action is not None:raise ValueError('cannot close an unacknowledged publish')
                if self.last_observation is not None and self.step>self.last_observation['frame_index']:
                    self._frame(observation,capture_time)
                self.frozen = True
            if kind=='takeover':self.takeovers += 1
            if kind not in (None,'success','failure','takeover'):raise ValueError('explicit terminal type required')
            if kind is None:return None
            for _,w in sorted(self.windows.items(),reverse=True):
                if not w['closed']:
                    feedback = self._feedback(w,kind);w['closed'] = True
                    return feedback
            return None

    def outcome(self,kind,capture_time=None):
        with self.lock:
            if kind not in ('success','failure') or (self.last_observation is None and capture_time is None) or self.episode_start is None:return None
            return dict(episode_id=self.episode_id,clock_id=self.clock_id,end_kind=kind,
                capture_time=self.last_observation['capture_time'] if capture_time is None else float(capture_time),episode_start_capture_time=self.episode_start,
                episode_had_takeover=bool(self.takeovers),takeovers=self.takeovers)
