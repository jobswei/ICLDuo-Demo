"""Explicit two-phase C8 transport; frozen VLA and latest-state H8 selection."""
from __future__ import annotations

import threading
import logging
import uuid
import time

import numpy as np

from core.registry import POLICY_REGISTRY
from policy_client.recorded_action_value import RecordedCriticCurve
from policy_client.learner import LearnerPolicyClient
from policy_client._realtime_c8_transport import RealtimeC8Transport
from policy_client.base import PolicyRequestError
from policy_client._realtime_c8_execution import RealtimeC8Execution


logger = logging.getLogger(__name__)


@POLICY_REGISTRY.register_client('realtime_c8')
class RealtimeC8PolicyClient(RealtimeC8Transport, LearnerPolicyClient):
    is_realtime_c8_client = True
    needs_source_time = True

    def __init__(self, host, port, *args, execution_domain='real', **kwargs):
        super().__init__(host, port, *args, send_episode_reset=False, operator_topic=None, **kwargs)
        if self.metadata.get('protocol') != 'realtime_C8_recorded_task_v1':
            raise ValueError('this profile needs the new two-phase C8 server')
        if self.metadata.get('wire_version') != 2:
            raise ValueError('C8 client requires wire2 with generation-source prepared history')
        if self.metadata.get('execution_release_ack') is not True:
            raise ValueError('C8 server must acknowledge execution-owner release before reconnect')
        if not self.metadata.get('initial_generation_prefetch') or not self.metadata.get('execution_censoring'):
            raise ValueError('C8 server requires stopped initial prefetch and explicit execution censoring')
        if self.metadata.get('realtime_gpu_isolation') is not True:
            raise ValueError('C8 server requires acknowledged realtime GPU isolation')
        if self.metadata.get('initial_vision_warmup') is not True:
            raise ValueError('C8 server requires exact initial vision warmup before motion')
        if self.metadata.get('decision_persistence') != 'ordered_async_atomic_before_feedback_v1':
            raise ValueError('C8 server must commit queued decisions before acknowledging execution feedback')
        if 'critic_curve' not in self.metadata:
            raise ValueError('C8 server needs the versioned recorded-action critic interface; update serving together with the client')
        self.execution_domain = execution_domain
        self._wire_lock = threading.RLock()
        self.observation_preprocessor = None
        self.boundary_provider = None
        self.episode_id, self.clock_id = uuid.uuid4().hex, uuid.uuid4().hex
        self.fatal_error = None
        self._execution_released = False
        self._realtime_active = False
        self.execution = RealtimeC8Execution(self.generate, self.select)
        self._completed = []
        self._replay_links = {}
        self.critic_curve = RecordedCriticCurve(host, port, self.metadata['critic_curve'])

    def begin_replay_recording(self):
        self.critic_curve.begin()
        self._replay_links = {(self.episode_id, self.clock_id): dict(episode_id=self.episode_id, clock_id=self.clock_id,
                             policy_format='realtime_C8_recorded_task_v1',wire_version=2)}

    def replay_episode_links(self):
        return list(self._replay_links.values())

    @classmethod
    def from_config(cls, config, ctx):
        return cls(config.host, config.port, retry_until_connected=ctx.retry_until_connected,
                   max_retries=ctx.max_retries, execution_domain=config.get('backend_options', {}).get('execution_domain', 'real'))



    def generate(self, frame, prefix):
        episode_id,clock_id=self.episode_id,self.clock_id
        self._replay_links[(episode_id, clock_id)] = dict(episode_id=episode_id, clock_id=clock_id,
                                                               policy_format='realtime_C8_recorded_task_v1',wire_version=2)
        started=time.perf_counter();current=self._materialize(frame);prepared=time.perf_counter()
        result=self._exchange(dict(operation='generate', frame=current,
                  prefix=prefix, episode_id=episode_id, clock_id=clock_id))
        result['client_timings']['materialize_ms']=(prepared-started)*1000
        return result

    def begin_realtime(self):
        reply=self._exchange(dict(operation='begin_realtime'))
        if reply.get('realtime_gpu_exclusive') is not True:
            raise PolicyRequestError('realtime GPU admission was not acknowledged')
        self._realtime_active=True

    def end_realtime(self):
        if not self._realtime_active:
            return
        reply=self._exchange(dict(operation='end_realtime'))
        if reply.get('realtime_gpu_exclusive') is not False:
            raise PolicyRequestError('realtime GPU release was not acknowledged')
        self._realtime_active=False

    def select(self, frame, history, bundle):
        started=time.perf_counter();current=self._materialize(frame);prepared=time.perf_counter()
        self.last_materialize_ms=(prepared-started)*1000
        response = self._exchange(dict(operation='select', proposal_id=bundle['proposal_id'],
             cold_start=bundle.get('cold_start',False),
             frame=current, history=dict(frame_index=history['frame_index'],
                 capture_time=history['capture_time']), continuity_start=0,
             episode_id=self.episode_id, clock_id=self.clock_id))
        response['client_timings']['materialize_ms']=(prepared-started)*1000
        self.critic_curve.bind(frame['capture_time'], response['critic_version'])
        return response

    def censor_execution(self, reason):
        record=self.execution.censor(reason)
        if self.fatal_error is not None:
            self._realtime_active=False
            logger.error('C8 execution censored locally after transport failure; no feedback inferred or sent; acknowledged_actions=%d reason=%s',
                         0 if record is None else len(record['actions']), reason)
            self.clock_id=uuid.uuid4().hex
            return
        self.end_realtime()
        self.flush_feedback()
        if record is not None:
            self._exchange(dict(operation='censored_execution',event=dict(
                proposal_id=record['selection']['proposal_id'],
                executed_actions=np.asarray(record['actions'],np.float32).reshape(-1,14),
                capture_time=np.asarray(record['times'],np.float64),reason=str(reason))))
        self.clock_id=uuid.uuid4().hex

    def published_action(self, actual):
        self.execution.published(actual)

    def freeze_critic_timeline(self, token):
        return self._exchange(dict(operation='critic_barrier', token=token))

    def infer(self, observation, prev_action=None, rtc_params=None):
        """Cold warmup only; active control uses explicit generate/select callbacks."""
        if '_residual_capture_time' not in observation:
            raise ValueError('C8 warmup requires the actual source timestamp')
        frame = dict(observation=observation, frame_index=0,
                     capture_time=float(observation['_residual_capture_time']))
        self.begin_realtime()
        try:
            bundle = self.generate(frame, np.empty((0, 14), np.float32))
            return self.select(frame, frame, bundle)
        finally:
            self.end_realtime()

    def freeze_execution(self, kind=None):
        if self.execution.active is None:
            self.end_realtime()
            return
        try:
            if self.boundary_provider is None:
                raise ValueError('source endpoint provider is missing')
            observation = self.boundary_provider()
            if observation is None:
                raise ValueError('no source observation at controller handover')
            record = self.execution.end(kind=kind or 'pause', capture_time=observation['_residual_capture_time'])
        finally:
            # An invalid endpoint must remain an error, but cannot retain the
            # GPU lease once the controller has stopped publishing.
            self.end_realtime()
        self._completed.extend(self.execution.records)
        if record is not None:
            self._completed.append(record)
        # Flush actual acknowledgements only while motion is stopped. No human
        # rescue score is turned into an autonomous-segment terminal label.
        self.flush_feedback()
        self.clock_id = uuid.uuid4().hex

    def flush_feedback(self):
        records, self._completed = self._completed, []
        for record in records:
            times = record['times']
            if len(record['actions']) == 8 and len(times) == 9:
                self._exchange(dict(operation='feedback', feedback=dict(
                    proposal_id=record['selection']['proposal_id'],
                    executed_actions=np.asarray(record['actions']), capture_time=np.asarray(times))))
            else:
                self._exchange(dict(operation='controller_event', event=dict(
                    proposal_id=record['selection']['proposal_id'],
                    executed_actions=np.asarray(record['actions'], np.float32).reshape(-1, 14),
                    capture_time=np.asarray(times), kind=record.get('end_kind', 'pause'),
                    episode_id=self.episode_id, clock_id=self.clock_id)))

    def reset(self):
        self.freeze_execution()
        self.execution.reset()
        self.episode_id = uuid.uuid4().hex
        self.clock_id = uuid.uuid4().hex

    def close(self):
        if self.fatal_error is None:
            self.end_realtime()
        self.critic_curve.discard()
        self.execution.close()
        try:
            if self.fatal_error is None and not self._execution_released:
                reply = self._exchange(dict(operation='release'))
                if reply.get('released') is not True:
                    raise PolicyRequestError('C8 execution-owner release was not acknowledged')
                self._execution_released = True
        finally:
            super().close()
