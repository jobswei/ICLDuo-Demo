"""Native frozen-V Q/edit client, preserving the rlt-action-slots workspace.

Only ResidualRtcInferStrategy supplies execution and causal source history.
No ROS, Torch or learner environment dependencies are added to EVA.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from openpi_client import msgpack_numpy

from core.registry import POLICY_REGISTRY
from policy_client._residual_execution import ResidualExecution
from policy_client._residual_reference import source_writer
from policy_client.base import PolicyRequestError
from policy_client.learner import LearnerPolicyClient

logger = logging.getLogger(__name__)


@POLICY_REGISTRY.register_client('online_residual')
class OnlineResidualPolicyClient(LearnerPolicyClient):
    is_residual_client = True
    needs_source_time = True
    def __init__(self,host,port,*args,only_base=False,execution_domain='real',**kwargs):
        super().__init__(host,port,*args,**kwargs)
        if self.metadata.get('protocol')!='online_residual_v1':
            raise ValueError('online_residual backend needs the new residual server, not legacy EXPO')
        if self.metadata.get('execution_domain')!=execution_domain:
            raise ValueError('client/server execution domains must match; no simulated feedback in real training')
        if 'critic_curve' not in self.metadata:
            raise ValueError('Residual server needs the versioned recorded-action critic interface; update serving together with the client')
        self.execution = ResidualExecution(horizon=self.metadata['q_horizon'],delay=self.metadata['delay'],
            history_stride=self.metadata['history_stride'],max_interval_s=self.metadata['max_interval_s'])
        self.only_base = only_base
        self.execution_domain = execution_domain
        self.boundary_provider = None
        self._wire_lock = threading.Lock()
        self.request_timings = []
        self.request_preparation_timings = []
        self.total_request_timings = []
        self.fatal_error = None
        self.reference_observation_builder = None
        self.observation_preprocessor = None
        self.reference_queue = Path(os.environ.get('RESIDUAL_ANCHOR_SPOOL','workdirs/data/residual_anchor_queue'))
        self._edit_visualization = None
        self._replay_episode_links = None
        from policy_client.recorded_action_value import RecordedCriticCurve
        self.critic_curve = RecordedCriticCurve(host, port, self.metadata['critic_curve'])

    @classmethod
    def from_config(cls,config,ctx):
        opt = config.get('backend_options',{})
        return cls(config.host,config.port,send_episode_reset=True,operator_topic=opt.get('operator_topic','/eva/operator_action'),
            retry_until_connected=ctx.retry_until_connected,max_retries=ctx.max_retries,
            only_base=bool(opt.get('only_base',False)),execution_domain=opt.get('execution_domain','real'))

    def _exchange(self,payload,*,startup=False):
        waiting = time.monotonic()
        with self._wire_lock:
            start = time.monotonic()
            try:
                encoded = self._packer.pack(payload)
                packed = time.monotonic()
                self._ws.send(encoded)
                sent = time.monotonic()
                raw = self._ws.recv(timeout=30. if startup else 2.)
                received = time.monotonic()
                response = msgpack_numpy.unpackb(raw)
                if not isinstance(response,dict) or 'error' in response:
                    raise ValueError(f'residual server rejected request: {response}')
            except Exception as exc:
                self.fatal_error = repr(exc)
                logger.exception('Residual exchange failed: %s', exc)
                self._ws.close()
                raise PolicyRequestError(f'Residual request failed: {exc}; no fabricated execution feedback') from exc
            elapsed = (time.monotonic()-start)*1000
            response['client_timing'] = dict(
                wire_lock_ms=(start-waiting)*1000, pack_ms=(packed-start)*1000,
                send_ms=(sent-packed)*1000, wait_ms=(received-sent)*1000,
                decode_ms=elapsed-(received-start)*1000, roundtrip_ms=elapsed,
                request_bytes=len(encoded))
            if 'residual' in payload and not startup:
                self.request_timings.append(elapsed)
                del self.request_timings[:-128]
            logger.info('[RESIDUAL_TIMING] roundtrip_ms=%.1f startup=%s',elapsed,startup)
            return response

    def infer(self,observation,prev_action=None,rtc_params=None):
        request_start = time.monotonic()
        prepare_cpu_start = time.thread_time()
        payload = copy.deepcopy(observation)
        copied = time.monotonic()
        if 'residual' in payload:
            current_prepared = copied
            history_prepared = copied
            if payload.get('_residual_deferred_images'):
                payload = self.observation_preprocessor(payload)
                current_prepared = time.monotonic()
                meta = payload['residual']
                meta['history_observation'] = self.observation_preprocessor(meta['history_observation'])
                history_prepared = time.monotonic()
            with self.execution.lock:
                telemetry={k:float(v) for k,v in self.execution.metrics.items()}
            if self.request_timings:
                telemetry.update(roundtrip_p50_ms=float(np.quantile(self.request_timings,.5)),
                                 roundtrip_p95_ms=float(np.quantile(self.request_timings,.95)))
            if self.total_request_timings:
                telemetry.update(
                    client_prepare_p95_ms=float(np.quantile(self.request_preparation_timings,.95)),
                    client_request_total_p95_ms=float(np.quantile(self.total_request_timings,.95)))
            payload['residual']['executor_metrics']=telemetry
            prepare_ms = (time.monotonic()-request_start)*1000
            prepare_cpu_ms = (time.thread_time()-prepare_cpu_start)*1000
            with self.execution.lock:
                window = self.execution.windows.get(payload['residual']['frame_index'])
                generation = (window['generation'] if window is not None and
                    window['request']['residual']['decision_id'] == payload['residual']['decision_id']
                    else None)
            response = self._exchange(payload)
            self.critic_curve.bind(payload['residual']['capture_time'], response['residual']['critic_version'])
            before_accept = time.monotonic()
            accepted = self.execution.accept(payload,response)
            # No FK/JSON rendering on the RTC request thread. The console reads
            # this immutable snapshot and computes geometry on its own thread.
            with self.execution.lock:
                self._edit_visualization = dict(
                    generation=generation, episode_id=payload['residual']['episode_id'],
                    frame_index=payload['residual']['frame_index'],
                    decision_id=payload['residual']['decision_id'], accepted=bool(accepted),
                    info=response['residual'],
                )
                if accepted and self._replay_episode_links is not None:
                    meta = payload['residual']
                    key = (meta['episode_id'], meta['clock_id'])
                    self._replay_episode_links[key] = dict(episode_id=key[0], clock_id=key[1])
            total_ms = (time.monotonic()-request_start)*1000
            response['client_timing'].update(
                prepare_ms=prepare_ms, prepare_thread_cpu_ms=prepare_cpu_ms,
                copy_ms=(copied-request_start)*1000,
                current_image_ms=(current_prepared-copied)*1000,
                history_image_ms=(history_prepared-current_prepared)*1000,
                telemetry_ms=prepare_ms-(history_prepared-request_start)*1000,
                accept_ms=(time.monotonic()-before_accept)*1000, total_ms=total_ms)
            self.request_preparation_timings.append(prepare_ms)
            self.total_request_timings.append(total_ms)
            del self.request_preparation_timings[:-128]
            del self.total_request_timings[:-128]
            logger.info('[RESIDUAL_REQUEST_TIMING] prepare_ms=%.1f total_ms=%.1f detail=%s server=%s',
                        prepare_ms,total_ms,response['client_timing'],
                        {k:v for k,v in response.get('residual',{}).items() if k.startswith('timing_')})
            logger.info('[RESIDUAL_EXECUTION] accepted=%s step=%d counters=%s',accepted,self.execution.step,dict(self.execution.metrics))
            return response
        # Setup/warmup: explicitly base-only, never acknowledged as executed.
        if '_residual_capture_time' not in payload:
            raise ValueError('residual setup needs the actual source frame timestamp')
        capture = float(payload.pop('_residual_capture_time'))
        frame = dict(payload,episode_id='bootstrap-'+uuid.uuid4().hex,clock_id=self.execution.clock_id,
                     capture_time=capture,frame_index=0)
        scale=np.ones((self.execution.h,14),np.float32)
        payload['residual']=dict(decision_id=uuid.uuid4().hex,episode_id=frame['episode_id'],clock_id=frame['clock_id'],
            capture_time=capture,frame_index=0,continuity_start=0,history_observation=frame,
            committed_prefix=np.empty((0,14),np.float32),deployment_scale=scale,deployment_offset=np.zeros_like(scale),
            only_base=True,training_enabled=False)
        response = self._exchange(payload,startup=True)
        self.critic_curve.bind(capture, response['residual']['critic_version'])
        return response

    def edit_visualization(self):
        """Source-step freshness; queued/selected plans never claim measured motion."""
        with self.execution.lock:
            snapshot = self._edit_visualization
            if snapshot is None:
                return dict(available=False, reason='等待 EXPO edit 回复')
            if (snapshot['generation'] != self.execution.generation or
                    snapshot['episode_id'] != self.execution.episode_id or self.execution.frozen):
                return dict(available=False, reason='已暂停或回合已切换')
            plan = snapshot['info'].get('visualization')
            if plan is None:
                return dict(available=False, reason='服务端未提供 edit 方向数据')
            row = max(int(plan['prefix_length']), self.execution.step - snapshot['frame_index'])
            if row >= self.execution.h:
                return dict(available=False, reason='当前修正窗口已结束')
            return dict(snapshot, available=True, row=row,
                        current_step=self.execution.step,
                        planned_step=snapshot['frame_index'] + row)

    def published_action(self, actual):
        self.execution.published(actual)

    def freeze_critic_timeline(self, token):
        return self._exchange(dict(critic_barrier=token))

    def begin_replay_recording(self):
        with self.execution.lock:
            self.critic_curve.begin()
            key = (self.execution.episode_id, self.execution.clock_id)
            self._replay_episode_links = {key: dict(episode_id=key[0], clock_id=key[1])}

    def replay_episode_links(self):
        with self.execution.lock:
            return ([] if self._replay_episode_links is None else
                    [dict(link) for link in self._replay_episode_links.values()])

    def freeze_execution(self,kind=None):
        if self.boundary_provider is None or self.execution.last_observation is None:return
        # Halt already pins the post-publish source boundary. Entering HIL adds
        # the takeover label to that same boundary; a second read can consume an
        # empty synchronization queue or incorrectly move the terminal clock.
        with self.execution.lock:
            if self.execution.frozen:
                frame = self.execution.last_observation
                # A censored freeze may have no observation after the last
                # published action. Do not turn its older frame into an endpoint.
                obs = (dict(frame, _residual_capture_time=frame['capture_time'])
                       if frame['frame_index'] == self.execution.step else None)
            else:
                obs = self.boundary_provider()
        try:
            if obs is None:
                raise ValueError('cannot label a terminal without its source observation')
            feedback = self.execution.freeze(obs,obs['_residual_capture_time'],kind=kind)
        except ValueError:
            # A source gap censors Q supervision; it must not block an operator takeover.
            logger.exception('Residual boundary has no valid continuous execution window; leaving it unlabelled')
            with self.execution.lock:
                self.execution.frozen=True
                for window in self.execution.windows.values():window['invalid']=True
                if kind=='takeover':self.execution.takeovers+=1
            feedback=None
        if feedback is not None and self.learner_events_enabled and self.fatal_error is None:
            self._exchange(dict(residual_feedback=feedback))
        return obs

    def reset(self):
        if not hasattr(self,'execution'):return
        events = self._drain_pending_events()
        scores=[e for e in events if e in ('learner_success','learner_fail')]
        kind = ('success' if scores[-1]=='learner_success' else 'failure') if scores else None
        obs = self.freeze_execution(kind)
        if obs is None and self.boundary_provider is not None:obs=self.boundary_provider()
        endpoint=(self.execution.last_observation['capture_time'] if self.execution.last_observation is not None
                  else obs['_residual_capture_time']) if obs is not None else None
        outcome=self.execution.outcome(kind,endpoint) if kind and obs is not None else None
        try:
            if outcome is not None and self.fatal_error is None:self._exchange(dict(residual_episode_end=outcome))
            # Motion is stopped at reset. Never encode/transfer human anchors
            # on the333ms autonomous inference path. Failed imports stay durable.
            if self.fatal_error is None:self.flush_human_references()
        finally:
            self.execution.reset(new_episode=True)

    @property
    def reference_status(self):
        digest = self.metadata.get('reference_contract_hash')
        if not digest:
            return dict(pending=0, error='')
        return source_writer(self.reference_queue / digest).status

    def enqueue_human_reference(self, frames):
        """Y pins source references and submits CPU/IO work, without waiting."""
        if not self.learner_events_enabled or self.reference_observation_builder is None:
            return
        digest = self.metadata['reference_contract_hash']
        builder = self.reference_observation_builder.freeze()
        future = source_writer(self.reference_queue / digest).submit(
            self._persist_human_reference, tuple(frames), builder, digest,
            self.execution.episode_id, self.execution.clock_id,
        )
        logger.info('[RESIDUAL_ANCHOR] source_job_submitted frames=%d durable_pending=True', len(frames))
        return future

    def _persist_human_reference(self, frames, builder, digest, episode_id, clock_id):
        started=time.monotonic()
        packer=msgpack_numpy.Packer()  # Never share the active inference packer across threads.
        h=self.execution.h;n=len(frames)
        if n<=h:return 0  # retain short segments in raw recordings; no fake padding
        times=np.array([f.timestamp for f in frames],np.float64)
        if not np.isfinite(times).all():raise ValueError('human anchors require actual source timestamps')
        gaps=(np.diff(times)<=0)|(np.diff(times)>self.execution.max_interval)
        starts=np.maximum.accumulate(np.where(np.r_[True,gaps],np.arange(n),0))
        directory=self.reference_queue/digest;directory.mkdir(parents=True,exist_ok=True)
        created=0
        for t in sorted(set([*range(0,n-h,h),n-h-1])):
            if gaps[t:t+h].any():continue
            actions=np.asarray([f.action_qpos for f in frames[t:t+h]],np.float32)
            if actions.shape!=(h,14) or not np.isfinite(actions).all():continue
            old=max(t-self.execution.stride,int(starts[t]))
            obs=builder(frames[t]);history=builder(frames[old])
            for name, observation in (('current',obs),('history',history)):
                missing={'cam_high','cam_left_wrist','cam_right_wrist'}-observation['images'].keys()
                if missing:
                    raise ValueError(f'human reference {name} is missing recorded cameras: {sorted(missing)}')
            history.update(frame_index=old,capture_time=float(times[old]),episode_id=episode_id,clock_id=clock_id)
            identity=uuid.uuid4().hex
            payload=dict(format='eva_human_reference_source_v1',
                observation=obs,actions=actions,capture_time=times[t:t+h+1],trusted=True,source='human',
                source_contract_hash=digest,metadata=dict(decision_id=identity,episode_id=episode_id,
                    clock_id=clock_id,capture_time=float(times[t]),frame_index=t,
                    continuity_start=int(starts[t]),history_observation=history))
            temp=directory/(identity+'.partial')
            with temp.open('wb') as stream:
                stream.write(packer.pack(payload))
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(directory/(identity+'.msgpack'))
            created+=1
        if created:
            descriptor=os.open(directory,os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        logger.info('[RESIDUAL_ANCHOR] queued_human_windows=%d source_queue_ms=%.1f',
                    created,(time.monotonic()-started)*1000)
        return created

    def flush_human_references(self):
        from core.app.handlers.imaging import prepare_reference_observation

        if not self.learner_events_enabled:return
        digest=self.metadata.get('reference_contract_hash')
        if not digest:return
        source_writer(self.reference_queue / digest).wait()
        for path in sorted((self.reference_queue/digest).glob('*.msgpack')):
            excluded=path.with_suffix('.excluded.json')
            if excluded.exists():continue
            payload=msgpack_numpy.unpackb(path.read_bytes())
            if payload.pop('format', None)!='eva_human_reference_source_v1':
                raise ValueError('unsupported durable human reference source format')
            started=time.monotonic()
            payload['observation']=prepare_reference_observation(payload['observation'])
            meta=payload['metadata']
            meta['history_observation']=prepare_reference_observation(meta['history_observation'])
            response=self._exchange(dict(residual_reference=payload),startup=True)
            if response.get('reference_excluded'):
                import json
                excluded.write_text(json.dumps(response,indent=2)+'\n')
                logger.warning('[RESIDUAL_ANCHOR] excluded=%s reason=%s; raw window retained',path.stem,response.get('reason'))
                continue
            if not response.get('recorded'):raise ValueError('human anchor was not acknowledged as durable')
            path.unlink()  # server now owns the permanent features/action record
            logger.info('[RESIDUAL_ANCHOR] imported_human_window=%s total_ms=%.1f',
                        path.stem,(time.monotonic()-started)*1000)

    def close(self):
        self.critic_curve.discard()
        self._ws.close()

    def abort_pending_request(self):
        """Operator cancellation: release a blocked warmup without waiting for its reply."""
        self.fatal_error = 'operator cancelled pending policy handover'
        self._ws.close_socket()


@POLICY_REGISTRY.register_client('online_residual_base_eval')
class ResidualBaseEvaluationClient(OnlineResidualPolicyClient):
    """Same frozen base endpoint for RTC blending/stitching A/B; no RL feedback."""
    is_residual_client = False

    @classmethod
    def from_config(cls,config,ctx):
        return cls(config.host,config.port,operator_topic=None,only_base=True,
                   retry_until_connected=ctx.retry_until_connected,max_retries=ctx.max_retries)

    def infer(self,observation,prev_action=None,rtc_params=None):
        if 'residual' in observation:raise ValueError('base A/B profile cannot send training decisions')
        return super().infer(observation)

    def reset(self):
        if hasattr(self,'_pending_events'):self._drain_pending_events()
