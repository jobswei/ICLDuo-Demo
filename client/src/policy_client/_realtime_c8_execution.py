"""NumPy-only two-phase RTC driver; publish acknowledgements advance its clock.

The slow callback is run in a background thread at C-delay. The fast callback
runs on the NEW observation at the boundary. No wall-clock action mirror and
no use of a stale observation when the new one is missing.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import logging
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)


class RealtimeC8Execution:
    def __init__(self, generate, select, *, horizon=8, delay=5, max_interval=.25, map_action=None):
        if not 0 < delay <= horizon:
            raise ValueError('single-slot RTC requires 0 < delay <= horizon')
        self.generate, self.select = generate, select
        # A live controller can map the current actor row at publication time.
        # The queue/prefetch prefix remains the actor plan; only acknowledged
        # mapped commands enter the factual execution record.
        self.map_action = map_action
        self.h, self.delay, self.max_interval = horizon, delay, max_interval
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rtc-c8-VLA')
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with getattr(self, 'lock', threading.RLock()):
            if getattr(self, 'future', None) is not None:
                self.future.cancel()
            self.step, self.plan, self.frames = 0, [], []
            self.future, self.pending, self.last_time = None, None, None
            self.generation = getattr(self, 'generation', 0) + 1
            self.records, self.active = [], None
            self.initial_bundle = None
            self.last_timings = {}

    def prepare_initial(self, observation, capture_time):
        """Generate while stopped; the first control observation still selects Q."""
        with self.lock:
            if self.step or self.active is not None or self.pending is not None:
                raise ValueError('initial generation requires a fresh stopped segment')
            frame=dict(observation=copy.deepcopy(observation),frame_index=0,capture_time=float(capture_time))
            self.initial_bundle=dict(self.generate(frame,np.empty((0,14),np.float32)),cold_start=True)

    def _generate_prefetch(self, frame, prefix, queued):
        started=time.perf_counter()
        phases=dict(source_step=frame['frame_index'],queue_wait_ms=(started-queued)*1000)
        try:
            bundle=self.generate(frame,prefix)
            if isinstance(bundle,dict):
                bundle['execution_generation_timings']=phases
            return bundle
        except Exception as error:
            phases['error']=repr(error)
            raise
        finally:
            phases['generate_call_ms']=(time.perf_counter()-started)*1000
            logger.info('[C8_PREFETCH_PHASES] %s',phases)

    def observe(self, observation, capture_time):
        """At most once per control step, before pop/publish. May block in fast phase."""
        started = time.perf_counter()
        self.last_timings = dict(step=self.step, capture_time=float(capture_time))
        try:
            return self._observe(observation, capture_time, started)
        except Exception as error:
            self.last_timings['error'] = repr(error)
            raise
        finally:
            self.last_timings['observe_total_ms'] = (time.perf_counter()-started)*1000
            if 'select_call_ms' in self.last_timings or 'error' in self.last_timings:
                logger.info('[C8_EXECUTION_PHASES] %s', self.last_timings)

    def _observe(self, observation, capture_time, started):
        with self.lock:
            if self.pending is not None:
                raise ValueError('previous command lacks a successful publish acknowledgement')
            t = float(capture_time)
            if not np.isfinite(t) or self.last_time is not None and not 0 < t - self.last_time <= self.max_interval:
                delta = None if self.last_time is None else t-self.last_time
                raise ValueError('source clock gap; explicitly reset history and prepare a fresh segment; '
                                 f'step={self.step} previous={self.last_time!r} current={t!r} '
                                 f'delta_s={delta!r} max_interval_s={self.max_interval!r}')
            frame = dict(observation=copy.deepcopy(observation), frame_index=self.step, capture_time=t)
            self.last_timings['source_copy_ms']=(time.perf_counter()-started)*1000
            if self.active is not None:
                if len(self.active['actions']) != len(self.active['times']):
                    raise ValueError('source observation/action edge count differs')
                self.active['times'].append(t)
            self.frames.append(frame)
            self.frames = self.frames[-(self.delay + 1):]
            if not self.plan:
                if self.future is None:
                    if self.step != 0:
                        raise ValueError('missing prefetched proposal at an RTC boundary')
                    if self.initial_bundle is not None:
                        bundle,self.initial_bundle=self.initial_bundle,None
                    else:
                        bundle = self.generate(frame, np.empty((0, 14), np.float32))
                else:
                    waited=time.perf_counter()
                    self.last_timings['prefetch_ready'] = self.future.done()
                    try:
                        bundle = self.future.result()
                    finally:
                        self.last_timings['prefetch_wait_ms']=(time.perf_counter()-waited)*1000
                    self.future = None
                history = self.frames[0]
                self.last_timings['generation_client']=bundle.get('client_timings') if isinstance(bundle,dict) else None
                self.last_timings['generation_executor']=bundle.get('execution_generation_timings') if isinstance(bundle,dict) else None
                selected=time.perf_counter()
                try:
                    result = self.select(frame, history, bundle)
                finally:
                    self.last_timings['select_call_ms']=(time.perf_counter()-selected)*1000
                self.last_timings['selection_client']=result.get('client_timings')
                self.last_timings['selection_server']={k:v for k,v in result.items() if k.startswith('timing_')}
                actions = np.asarray(result['actions'], np.float32)
                if actions.shape != (self.h, 14) or not np.isfinite(actions).all():
                    raise ValueError('fast phase must return exactly the next complete H8 plan')
                if self.active is not None:
                    self.active['successor'] = copy.deepcopy(frame)
                    self.records.append(self.active)
                self.plan = list(actions.copy())
                self.active = dict(start=copy.deepcopy(frame), proposal=bundle,
                                   selection=result, actions=[], times=[t])
            if len(self.plan) == self.delay and self.future is None:
                prefix = np.stack(self.plan)
                self.future = self.executor.submit(self._generate_prefetch, copy.deepcopy(frame), prefix, time.perf_counter())
            self.last_time = t
            self.last_timings['observe_total_ms']=(time.perf_counter()-started)*1000

    def pop(self):
        with self.lock:
            if self.pending is not None or not self.plan:
                raise ValueError('one acknowledged command at a time; observe before pop')
            actor = self.plan[0].copy()
            self.pending = actor if self.map_action is None else np.asarray(
                self.map_action(actor), np.float32
            ).copy()
            if self.pending.shape != (14,) or not np.isfinite(self.pending).all():
                raise ValueError('executor mapping must return one finite physical command')
            return self.pending.copy()

    def published(self, actual):
        with self.lock:
            actual = np.asarray(actual, np.float32)
            if self.pending is None or actual.shape != (14,) or not np.isfinite(actual).all():
                raise ValueError('actual post-deployment command required')
            if not np.array_equal(actual, self.pending):
                raise ValueError('stitching command changed after selection; record executor mapping explicitly')
            self.active['actions'].append(actual.copy())
            self.plan.pop(0)
            self.pending = None
            self.step += 1

    def end(self, *, kind, capture_time):
        """Takeover is a controller event, NOT a task failure or terminal reward."""
        if kind not in ('takeover', 'success', 'failure', 'pause'):
            raise ValueError('explicit actual task/controller event required')
        with self.lock:
            record = self.active
            if record is not None:
                if len(record['actions']) == len(record['times']):
                    if not 0 < float(capture_time)-record['times'][-1] <= self.max_interval:
                        raise ValueError('controller endpoint is not a contiguous observed source boundary')
                    record['times'].append(float(capture_time))
                record = dict(record, end_kind=kind, end_capture_time=float(capture_time),
                              task_terminal=kind in ('success', 'failure'))
            self.reset()
            return record

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    def censor(self, reason):
        """Retain acknowledged commands without inventing an endpoint at a gap."""
        with self.lock:
            record=self.active
            if record is not None:record=dict(record,censor_reason=str(reason))
            self.reset()
            return record
