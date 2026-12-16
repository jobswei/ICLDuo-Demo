"""Prepare a fresh, unlabelled base plan while the human still owns control."""
from __future__ import annotations

import copy
import logging
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from types import SimpleNamespace

from core.app.handlers.io import (
    _loop_observation,
    _materialize_residual_observation,
    fetch_action_chunk,
)

logger = logging.getLogger(__name__)


@dataclass
class ResidualHandover:
    future: Future
    policy: object
    strategy: object
    prompt: str
    started: float


def prepare_residual_handover(config, runtime, prompt):
    # The worker must never follow runtime.policy onto a replacement connection.
    captured = copy.copy(runtime)
    job = ResidualHandover(Future(), runtime.policy, runtime.infer_strategy,
                          prompt, time.monotonic())

    def prepare():
        try:
            chunk = None
            timing = SimpleNamespace(step_index=-1, last_infer_ms=0., last_infer_timings={})
            for _ in range(config.inference_cfg.setup_warmup_chunks):
                source = _loop_observation(config, captured, prompt)
                if source is None:
                    raise ValueError('policy handover has no fresh source observation')
                observation = _materialize_residual_observation(config, captured, source)
                chunk = fetch_action_chunk(config, captured, prompt, session=timing,
                                           prebuilt_observation=observation)
            if chunk is None:
                raise ValueError('residual handover requires a fresh base warmup chunk')
            job.future.set_result((chunk, source['_residual_capture_time'],
                                   timing.last_infer_ms, timing.last_infer_timings))
        except BaseException as error:
            logger.exception('Policy handover preparation failed; no policy plan was installed')
            job.future.set_exception(error)

    threading.Thread(target=prepare, name='eva-policy-handover', daemon=True).start()
    return job
