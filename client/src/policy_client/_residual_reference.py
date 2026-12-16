"""Process-local durable source writers shared across policy reconnects.

Only CPU source selection and disk persistence run here. GPU encoding and
network import remain at episode reset, outside autonomous RTC execution.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)


class ReferencePersistenceError(RuntimeError):
    pass


class ReferenceSourceWriter:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='eva-hil-source')
        self.lock = threading.Lock()
        self.jobs: list[Future] = []

    def submit(self, write, *args):
        def run():
            try:
                return write(*args)
            except Exception:
                logger.exception('Human reference persistence failed; pinned source job retained')
                raise

        with self.lock:
            future = self.executor.submit(run)
            self.jobs.append(future)
        return future

    @property
    def status(self):
        with self.lock:
            jobs = tuple(self.jobs)
        errors = [repr(job.exception()) for job in jobs if job.done() and job.exception()]
        return dict(pending=sum(not job.done() for job in jobs), error='; '.join(errors))

    def wait(self):
        with self.lock:
            jobs = tuple(self.jobs)
        for job in jobs:
            try:
                job.result()
            except Exception as error:
                raise ReferencePersistenceError(
                    f'Human reference persistence failed: {error}; pinned raw source retained'
                ) from error
            with self.lock:
                self.jobs.remove(job)


_writers: dict[Path, ReferenceSourceWriter] = {}
_writers_lock = threading.Lock()


def source_writer(directory: Path) -> ReferenceSourceWriter:
    key = directory.resolve()
    with _writers_lock:
        if key not in _writers:
            _writers[key] = ReferenceSourceWriter()
        return _writers[key]
