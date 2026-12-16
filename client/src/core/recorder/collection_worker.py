"""Spawned collection saver, isolated from the ROS control thread and allocator."""

from __future__ import annotations

import collections
import dataclasses
import io
import logging
import multiprocessing
import os
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image

from core.types import CollectionRawBatch, CollectionRawImage, CollectionRawSample

logger = logging.getLogger(__name__)


def _pack_batch(batch: CollectionRawBatch) -> dict[str, Any]:
    images = {}
    for key, samples in batch.images.items():
        packed = []
        for sample in samples:
            value = sample.value
            if isinstance(value, CollectionRawImage) and value.encoded is not None:
                packed.append((sample.timestamp, "encoded", value.encoded))
            else:
                pixels = value.decode() if isinstance(value, CollectionRawImage) else value
                packed.append((sample.timestamp, "pixels", np.asarray(pixels)))
        images[key] = packed
    return dict(images=images, vectors=batch.vectors,
                start_time=batch.start_time, end_time=batch.end_time)


def _decode_bgr(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def _unpack_batch(payload: dict[str, Any]) -> CollectionRawBatch:
    images = {}
    for key, samples in payload["images"].items():
        unpacked = []
        for timestamp, kind, value in samples:
            if kind == "encoded":
                value = CollectionRawImage(
                    lambda encoded=value: _decode_bgr(encoded), encoded=value
                )
            elif kind != "pixels":
                raise ValueError(f"unknown collection image encoding: {kind}")
            unpacked.append(CollectionRawSample(timestamp, value))
        images[key] = unpacked
    return CollectionRawBatch(images=images, vectors=payload["vectors"],
                              start_time=payload["start_time"], end_time=payload["end_time"])


def _save_process(connection, settings: dict[str, Any]) -> None:
    """No ROS runtime, control publishers or parent-process memory in this worker."""
    import robots  # noqa: F401 (register robot types in the spawned interpreter)
    from core.config import ConfigDict
    from core.recorder.collection import CollectionEpisodeWriter
    from core.recorder.episode import EpisodeLogger, _trim_process_allocator
    from core.registry import ROBOT_REGISTRY

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings["robot"] = ROBOT_REGISTRY.build(settings.pop("robot_type"))
        for key, value in settings.pop("robot_state").items():
            setattr(settings["robot"], key, value)
        settings["collection"] = ConfigDict(settings["collection"])
        settings["collection"].storage.save_in_subprocess = False
        settings["dataset_keys"] = ConfigDict(settings["dataset_keys"])
        owner = EpisodeLogger(**settings)
        connection.send((True, os.getpid()))
    except BaseException:
        connection.send((False, traceback.format_exc()))
        connection.close()
        return
    preparer = job = None
    artifact = None
    try:
        while True:
            command, payload = connection.recv()
            try:
                if command == "close":
                    connection.send((True, None))
                    break
                if command == "artifact_begin":
                    artifact=payload
                    files,entries=dict(artifact.video_files),[]
                    result = None
                elif command == "artifact_record":
                    from core.recorder.artifacts import write_array_record
                    kind,key,values=payload
                    path=artifact.directory/kind/(key+'.npz')
                    if path.exists():raise FileExistsError(f"Episode artifact already exists: {path}")
                    write_array_record(path,values)
                    result=None
                elif command == "artifact_observation":
                    from core.recorder.artifacts import write_control_source
                    entries.append(payload if artifact.image_storage=='episode_videos' else write_control_source(artifact.directory,payload,files))
                    result=None
                elif command == "artifact_finish":
                    from core.recorder.artifacts import write_control_manifest
                    write_control_manifest(artifact.directory,artifact.manifest_format,artifact.source_contract,files,entries,artifact.unmapped_sources)
                    artifact=None;files={};entries=[]
                    result=None
                elif command == "begin":
                    job, issues, lower, upper = payload
                    preparer = CollectionEpisodeWriter(owner, owner._collection)
                    preparer._client_fk_solver = getattr(owner._collection_writer,
                                                         "_client_fk_solver", None)
                    preparer._quality_issues = issues
                    preparer._min_capture_time = lower
                    preparer._max_capture_time = upper
                    preparer._raw_batch.start_time = lower
                    preparer._image_shapes = dict(owner._collection_writer._image_shapes)
                    result = None
                elif command == "batch":
                    if preparer is None:
                        raise RuntimeError("collection save batch has no open job")
                    preparer._merge_raw_batch(_unpack_batch(payload))
                    result = None
                elif command == "finish":
                    if preparer is None or job is None:
                        raise RuntimeError("collection save finish has no open job")
                    preparer._validate_source_clock_span(job.episode_meta.get("duration_seconds"))
                    if preparer._raw_batch.end_time is None:
                        preparer._raw_batch.end_time = preparer._max_capture_time
                    preparer._build_prepared_save_job(job)
                    stats = owner._write_collection_outputs(job)
                    owner._collection_writer._client_fk_solver = preparer._client_fk_solver
                    owner._collection_writer._image_shapes.update(preparer._image_shapes)
                    result = dict(global_index=job.global_index, row=job.collection_episode_row,
                                  stats=stats, shapes=preparer._image_shapes)
                    job = preparer = None
                    # Reclaim only this process's large decoded image buffers.
                    _trim_process_allocator()
                else:
                    raise ValueError(f"unknown collection save command: {command}")
                connection.send((True, result))
            except BaseException:
                connection.send((False, traceback.format_exc()))
                job = preparer = None
    finally:
        connection.close()


class CollectionSaveProcess:
    """Stream small raw batches; return compact metadata, never decoded video frames."""

    def __init__(self, owner) -> None:
        self._owner = owner
        self._closed = False
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self._connection = parent
        settings = dict(
            log_dir=owner._log_dir, robot_type=owner._robot.name, fps=owner._fps,
            robot_state={key: getattr(owner._robot, key) for key in (
                "initial_qpos", "actuator_groups", "observation_schema",
                "supported_reference_frames",
            )},
            dataset_keys=owner._keys.to_dict(),
            convert_bgr_to_rgb=owner._convert_bgr_to_rgb,
            collection=owner._collection.to_dict(),
            save_image_height=owner._save_image_height, save_image_width=owner._save_image_width,
            recording_space=owner._recording_space, gripper_open=owner._gripper_open,
            gripper_close=owner._gripper_close,
            gripper_open_threshold=owner._gripper_open_threshold,
            eef_reference_frame=owner._eef_reference_frame,
        )
        self._process = context.Process(target=_save_process, args=(child, settings),
                                        name="eva-collection-save", daemon=True)
        self._process.start()
        child.close()
        try:
            pid = self._receive()
        except BaseException:
            parent.close()
            self._process.join()
            raise
        logger.info("[COLLECTION_SAVE_PROCESS] ready pid=%d", pid)

    def _receive(self):
        ok, result = self._connection.recv()
        if not ok:
            raise RuntimeError(f"collection save process failed:\n{result}")
        return result

    def _exchange(self, command: str, payload=None):
        if self._closed:
            raise RuntimeError("collection save process is closed")
        self._connection.send((command, payload))
        return self._receive()

    def write_artifacts(self, bundles) -> None:
        """Reuse this saver process; stream bounded records/frames, not a whole episode pickle."""
        for bundle in bundles:
            header=dataclasses.replace(bundle,records=[],observations=[])
            self._exchange("artifact_begin",header)
            for record in bundle.records:self._exchange("artifact_record",record)
            for source in bundle.observations:self._exchange("artifact_observation",source)
            self._exchange("artifact_finish")

    def write(self, job) -> None:
        started = time.monotonic()
        payload = job.collection_payload
        if payload is None:
            raise ValueError("isolated collection save requires raw snapshots")
        header = dataclasses.replace(job, collection_payload=None)
        self._exchange("begin", (header, payload.quality_issues,
                                 payload.min_capture_time, payload.max_capture_time))
        snapshots = collections.deque(payload.raw_snapshots)
        payload.raw_snapshots = []
        count = len(snapshots)
        max_batch_ms = 0.0
        while snapshots:
            tick = time.monotonic()
            snapshot = snapshots.popleft()
            self._exchange("batch", _pack_batch(snapshot.decode_raw()))
            del snapshot
            max_batch_ms = max(max_batch_ms, (time.monotonic() - tick) * 1000.0)
        result = self._exchange("finish")
        job.collection_payload = None
        job.global_index = result["global_index"]
        job.collection_episode_row = result["row"]
        self._owner._collection_writer._image_shapes.update(result["shapes"])
        self._owner._commit_collection_job(job, result["stats"])
        logger.info("[COLLECTION_SAVE_PROCESS] episode=%d batches=%d max_transfer_ms=%.1f "
                    "total_ms=%.1f", job.episode_index, count, max_batch_ms,
                    (time.monotonic() - started) * 1000.0)

    def close(self) -> None:
        if self._closed:
            return
        self._exchange("close")
        self._connection.close()
        self._process.join()
        self._closed = True
