"""Episode-owned sidecars, written only by the existing episode save worker."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def write_array_record(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        np.savez_compressed(stream, **values)
        temporary = Path(stream.name)
    temporary.replace(path)


@dataclasses.dataclass
class EpisodeArtifacts:
    directory: Path
    manifest_format: str
    source_contract: str
    records: list = dataclasses.field(default_factory=list)
    observations: list = dataclasses.field(default_factory=list)
    image_storage: str = 'files'
    video_files: dict = dataclasses.field(default_factory=dict)
    unmapped_sources: list = dataclasses.field(default_factory=list)

    def submit(self, kind, key, data):
        values = {
            name: value.copy() if isinstance(value, np.ndarray) else value
            for name, value in data.items()
        }
        self.records.append((kind, key, values))

    def control(self, identity, observation, camera_keys):
        # Policy materialization already owns these immutable source images.
        # Keep references; do not start another image writer or copy RGB planes.
        self.observations.append(dict(
            identity,
            state=np.asarray(observation["state"], np.float32).copy(),
            prompt=observation["prompt"],
            image_source_times=dict(observation.get("_residual_image_source_times", {})),
            images={key: (None if self.image_storage=='episode_videos' else observation['images'][key])
                    for key in camera_keys},
        ))

    def snapshot(self):
        snapshot = dataclasses.replace(self)
        self.records, self.observations = [], []
        return snapshot

    def bind_episode_videos(self, root, episode_index, columns, video_keys):
        """Reference existing video frames by actual camera-message source clocks."""
        references={};source_rows={}
        for camera in {key for row in self.observations for key in row['images']}:
            path=(root/'videos/chunk-000'/video_keys[camera]/f'episode_{episode_index:06d}.mp4').resolve()
            self.video_files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            references[camera]=path
            source_rows[camera]={}
            for index,stamp in enumerate(columns['observation.image_source_time.'+camera]):
                source_rows[camera].setdefault(float(stamp),index)
        mapped=[]
        for source in self.observations:
            stamps=source['image_source_times']
            missing=[camera for camera in references if camera not in stamps or float(stamps[camera]) not in source_rows[camera]]
            if missing:
                self.unmapped_sources.append(dict(clock_id=source['clock_id'],source_step=source['source_step'],capture_time=float(source['capture_time']),missing_cameras=missing,reason='actual_camera_source_frame_not_in_saved_video'))
                continue
            row={key:value for key,value in source.items() if key!='images'}
            row['state']=row['state'].tolist()
            row['images']={camera:dict(kind='video_frame',path=str(path),frame_index=source_rows[camera][float(stamps[camera])],image_source_time=float(stamps[camera]))
                for camera,path in references.items()}
            mapped.append(row)
        self.observations=mapped

    def write(self):
        for kind, key, values in self.records:
            path = self.directory / kind / (key + ".npz")
            if path.exists():
                raise FileExistsError(f"Episode artifact already exists: {path}")
            write_array_record(path, values)
        if self.image_storage=='episode_videos':
            write_control_manifest(self.directory,self.manifest_format,self.source_contract,
                                   self.video_files,self.observations,self.unmapped_sources)
        else:
            files, entries = {}, []
            for source in self.observations:
                entries.append(write_control_source(self.directory, source, files))
            write_control_manifest(self.directory,self.manifest_format,self.source_contract,files,entries)


def write_control_source(directory, source, files):
    row = {key: value for key, value in source.items() if key != "images"}
    references = {}
    for key, pixels in source["images"].items():
        path = directory / "pixels" / row["clock_id"] / str(row["source_step"])
        path = path / (key + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Episode source image already exists: {path}")
        Image.fromarray(pixels).save(path, compress_level=1)
        files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        references[key] = dict(kind="image", path=str(path))
    row["state"] = row["state"].tolist()
    return dict(row, images=references)


def write_control_manifest(directory,manifest_format,source_contract,files,entries,unmapped_sources=()):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "control_observations.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(
        format=manifest_format, source_contract=source_contract,
        files=files, entries=entries,
        **(dict(unmapped_sources=unmapped_sources) if unmapped_sources else {}),
    ), ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)
