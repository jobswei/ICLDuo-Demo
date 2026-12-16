from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from einops import rearrange
from PIL import Image

from loguru import logger
from ..inference.pipeline import ICLDuoPipeline
from ..data.action import concate_action
from .websocket import WebsocketPolicyServer


class OpenPiPolicyService:
    def __init__(self, pipeline: ICLDuoPipeline, camera_keys: list[str],
                 output_dir: Path | None = None, video_fps: float = 15.0) -> None:
        if len(camera_keys) != 3 or len(set(camera_keys)) != 3:
            raise ValueError('Provide three unique camera names in head, left, right order.')
        if not np.isfinite(video_fps) or video_fps <= 0:
            raise ValueError('Video FPS must be finite and positive.')
        self.pipeline = pipeline
        self.camera_keys = camera_keys
        self.output_dir = output_dir.expanduser().resolve() if output_dir is not None else None
        self.video_fps = video_fps
        self._robot_video_saved = False
        self.action_dim = len(pipeline.action_mask)
        action_seed = pipeline.policy_inference_cfg.seed
        brain_seed = (pipeline.brain.policy_inference_cfg.seed
                      if pipeline.brain is not None else None)
        self.metadata = {
            'server_name': 'ICLDuo',
            'policy': 'ICLDuo',
            'action_mode': 'qpos',
            'action_dim': self.action_dim,
            'chunk_size': pipeline.policy_inference_cfg.action_execution_horizon,
            'camera_keys': camera_keys,
            'supports_rtc': False,
            'supports_reset': True,
            'supports_set_human_demo': True,
            'supports_set_seed': True,
            'policy_seed': action_seed if brain_seed == action_seed else None,
            'human_demo': None,
        }
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.metadata['output_dir'] = str(self.output_dir)

    def reset(self) -> None:
        self.pipeline.reset()
        self._robot_video_saved = False
        self.metadata.pop('episode_index', None)
        self.metadata.pop('robot_video_path', None)

    def set_human_demo(self, demo_path: Path) -> dict[str, Any]:
        demo_path = demo_path.expanduser().resolve()
        self.pipeline.set_demo_video(demo_path)
        self.reset()
        self.metadata['human_demo'] = str(demo_path)
        return dict(self.metadata)

    def set_seed(self, seed: int) -> dict[str, Any]:
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError('Policy seed must be an integer between 0 and 4294967295')
        if self.pipeline.brain is None:
            raise RuntimeError('The policy has no brain pipeline.')
        self.pipeline.policy_inference_cfg.seed = seed
        self.pipeline.brain.policy_inference_cfg.seed = seed
        self.metadata['policy_seed'] = seed
        self.reset()
        logger.info('Changed policy seed to {} and reset the current episode', seed)
        return dict(self.metadata)

    def _save_robot_video(self) -> None:
        video = self.pipeline._robot_video
        if self.output_dir is None or video is None or self._robot_video_saved:
            return
        episode_index = max(
            (int(path.name.removeprefix('episode-')) for path in self.output_dir.glob('episode-*')
             if path.is_dir() and path.name.removeprefix('episode-').isdigit()), default=-1,
        ) + 1
        episode_dir = self.output_dir / f'episode-{episode_index:04d}'
        episode_dir.mkdir(exist_ok=False)
        frames = video[0, 0].detach().cpu().numpy()
        video_path = episode_dir / 'robot_video.mp4'
        temporary_path = episode_dir / 'robot_video.pending.mp4'
        with imageio.get_writer(temporary_path, fps=self.video_fps, codec='libx264',
                                quality=9, macro_block_size=None) as writer:
            for frame in frames:
                writer.append_data(frame)
        temporary_path.replace(video_path)
        self.metadata.update({'episode_index': episode_index, 'robot_video_path': str(video_path)})
        episode_metadata = {**self.metadata, 'video_fps': self.video_fps,
                            'video_num_frames': len(frames), 'prompt': self.pipeline.prompt}
        (episode_dir / 'metadata.json').write_text(json.dumps(episode_metadata, indent=2) + '\n')
        self._robot_video_saved = True
        logger.info('Saved generated robot demonstration to {}', video_path)

    @torch.inference_mode()
    def infer(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:
        if observation.get('prev_action') is not None or observation.get('rtc_params') is not None:
            raise ValueError('ICLDuo uses OpenPI without RTC conditioning.')
        state = np.asarray(observation['state'], dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f'Expected a finite state vector of length {self.action_dim}.')
        prompt = observation.get('prompt') or ''
        if not isinstance(prompt, str):
            raise TypeError('prompt must be a string.')
        frames = []
        for camera_key in self.camera_keys:
            image = np.asarray(observation['images'][camera_key])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f'{camera_key} must be an HWC uint8 RGB image.')
            image = Image.fromarray(image).resize(
                (self.pipeline.width, self.pipeline.height), Image.Resampling.BILINEAR,
            )
            frames.append(np.asarray(image))
        try:
            prediction = self.pipeline.infer(np.stack(frames), prompt=prompt)
        finally:
            self._save_robot_video()
        actions = np.asarray(
            concate_action(prediction['actions'], self.pipeline.action_mask), dtype=np.float32,
        )
        if actions.ndim == 3 and actions.shape[1] == 1:
            actions = rearrange(actions, 't 1 c -> t c')
        if actions.ndim != 2 or actions.shape[-1] != self.action_dim or not np.isfinite(actions).all():
            raise ValueError(f'Invalid action chunk: {actions.shape}.')
        return {'actions': np.ascontiguousarray(actions)}


def main() -> None:
    parser = argparse.ArgumentParser(description='ICLDuo OpenPI server')
    parser.add_argument('--brain-config', type=Path, default=Path('configs/sort/brain.yaml'))
    parser.add_argument('--act-config', type=Path, default=Path('configs/sort/act.yaml'))
    parser.add_argument('--human-demo', type=Path)
    parser.add_argument('--seed', type=int, help='Override both brain and action seeds')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--video-fps', type=float, default=15.0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--brain-device')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--camera-keys', nargs=3, default=['head', 'hand_left', 'hand_right'])
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 1:
        parser.error('--seed must be between 0 and 4294967295')
    pipeline = ICLDuoPipeline.from_configs(
        args.brain_config, args.act_config, device=args.device,
        brain_device=args.brain_device, torch_dtype=torch.bfloat16,
    )
    service = OpenPiPolicyService(pipeline, args.camera_keys, args.output_dir, args.video_fps)
    if args.seed is not None:
        service.set_seed(args.seed)
    if args.human_demo is not None:
        service.set_human_demo(args.human_demo)
    WebsocketPolicyServer(service, args.host, args.port, service.metadata).serve_forever()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
