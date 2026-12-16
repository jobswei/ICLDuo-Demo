"""8-step blocks with slow generation at C-d and fresh-observation fast edits."""
from __future__ import annotations

import dataclasses

from core.registry import STRATEGY_REGISTRY
from strategy.base_strategy import BaseInferStrategy


@STRATEGY_REGISTRY.register('RealtimeC8InferStrategy')
@dataclasses.dataclass
class RealtimeC8InferStrategy(BaseInferStrategy):
    is_residual_strategy = True
    runs_background_loop: bool = dataclasses.field(default=True, init=False)

    def __post_init__(self):
        super().__post_init__()
        if self.execute_horizon is not None:
            raise ValueError('C8 selection returns its exact8-step block; no external crop')
        self.client, self.running = None, False

    def bind_realtime_c8(self, client, boundary_provider):
        if not getattr(client, 'is_realtime_c8_client', False):
            raise ValueError('two-phase strategy requires the matching C8 client')
        self.client = client
        client.boundary_provider = boundary_provider

    def prepare_warmup_chunk(self, prompt, fetch_chunk):
        return fetch_chunk(prompt, None)

    def start_loop(self, prompt, fetch_chunk, get_observation):
        if self.client is None:
            raise ValueError('bind C8 source clock/client before starting')
        self.running = True

    def control_observation(self, observation, execution_domain):
        if execution_domain != self.client.execution_domain or self.client.fatal_error:
            raise ValueError('execution domain or C8 connection is invalid')
        self.client.execution.observe(observation, observation['_residual_capture_time'])
        self.client._completed.extend(self.client.execution.records)
        self.client.execution.records.clear()

    def published_action(self, actual):
        self.client.published_action(actual)

    def pop_next_action(self):
        return self.client.execution.pop()

    def is_loop_running(self):
        return self.running

    def stop_loop(self):
        self.running = False

    def reset(self):
        super().reset()
        self.running = False

    def close(self):
        self.stop_loop()
