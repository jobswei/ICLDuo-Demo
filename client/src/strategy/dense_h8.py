"""Committed H8 actor plans with a fresh initial-pose VR correction at each control step."""

from core.registry import STRATEGY_REGISTRY
from strategy.base_strategy import BaseInferStrategy
from strategy.realtime_c8 import RealtimeC8InferStrategy


@STRATEGY_REGISTRY.register("DenseH8InferStrategy")
class DenseH8InferStrategy(RealtimeC8InferStrategy):
    def __post_init__(self):
        BaseInferStrategy.__post_init__(self)
        self.client, self.running = None, False

    def bind_dense_h8(self, client, boundary_provider, vr):
        if not getattr(client, "is_dense_h8_client", False):
            raise ValueError("Dense H8 requires the independent assistance client")
        self.client = client
        client.boundary_provider, client.vr = boundary_provider, vr

    def control_observation(self, observation, execution_domain):
        if self.client.fatal_error:
            raise ValueError(self.client.fatal_error)
        if execution_domain != "real":
            raise ValueError("Dense H8 execution domain must be real")
        self.client.observe(observation)
