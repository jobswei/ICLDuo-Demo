"""RTC stitching scheduled by executed source steps for offline-initialized Q.

Keeps the ordinary RTC presets unchanged. Full chunks stay in the executor;
H=8 concerns the critic window, never a crop of the 50-step returned chunk.
"""
from __future__ import annotations
import dataclasses
import logging
from core.registry import STRATEGY_REGISTRY
from strategy.base_strategy import BackgroundLoopInferStrategy

logger=logging.getLogger(__name__)


@STRATEGY_REGISTRY.register('ResidualRtcInferStrategy')
@dataclasses.dataclass
class ResidualRtcInferStrategy(BackgroundLoopInferStrategy):
    is_residual_strategy = True
    latency_k: int = 5
    inference_rate: float = 1.875
    integration_mode: str = 'stitching'

    def __post_init__(self):
        if self.integration_mode!='stitching' or self.execute_horizon is not None:
            raise ValueError('first residual online profile requires stitching and the full returned chunk')
        self.client=None
        super().__post_init__()

    def bind_residual(self,client,boundary_provider):
        if not hasattr(client,'execution'):raise ValueError('ResidualRtcInferStrategy requires online_residual policy backend')
        if self.latency_k!=client.execution.delay:raise ValueError('RTC delay differs from the server contract')
        self.client=client;client.boundary_provider=boundary_provider
        # Warmup predictions are unlabelled base-only proposals, not real replay.
        seed=[]
        while self._smooth_buffer.has_actions():seed.append(self._smooth_buffer.pop_next_action())
        if seed:client.execution.seed(seed)
        else:raise ValueError('residual RTC requires at least one fresh base warmup chunk')

    def prepare_warmup_chunk(self,prompt,fetch_chunk):
        return self.install_warmup_chunk(fetch_chunk(prompt,None))

    def install_warmup_chunk(self,chunk):
        """Install an already received full base plan without doing any IO."""
        chunk=self._crop_chunk(chunk)
        self._smooth_buffer.reset()
        self._smooth_buffer.integrate_new_chunk(chunk,max_k=0)
        return chunk

    def control_observation(self,observation,execution_domain):
        if self.client is None:raise ValueError('residual execution client not bound')
        if self.client.fatal_error:raise ValueError('residual connection failed; reconnect before resuming')
        if execution_domain!=self.client.execution_domain:raise ValueError('real/SIM execution domain mismatch')
        return self.client.execution.observe(observation,observation['_residual_capture_time'],
            only_base=self.client.only_base,learn_enabled=self.client.learner_events_enabled)

    def published_action(self,actual):
        self.client.published_action(actual)

    def pop_next_action(self):
        if self.client is None:return None
        return self.client.execution.pop()

    def _inference_loop(self,generation,prompt,fetch_chunk,get_observation):
        while not self._stop_event.is_set() and generation==self._generation:
            request=self.client.execution.next_request()
            if request is None:
                self._stop_event.wait(.002);continue
            try:
                fetch_chunk(prompt,request)  # native client installs at the reserved absolute handover step
            except Exception:
                logger.exception('residual request failed; retain the previous plan, leave this window unlabelled')

    def reset(self):
        super().reset()
        if getattr(self,'client',None) is not None:self.client.execution.reset(new_episode=False)
