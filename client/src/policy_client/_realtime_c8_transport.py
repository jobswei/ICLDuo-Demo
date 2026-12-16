"""The stable C8 RPC and source-image preparation, shared by algorithm adapters."""
import copy
import logging
import time
from openpi_client import msgpack_numpy
from policy_client.base import PolicyRequestError
logger=logging.getLogger(__name__)


class RealtimeC8Transport:

    def _exchange(self, payload):
            queued = time.perf_counter()
            timings = dict(operation=payload['operation'])
            self.last_rpc_timings = timings
            acquired = False

            try:
                acquired = self._wire_lock.acquire()
                admitted = time.perf_counter()
                timings['lock_wait_ms'] = (admitted-queued)*1000
                wire = self._packer.pack(payload)
                packed = time.perf_counter()
                timings['pack_ms'] = (packed-admitted)*1000
                self._ws.send(wire)
                sent = time.perf_counter()
                timings['send_ms'] = (sent-packed)*1000
                try:
                    raw = self._ws.recv(timeout=30.)
                finally:
                    timings['wait_reply_ms'] = (time.perf_counter()-sent)*1000
                received = time.perf_counter()
                result = msgpack_numpy.unpackb(raw)
                timings['unpack_ms'] = (time.perf_counter()-received)*1000
                if not isinstance(result, dict) or 'error' in result:
                    raise ValueError('C8 request rejected: '+repr(result))
                timings['server'] = result.get('server_rpc_timings')
                timings['server_inference'] = {k:v for k,v in result.items() if k.startswith('timing_')}
                if payload['operation'] in ('generate', 'select'):
                    result['client_timings'] = timings
                return result
            except Exception as error:
                timings['error'] = repr(error)
                self.fatal_error = repr(error)
                # A timed-out reply cannot be reused as the next request's reply.
                # Close the stream; server cleanup releases its motion lease.
                self._ws.close_socket()
                raise PolicyRequestError('Two-phase C8 transport failed: '+str(error)) from error
            finally:
                timings['total_ms'] = (time.perf_counter()-queued)*1000
                if acquired:
                    self._wire_lock.release()
                if payload['operation'] in ('generate', 'select') or 'error' in timings:
                    logger.info('[C8_RPC_PHASES] %s', timings)

    def _materialize(self, frame):
            started=time.perf_counter()
            try:
                frame = copy.deepcopy(frame)
                if self.observation_preprocessor is None:
                    if frame['observation'].get('_residual_deferred_images'):
                        raise ValueError('deferred camera input needs the explicit EVA source preprocessor')
                else:
                    frame['observation'] = self.observation_preprocessor(frame['observation'])
                return frame
            finally:
                self.last_materialize_ms=(time.perf_counter()-started)*1000
                logger.info('[C8_IMAGE_PHASES] source_step=%s capture_time=%s materialize_ms=%.3f',
                            frame['frame_index'],frame['capture_time'],self.last_materialize_ms)
