"""Không chạy đồng thời hai yêu cầu trên cùng CUDA InferenceSession."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from models import onnx_session


def test_cuda_runner_serializes_model_calls():
    ready = threading.Barrier(2)
    active = threading.Lock()

    class Session:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def run(self, sample):
            assert active.acquire(blocking=False)
            try:
                time.sleep(.1)
                return sample
            finally:
                active.release()

    run = onnx_session.runner(Session())

    def request(sample):
        ready.wait(timeout=3)
        return run(sample)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(request, (1, 2))) == [1, 2]
