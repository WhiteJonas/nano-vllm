"""Bounded daemon worker for CPU MLP prediction; timeout never joins a stuck head."""
from concurrent.futures import Future, TimeoutError
from queue import Queue, Full
from threading import Thread
import time


class AsyncHead:
    def __init__(self, predict, capacity=8):
        self.predict = predict
        self.queue = Queue(maxsize=capacity)
        Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            feature, future = self.queue.get()
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(self.predict(feature))
                except Exception as error:
                    future.set_exception(error)
            self.queue.task_done()

    def submit(self, feature):
        future = Future()
        try:
            self.queue.put_nowait((feature, future))
        except Full:
            future.set_exception(RuntimeError('Prediction queue full'))
        return future


def await_prediction(future, deadline):
    try:
        return future.result(timeout=max(0, deadline - time.perf_counter())), 'ready'
    except TimeoutError:
        future.cancel()
        return None, 'timeout'
    except Exception:
        return None, 'error'
