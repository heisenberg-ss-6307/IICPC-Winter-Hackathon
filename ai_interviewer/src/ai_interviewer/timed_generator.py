"""Bound the wait for a model without running concurrent generations."""
import math
import queue
import threading


class TimedGenerator:
    def __init__(self, model, timeout=14.0):
        if not math.isfinite(timeout) or not 0 < timeout <= 17:
            raise ValueError('Generation timeout must be in (0, 17] seconds')
        self.model = model
        self.timeout = timeout
        self._busy = threading.Lock()

    def generate(self, messages, max_new_tokens):
        if not self._busy.acquire(blocking=False):
            raise TimeoutError('Previous generation is still running')
        result = queue.Queue(maxsize=1)

        def work():
            try:
                result.put((True, self.model.generate(messages, max_new_tokens=max_new_tokens)))
            except Exception as exc:
                result.put((False, exc))
            finally:
                self._busy.release()

        try:
            threading.Thread(target=work, daemon=True).start()
        except BaseException:
            self._busy.release()
            raise
        try:
            ok, value = result.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise TimeoutError('Model generation exceeded the time budget') from exc
        if not ok:
            raise value
        return value
