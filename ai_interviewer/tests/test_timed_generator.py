import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_interviewer.timed_generator import TimedGenerator


class TimedGeneratorTests(unittest.TestCase):
    def test_fast_model(self):
        class Fast:
            def generate(self, messages, max_new_tokens):
                return 'ok'
        self.assertEqual(TimedGenerator(Fast()).generate([], 10), 'ok')

    def test_timeout_prevents_concurrent_generation(self):
        release = threading.Event()
        finished = threading.Event()
        class Slow:
            def generate(self, messages, max_new_tokens):
                release.wait(2)
                finished.set()
                return 'done'
        generator = TimedGenerator(Slow(), timeout=0.01)
        try:
            with self.assertRaises(TimeoutError):
                generator.generate([], 10)
            with self.assertRaises(TimeoutError):
                generator.generate([], 10)
        finally:
            release.set()
            self.assertTrue(finished.wait(2))

    def test_invalid_timeout(self):
        for timeout in (0, -1, 18, float('nan')):
            with self.assertRaises(ValueError):
                TimedGenerator(None, timeout)
