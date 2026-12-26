"""Entry point for the IICPC harness --class option."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'ai_interviewer' / 'src'))
from ai_interviewer.harness_adapter import HumanCopilot


class Copilot(HumanCopilot):
    pass
