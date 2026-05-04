from __future__ import annotations

from collections import deque
from typing import Optional

class LabelStabilizer:
    def __init__(self, window: int, switch_streak: int, switch_ratio: float):
        self.window = max(int(window), 1)
        self.switch_streak = max(int(switch_streak), 1)
        self.switch_ratio = float(switch_ratio)
        self._history: deque[str] = deque(maxlen=self.window)
        self._stable: Optional[str] = None

    def update(self, raw_label: str) -> str:
        lbl = (raw_label or "unknown").lower()
        self._history.append(lbl)

        if self._stable is None:
            self._stable = lbl
            return self._stable

        if lbl == self._stable:
            return self._stable

        # Check consecutive streak from the tail.
        streak = 0
        for item in reversed(self._history):
            if item == lbl:
                streak += 1
            else:
                break

        ratio = self._history.count(lbl) / len(self._history)

        if streak >= self.switch_streak or ratio >= self.switch_ratio:
            self._stable = lbl

        return self._stable
