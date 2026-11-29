"""Everything one write needs to share between its target, objective, replay policy and anchor."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..config import WriteConfig
from ..cortex import Cortex
from ..inference import Decoder


@dataclass
class WriteContext:
    model: Cortex             # the student: changes during the write
    teacher: Cortex           # frozen copy of the model from before the write
    student_extras: list      # fast weights active on the student (some may be trained)
    teacher_extras: list      # frozen copies of those, for the teacher
    cfg: WriteConfig
    rng: random.Random

    def __post_init__(self):
        self.student = Decoder(self.model)
        self.teacher_reader = Decoder(self.teacher)

    @property
    def device(self):
        return self.model.device

    @property
    def max_len(self) -> int:
        return self.model.cfg.max_len
