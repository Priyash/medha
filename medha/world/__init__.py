"""A synthetic world of invented facts for controlled experiments.

    facts.py    FactWorld: background facts, new facts, question templates, reading tasks
    skills.py   SkillWorld: named procedures (shift/reverse) that must generalise to unseen inputs
"""

from .facts import TEMPLATES, FactWorld, word
from .skills import PROCEDURES, SkillWorld, make_skill

__all__ = ["FactWorld", "TEMPLATES", "word", "SkillWorld", "make_skill", "PROCEDURES"]
