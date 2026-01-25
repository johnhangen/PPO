from dataclasses import dataclass


@dataclass
class Observation:
    observation: any
    reward: float
    terminated: bool
    truncated: bool
    info: dict        