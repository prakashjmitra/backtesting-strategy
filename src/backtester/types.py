from dataclasses import dataclass


@dataclass
class Bar:
    date: str
    open: float
    close: float