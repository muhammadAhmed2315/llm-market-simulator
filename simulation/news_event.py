from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NewsEvent:
    """
    Represents a single news occurrence.

    Attributes
    ----------
    time : int
        Simulation timestep at which the news occurs.
    value : float
        Magnitude or signal of the event.
    """

    time: int
    value: float
