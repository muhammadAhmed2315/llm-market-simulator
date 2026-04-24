from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NewsEvent:
    """
    A single exogenous news shock.

    News is the only source of new information about the fundamental in the model:
    the gap between consecutive news events (in ticks) is drawn from a Poisson
    distribution with mean `LAMBDA_NEWS`, and the magnitude from a Gaussian
    `N(MU_NEWS, SIGMA_NEWS)`. Each fundamental agent then perturbs the shared shock
    by its own Gaussian noise before applying it to p_f, so agents disagree on the
    interpretation of the same headline.

    Attributes
    ----------
    time : int
        Simulation timestep at which the news occurs.
    value : float
        Signed magnitude of the shock; positive pushes p_f up, negative pushes it down.
    """

    time: int
    value: float
