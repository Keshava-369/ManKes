"""Every algorithm ManKas offers. Importing the package fills the registry."""
from .base import INPUTS, REGISTRY, DataError  # noqa: F401
from . import supervised, trees  # noqa: F401
from . import unsupervised, association, semi, series, anomaly, recommenders, reinforcement, probabilistic  # noqa: F401
from . import deep, generative, nlp  # noqa: F401
