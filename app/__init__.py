"""ManKas - clean, prepare and score datasets for machine learning."""
import os

# Maths threads sleep instead of spinning, so the window stays smooth while models are tested.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

__version__ = "1.0.0"
