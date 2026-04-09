"""Streaming model of redshift-space distortions.

Implements the streaming model (Scoccimarro 2004; Reid & White 2011):

    1 + xi^s(s_perp, s_par) = aH * int [1 + xi(r)] P(v_los | r_perp, r_par) dy

"""

from .model import StreamingModel

__all__ = ["StreamingModel"]
