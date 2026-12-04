"""Streaming model of redshift-space distortions.

Implements the streaming model (Scoccimarro 2004; Reid & White 2011):

    1 + xi^s(s_perp, s_par) = aH * int [1 + xi(r)] P(v_los | r_perp, r_par) dy

"""

from .model import StreamingModel
from .physics.cosmology import Cosmology
from .physics.real_space import TabulatedXi, LinearTheoryXi, HalofitXi
from .physics.pairwise_velocity import TabulatedMoments
from .physics.velocity_pdf import (
    GaussianPDF,
    SkewTPDF,
    NormInvGaussPDF,
    NIGPDF,  # former name of NormInvGaussPDF, kept for existing scripts
    GeneralizedHyperbolicPDF,
    TabulatedGHPDF,
)
from .numerics.extrapolation import extend_table

__all__ = [
    "StreamingModel",
    "Cosmology",
    "TabulatedXi",
    "LinearTheoryXi",
    "HalofitXi",
    "TabulatedMoments",
    "GaussianPDF",
    "SkewTPDF",
    "NormInvGaussPDF",
    "NIGPDF",
    "GeneralizedHyperbolicPDF",
    "TabulatedGHPDF",
    "extend_table",
]
