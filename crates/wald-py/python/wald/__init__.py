"""wald: Anytime-valid betting e-processes and sequential test supermartingales."""

from ._wald import (
    AuditStatus,
    DetectorStatus,
    EProcess,
    LazyEProcess,
    ResettingEProcess,
    ShiryaevRobertsDetector,
    TwoSampleEProcess,
    ebh_discoveries,
    merge_e_values,
)

__version__ = "0.4.2"

__all__ = [
    "AuditStatus",
    "DetectorStatus",
    "EProcess",
    "LazyEProcess",
    "ResettingEProcess",
    "ShiryaevRobertsDetector",
    "TwoSampleEProcess",
    "ebh_discoveries",
    "merge_e_values",
]
