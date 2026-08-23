"""SCT-OPD (V13): Shared-Cone Transport for on-policy retrieval distillation.

V12 confirmatory artifacts are frozen. Do not rename V13 exploratory
results as V12 confirmation.
"""

__version__ = "0.1.0"
METHOD_NAME = "SCT-OPD"
LINEAGE = (
    "OPERA/V1 candidate-policy hypotheses failed; "
    "V12 established local absorption ≠ cross-slate transport (H1 PASS, H2 INCONCLUSIVE); "
    "V13 models shared geometry of teacher ranking corrections."
)
