"""V14: Shared Parameter Realizability diagnostics (exploratory).

V13-A showed output-space low-rank sharedness does not track H1 harm.
V14 asks whether a single shared parameter update can jointly realize
teacher embedding corrections: R_param = ||Jp* - ΔZ|| / ||ΔZ|| style residual.
"""

__version__ = "0.1.0"
METHOD_NAME = "Shared-Parameter-Realizability"
