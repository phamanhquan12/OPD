"""V13 theoretical claim boundaries (not numeric gates)."""

from __future__ import annotations


def propositions() -> list[dict]:
    return [
        {
            "id": "T1",
            "statement": (
                "Each teacher preference a≻b on frozen docs induces a linear "
                "half-space (v_a - v_b)^T z > 0 in student query space."
            ),
        },
        {
            "id": "T2",
            "statement": (
                "rank(ΔZ)=r means every δ_i is a linear combination of r shared "
                "directions; this is output-space sharedness, not Jacobian image."
            ),
        },
        {
            "id": "T3",
            "statement": (
                "With fixed candidates/teacher scores, 1/2||ΔZ||_F^2 + λ_*||ΔZ||_* "
                "+ convex hinge is convex; Frobenius makes F strongly convex so "
                "the proximal-gradient fixed point is unique."
            ),
        },
        {
            "id": "BOUNDARY",
            "statement": (
                "Low output-space rank does NOT prove neural parameter-space "
                "realizability."
            ),
        },
    ]


def all_propositions() -> list[dict]:
    return propositions()
