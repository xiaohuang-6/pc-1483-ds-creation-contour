"""Shared high-precision Arb / mpmath / SymPy utilities for PC-1483.

Refuses optimized Python execution (-O / PYTHONOPTIMIZE) with exit code 2.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys


def refuse_optimized_python() -> None:
    if (not __debug__) or bool(os.environ.get("PYTHONOPTIMIZE", "")):
        sys.stderr.write(
            "ERROR: Optimized Python (-O or PYTHONOPTIMIZE) is refused.\n"
        )
        raise SystemExit(2)


refuse_optimized_python()

import flint  # noqa: E402
import mpmath  # noqa: E402

DPS = 80
ARB_PREC = 300  # ~90 decimal digits binary precision

flint.ctx.dps = DPS
mpmath.mp.dps = DPS

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def arb_to_str(x: flint.arb, digits: int = 35) -> str:
    return x.str(digits, radius=False)


def acb_to_dict(z: flint.acb, digits: int = 35) -> dict[str, str]:
    return {
        "re": z.real.str(digits, radius=False),
        "im": z.imag.str(digits, radius=False),
        "re_rad": z.real.rad().str(6),
        "im_rad": z.imag.rad().str(6),
    }


def arb_to_ball(x: flint.arb, digits: int = 35) -> dict[str, str]:
    return {
        "mid": x.str(digits, radius=False),
        "rad": x.rad().str(6),
    }


def arb_log10(x: flint.arb) -> flint.arb:
    return x.log() / flint.arb(10).log()


def assert_arb_close(
    a: flint.arb, b: flint.arb, tol: str = "1e-60", label: str = ""
) -> flint.arb:
    diff = abs(a - b)
    t = flint.arb(tol)
    if not (diff.upper() < t):
        raise AssertionError(
            f"Arb mismatch {label}: |a-b| <= {diff.upper()} >= {tol}"
        )
    return diff


def assert_acb_close(
    a: flint.acb, b: flint.acb, tol: str = "1e-60", label: str = ""
) -> flint.arb:
    diff = abs(a - b)
    t = flint.arb(tol)
    if not (diff.upper() < t):
        raise AssertionError(
            f"Acb mismatch {label}: |a-b| <= {diff.upper()} >= {tol}"
        )
    return diff


def assert_arb_contains_zero(x: flint.arb, label: str = "") -> None:
    if not x.contains(0):
        raise AssertionError(f"Arb enclosure does not contain 0 ({label}): {x}")


def assert_acb_contains_zero(z: flint.acb, label: str = "") -> None:
    if not (z.real.contains(0) and z.imag.contains(0)):
        raise AssertionError(f"Acb enclosure does not contain 0 ({label}): {z}")


def mpc_to_acb(z: mpmath.mpc) -> flint.acb:
    return flint.acb(
        flint.arb(mpmath.nstr(z.real, DPS + 10)),
        flint.arb(mpmath.nstr(z.imag, DPS + 10)),
    )


def mpf_to_arb(x: mpmath.mpf) -> flint.arb:
    return flint.arb(mpmath.nstr(x, DPS + 10))


def write_json_deterministic(path: pathlib.Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def mp_airy_out(z: mpmath.mpc) -> mpmath.mpc:
    """Outgoing Vilenkin Airy combination Ai(z) + i*Bi(z)."""
    return mpmath.airyai(z) + 1j * mpmath.airybi(z)
