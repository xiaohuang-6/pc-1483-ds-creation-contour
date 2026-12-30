"""Master deterministic verification runner for PC-1483.

Flags:
  --write-manifest : regenerate manifest.json after running checks
  --skip-compute   : verify existing data/*.json without re-running T1-T5

Refuses optimized Python (-O / PYTHONOPTIMIZE) with exit code 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_qc import DATA_DIR, REPO_ROOT, refuse_optimized_python, write_json_deterministic  # noqa: E402

refuse_optimized_python()

MANIFEST_EXCLUDE_NAMES = {"manifest.json", "check_output.txt"}
MANIFEST_EXCLUDE_PREFIXES = (".git/", "cpp/qc_check")
LEAK_PATTERNS = [
    r"/global/homes/",
    r"/pscratch/",
    r"answer_keys",
    r"OPENPHYSICS-BENCH CANARY",
    r"f7db0867-a372-446c-8e93-2ede7d987d52",
    r"ghp_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
]


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def _iter_repo_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if any(rel.startswith(pref) for pref in MANIFEST_EXCLUDE_PREFIXES):
            continue
        if p.name in MANIFEST_EXCLUDE_NAMES:
            continue
        if rel.endswith((".pyc", ".pyo")) or "__pycache__" in rel.split("/"):
            continue
        files.append(p)
    return files


def _count_pyc() -> int:
    cnt = 0
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.suffix in {".pyc", ".pyo"} or p.name == "__pycache__":
            cnt += 1
    return cnt


def _scan_leaks() -> list[str]:
    hits: list[str] = []
    regs = [re.compile(pat) for pat in LEAK_PATTERNS]
    for p in _iter_repo_files():
        if p.name == "check_all.py":
            # Skip regex definition source lines themselves
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        rel = p.relative_to(REPO_ROOT).as_posix()
        for pat, rx in zip(LEAK_PATTERNS, regs):
            if rx.search(txt):
                hits.append(f"{rel}:{pat}")
    return hits


def _run_py(script: str) -> str:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    p = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_DIR / script)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return p.stdout.strip()


def _run_cpp_crosscheck() -> dict[str, str]:
    cpp_src = REPO_ROOT / "cpp" / "qc_check.cpp"
    with tempfile.TemporaryDirectory() as tmp:
        bin_path = pathlib.Path(tmp) / "qc_check"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(bin_path), str(cpp_src), "-lm"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        p = subprocess.run([str(bin_path)], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    kv: dict[str, str] = {}
    for line in p.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    assert kv.get("CPP_CHECK") == "PASS", f"C++ check did not pass: {kv}"
    return kv


def _write_manifest() -> dict[str, object]:
    files_map: dict[str, dict[str, object]] = {}
    for p in _iter_repo_files():
        rel = p.relative_to(REPO_ROOT).as_posix()
        files_map[rel] = {"sha256": _sha256(p), "size": p.stat().st_size}
    manifest = {"schema": "pc1483_manifest_v1", "file_count": len(files_map), "files": files_map}
    write_json_deterministic(REPO_ROOT / "manifest.json", manifest)
    return manifest


def _verify_manifest() -> int:
    mf_path = REPO_ROOT / "manifest.json"
    if not mf_path.is_file():
        raise AssertionError("manifest.json missing")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    files_map = mf["files"]
    for rel, info in files_map.items():
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing manifest file: {rel}"
        actual_sha = _sha256(p)
        assert actual_sha == info["sha256"], f"SHA mismatch for {rel}: {actual_sha} != {info['sha256']}"
        assert p.stat().st_size == info["size"], f"Size mismatch for {rel}"
    # Also ensure no unlisted repo files snuck in (excluding check_output.txt and manifest.json)
    actual_rels = {p.relative_to(REPO_ROOT).as_posix() for p in _iter_repo_files()}
    extra = sorted(actual_rels - set(files_map.keys()))
    assert not extra, f"Unlisted files not in manifest: {extra}"
    return len(files_map)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--skip-compute", action="store_true")
    args = ap.parse_args()

    lines: list[str] = []
    if not args.skip_compute:
        for s in (
            "prove_theorem_1.py",
            "prove_theorem_2.py",
            "prove_theorem_3.py",
            "prove_theorem_4.py",
            "prove_theorem_5.py",
            "audit_literature.py",
        ):
            out = _run_py(s)
            lines.append(out)
            print(out)

    cpp_kv = _run_cpp_crosscheck()
    cpp_line = (
        f"CPP OK: T1_ERR={cpp_kv['T1_ERR']} T2_ERR={cpp_kv['T2_ERR']} "
        f"T3_ERR={cpp_kv['T3_ERR']} T4_ERR={cpp_kv['T4_ERR']} T5_ERR={cpp_kv['T5_ERR']} "
        f"MAX_ERR={cpp_kv['CPP_MAX_ERR']}"
    )
    lines.append(cpp_line)
    print(cpp_line)

    # Cross-check C++17 numerical values against Python 80-dps JSON outputs!
    t1 = json.loads((DATA_DIR / "results_t1.json").read_text(encoding="utf-8"))
    t3 = json.loads((DATA_DIR / "results_t3.json").read_text(encoding="utf-8"))
    gc_re, gc_im = [float(x) for x in cpp_kv["T1_G_CAUSAL"].split(",")]
    py_gc_re = float(t1["exact_airy_propagators"]["G_causal_quad"]["re"])
    py_gc_im = float(t1["exact_airy_propagators"]["G_causal_quad"]["im"])
    gc_diff = ((gc_re - py_gc_re) ** 2 + (gc_im - py_gc_im) ** 2) ** 0.5
    gc_rel = gc_diff / ((py_gc_re**2 + py_gc_im**2) ** 0.5)
    assert gc_rel < 1e-11, f"C++ vs Arb G_causal mismatch: {gc_rel}"
    gl_re, gl_im = [float(x) for x in cpp_kv["T1_G_LHP0"].split(",")]
    py_gl_re = float(json.loads((DATA_DIR / "results_t2.json").read_text(encoding="utf-8"))["lhp_open_question"]["theta_scan"][4]["G_LHP"]["re"])
    py_gl_im = float(json.loads((DATA_DIR / "results_t2.json").read_text(encoding="utf-8"))["lhp_open_question"]["theta_scan"][4]["G_LHP"]["im"])
    gl_rel = (((gl_re - py_gl_re) ** 2 + (gl_im - py_gl_im) ** 2) ** 0.5) / ((py_gl_re**2 + py_gl_im**2) ** 0.5)
    assert gl_rel < 1e-11, f"C++ vs Arb G_LHP0 mismatch: {gl_rel}"
    r10_py = float([x for x in t3["robin"]["nogo_table"] if x["X2_H2sq_q1"] == "10.0"][0]["r_max_S2_over_S1"])
    r10_rel = abs(float(cpp_kv["T3_RMAX_X2_10"]) - r10_py) / r10_py
    assert r10_rel < 1e-14, f"C++ vs Arb r_max(X2=10) mismatch: {r10_rel}"
    t5 = json.loads((DATA_DIR / "results_t5.json").read_text(encoding="utf-8"))
    mix_py = float(t3["robin"]["mixed_regime_example"]["ln_J1_over_J2_mixed_if_N1_dominates"])
    mix_t5 = float(t5["etw_and_cdl"]["mixed_Robin_params_T3_S2_over_S1_16"]["ln_rJ_mixed"])
    mix_rel = abs(float(cpp_kv["T3_MIXED_LN_R"]) - mix_py) / mix_py
    mix_t5_rel = abs(mix_t5 - mix_py) / mix_py
    assert mix_rel < 1e-14, f"C++ vs mpmath T3 mixed ln_r mismatch: {mix_rel}"
    assert mix_t5_rel < 1e-15, f"T5 vs T3 mixed ln_r mismatch: {mix_t5_rel}"
    t2 = json.loads((DATA_DIR / "results_t2.json").read_text(encoding="utf-8"))
    gx1_re, gx1_im = [float(x) for x in cpp_kv["T2_GX1"].split(",")]
    py_gx1_re = float(t2["gamma0_resurgence"]["G_x1_thimble"]["re"])
    py_gx1_im = float(t2["gamma0_resurgence"]["G_x1_thimble"]["im"])
    gx1_rel = (((gx1_re - py_gx1_re) ** 2 + (gx1_im - py_gx1_im) ** 2) ** 0.5) / ((py_gx1_re**2 + py_gx1_im**2) ** 0.5)
    assert gx1_rel < 1e-12, f"C++ vs Arb G_x1 mismatch: {gx1_rel}"
    xcheck_line = f"CROSSCHECK OK: G_causal_rel={gc_rel:.3e} G_LHP0_rel={gl_rel:.3e} G_x1_rel={gx1_rel:.3e} r_max10_rel={r10_rel:.3e} mixed_lnr_rel={mix_rel:.3e}"
    lines.append(xcheck_line)
    print(xcheck_line)

    tamper_out = _run_py("tamper_test.py")
    lines.append(tamper_out)
    print(tamper_out)

    aud = json.loads((DATA_DIR / "audit_report.json").read_text(encoding="utf-8"))
    tamp = json.loads((DATA_DIR / "tamper_report.json").read_text(encoding="utf-8"))
    summary = {
        "problem": "PC-1483",
        "dps": 80,
        "cpp_max_err": cpp_kv["CPP_MAX_ERR"],
        "crosscheck_G_causal_rel": f"{gc_rel:.3e}",
        "crosscheck_G_LHP0_rel": f"{gl_rel:.3e}",
        "crosscheck_G_x1_rel": f"{gx1_rel:.3e}",
        "crosscheck_r_max10_rel": f"{r10_rel:.3e}",
        "crosscheck_mixed_lnr_rel": f"{mix_rel:.3e}",
        "audit_checked": aud["checked_by_calculation_count"],
        "audit_flagged": aud["flagged_count"],
        "audit_flagged_ids": aud["flagged_ids"],
        "audit_manual": aud["manual_reading_only_count"],
        "tamper_passed": tamp["passed"],
        "tamper_total": tamp["total"],
    }
    write_json_deterministic(REPO_ROOT / "summary.json", summary)

    pyc_cnt = _count_pyc()
    leak_hits = _scan_leaks()
    assert pyc_cnt == 0, f"PYC files found: {pyc_cnt}"
    assert not leak_hits, f"Leak hits found: {leak_hits}"

    if args.write_manifest:
        mf = _write_manifest()
        mf_cnt = mf["file_count"]
    else:
        mf_cnt = _verify_manifest()

    hygiene_line = f"MANIFEST={mf_cnt} PYC_COUNT={pyc_cnt} LEAK_HITS={len(leak_hits)}"
    lines.append(hygiene_line)
    lines.append("GATE_FINAL=PASS")
    print(hygiene_line)
    print("GATE_FINAL=PASS")
    (REPO_ROOT / "check_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
