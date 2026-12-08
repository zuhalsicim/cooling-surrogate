# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cooling_surrogate import conservation_gate as cg

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "cooling_surrogate" / "conservation_gate.py"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_conserved_drift_pass_and_fail_and_worst_step() -> None:
    report = cg.audit_payload({"conserved": {"energy": [100.0, 99.5, 98.0, 99.0], "charge": [-50.0, -50.25]}})
    assert math.isclose(report.max_conservation_drift, 0.02)
    energy = report.conserved[0]
    assert energy.step_count == 4
    assert energy.baseline == 100.0
    assert math.isclose(energy.max_abs_drift, 2.0)
    assert math.isclose(energy.max_rel_drift, 0.02)
    assert energy.worst_step == 2
    assert math.isclose(report.conserved[1].max_rel_drift, 0.005)

    assert cg.evaluate_gate(report, max_conservation_drift=0.025).passed is True
    failed = cg.evaluate_gate(report, max_conservation_drift=0.01)
    assert failed.passed is False
    assert failed.status == "fail"
    assert any("conserved:energy" in msg for msg in failed.violations)


def test_conserved_zero_baseline_and_single_step() -> None:
    zero_exact = cg.audit_payload({"conserved": {"momentum": [0.0, 0.0, 0.0], "single": [7.5]}})
    assert zero_exact.max_conservation_drift == 0.0
    assert cg.evaluate_gate(zero_exact).passed is True

    zero_drift = cg.audit_payload({"conserved": {"momentum": [0.0, 0.0, 1e-4]}})
    assert math.isinf(zero_drift.max_conservation_drift)
    assert zero_drift.conserved[0].worst_step == 2
    assert math.isclose(zero_drift.conserved[0].max_abs_drift, 1e-4)
    verdict = cg.evaluate_gate(zero_drift, max_conservation_drift=0.01)
    assert verdict.passed is False


def test_bounds_min_max_half_open_and_thresholds() -> None:
    report = cg.audit_payload(
        {
            "bounds": [
                {"name": "temp_c", "values": [40.0, 100.0, 230.0], "min": 40.0, "max": 230.0},
                {"name": "density", "values": [0.0, 1.2, -0.5], "min": 0.0, "max": None},
                {"name": "mach", "values": [0.2, 0.9, 1.25], "max": 1.0},
            ]
        }
    )
    assert report.bound_violations == 2
    assert math.isclose(report.worst_bound_violation, 0.5)
    assert report.bounds[0].violation_count == 0
    assert report.bounds[1].violation_count == 1
    assert report.bounds[2].violation_count == 1

    assert cg.evaluate_gate(report, max_bound_violations=2).passed is True
    failed = cg.evaluate_gate(report, max_bound_violations=1)
    assert failed.passed is False
    assert any("density=1" in msg and "mach=1" in msg for msg in failed.violations)


def test_symmetry_exact_nonzero_and_zero_norm() -> None:
    report = cg.audit_payload(
        {
            "symmetry": [
                {"name": "exact", "original": [3.0, 4.0], "transformed": [3.0, 4.0]},
                {"name": "perturbed", "original": [3.0, 4.0], "transformed": [3.0, 4.5]},
            ]
        }
    )
    assert report.symmetry[0].relative_l2_error == 0.0
    assert math.isclose(report.symmetry[1].l2_residual, 0.5)
    assert math.isclose(report.symmetry[1].relative_l2_error, 0.1)
    assert math.isclose(report.max_symmetry_error, 0.1)

    zero_ok = cg.audit_payload({"symmetry": [{"name": "zeros", "original": [0.0, 0.0], "transformed": [0.0, 0.0]}]})
    assert zero_ok.max_symmetry_error == 0.0
    assert cg.evaluate_gate(zero_ok).passed is True

    zero_bad = cg.audit_payload({"symmetry": [{"name": "zeros", "original": [0.0, 0.0], "transformed": [0.0, 0.25]}]})
    assert math.isinf(zero_bad.max_symmetry_error)
    assert cg.evaluate_gate(zero_bad).passed is False


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"conserved": {}, "bounds": [], "symmetry": []},
        {"conserved": [1.0, 2.0]},
        {"conserved": {"": [1.0, 2.0]}},
        {"conserved": {"e": []}},
        {"conserved": {"e": [True, 1.0]}},
        {"conserved": {"e": [1.0, float("nan")]}},
        {"conserved": {"e": [1.0, float("inf")]}},
        {"conserved": {"e": "123"}},
        {"bounds": "not-a-list"},
        {"bounds": ["not-an-object"]},
        {"bounds": [{"name": "x", "values": [1.0]}]},
        {"bounds": [{"name": "x", "values": [1.0], "min": 5.0, "max": 2.0}]},
        {"bounds": [{"name": "x", "values": [False], "min": 0.0}]},
        {"bounds": [{"name": "x", "values": [1.0], "min": True}]},
        {"bounds": [{"name": "x", "values": [], "min": 0.0}]},
        {"symmetry": "not-a-list"},
        {"symmetry": [123]},
        {"symmetry": [{"name": "s", "original": [1.0, 2.0], "transformed": [1.0]}]},
        {"symmetry": [{"name": "s", "original": [1.0], "transformed": [True]}]},
        {"symmetry": [{"name": " ", "original": [1.0], "transformed": [1.0]}]},
    ],
)
def test_malformed_payloads_raise_value_error(bad_payload: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        cg.audit_payload(bad_payload)


def test_invalid_thresholds_raise_value_error() -> None:
    report = cg.audit_payload({"conserved": {"energy": [10.0, 10.0]}})
    with pytest.raises(ValueError):
        cg.evaluate_gate(report, max_conservation_drift=-0.01)
    with pytest.raises(ValueError):
        cg.evaluate_gate(report, max_conservation_drift=float("nan"))
    with pytest.raises(ValueError):
        cg.evaluate_gate(report, max_bound_violations=-1)
    with pytest.raises(ValueError):
        cg.evaluate_gate(report, max_bound_violations=True)
    with pytest.raises(ValueError):
        cg.evaluate_gate(report, max_symmetry_error=-0.1)


def test_cli_demo_default_warn_and_strict_fail(capsys: pytest.CaptureFixture[str]) -> None:
    rc_default = cg.main(["--demo", "--json"])
    assert rc_default == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "fail"
    assert data["passed"] is False
    assert data["max_conservation_drift"] > 0.01
    assert data["bound_violations"] > 0
    assert data["max_symmetry_error"] > 0.01

    rc_strict = cg.main(["--demo", "--fail-on-violation"])
    assert rc_strict == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_audit_json_pass_fail_warn_and_inf_serialization(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pass_file = _write_json(
        tmp_path / "pass.json",
        {
            "conserved": {"energy": [100.0, 99.8]},
            "bounds": [{"name": "temp", "values": [50.0, 100.0], "min": 40.0, "max": 230.0}],
            "symmetry": [{"name": "mirror", "original": [1.0, 2.0], "transformed": [1.0, 2.0]}],
        },
    )
    assert cg.main(["--audit-json", str(pass_file)]) == 0
    assert "PASS" in capsys.readouterr().out

    inf_file = _write_json(
        tmp_path / "inf.json",
        {
            "conserved": {"net_flux": [0.0, 0.5]},
            "symmetry": [{"name": "zero_pair", "original": [0.0, 0.0], "transformed": [0.0, 1.0]}],
        },
    )
    assert cg.main(["--audit-json", str(inf_file), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "fail"
    assert out["max_conservation_drift"] == "inf"
    assert out["max_symmetry_error"] == "inf"
    assert out["conserved"][0]["max_rel_drift"] == "inf"
    assert out["symmetry"][0]["relative_l2_error"] == "inf"

    assert cg.main(["--audit-json", str(inf_file), "--warn-only"]) == 0
    assert "inf" in capsys.readouterr().out


def test_cli_rejects_bad_json_and_non_finite_literals(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"conserved": {"e": [1.0, NaN]}}', encoding="utf-8")
    assert cg.main(["--audit-json", str(nan_file)]) == 1
    assert "Error:" in capsys.readouterr().err

    list_file = tmp_path / "list.json"
    list_file.write_text("[1, 2, 3]", encoding="utf-8")
    assert cg.main(["--audit-json", str(list_file)]) == 1
    assert "Error:" in capsys.readouterr().err

    broken_file = tmp_path / "broken.json"
    broken_file.write_text("{not valid json", encoding="utf-8")
    assert cg.main(["--audit-json", str(broken_file)]) == 1
    assert "Error:" in capsys.readouterr().err

    assert cg.main(["--audit-json", str(tmp_path / "missing.json")]) == 1
    assert "Error:" in capsys.readouterr().err


def test_github_output_and_step_summary_and_unset_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert cg.main(["--demo", "--github-output", "--github-step-summary"]) == 0
    capsys.readouterr()

    gh_out = tmp_path / "gh_output.txt"
    gh_sum = tmp_path / "gh_summary.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_sum))

    audit_file = _write_json(
        tmp_path / "audit.json",
        {
            "conserved": {"energy|line\nbreak": [100.0, 90.0]},
            "bounds": [{"name": "temp", "values": [35.0], "min": 40.0, "max": 230.0}],
            "symmetry": [{"name": "sym", "original": [10.0, 0.0], "transformed": [9.5, 0.0]}],
        },
    )
    assert cg.main(["--audit-json", str(audit_file), "--warn-only", "--github-output", "--github-step-summary"]) == 0
    capsys.readouterr()

    output_lines = gh_out.read_text(encoding="utf-8").splitlines()
    kv = dict(line.split("=", 1) for line in output_lines)
    assert kv["status"] == "fail"
    assert kv["passed"] == "false"
    assert kv["max_conservation_drift"] == "0.100000"
    assert kv["bound_violations"] == "1"
    assert kv["max_symmetry_error"] == "0.050000"
    assert "\n" not in kv["summary"]
    assert len(output_lines) == 6

    summary_md = gh_sum.read_text(encoding="utf-8")
    assert "Physics Conservation Audit Gate: `FAIL`" in summary_md
    assert "energy\\|line break" in summary_md
    assert "Violations:" in summary_md


def test_isolated_stdlib_only_subprocess_execution(tmp_path: Path) -> None:
    proc_demo = subprocess.run(
        [sys.executable, "-I", str(SCRIPT_PATH), "--demo", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_demo.returncode == 0, proc_demo.stderr
    demo_payload = json.loads(proc_demo.stdout)
    assert demo_payload["status"] == "fail"
    assert demo_payload["passed"] is False

    pass_file = _write_json(
        tmp_path / "pass_isolated.json",
        {"conserved": {"mass": [1.0, 1.0]}, "bounds": [{"name": "p", "values": [0.5], "min": 0.0, "max": 1.0}]},
    )
    proc_pass = subprocess.run(
        [sys.executable, "-I", str(SCRIPT_PATH), "--audit-json", str(pass_file), "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_pass.returncode == 0, proc_pass.stderr
    assert json.loads(proc_pass.stdout)["passed"] is True


def test_large_finite_inputs_scale_safely_and_serialize_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    huge_file = _write_json(
        tmp_path / "huge.json",
        {
            "conserved": {"energy": [1.0e308, -1.0e308]},
            "bounds": [{"name": "field", "values": [-1.0e308], "min": 1.0e308}],
            "symmetry": [
                {"name": "large_pair", "original": [1.3e308, 1.3e308], "transformed": [1.3e308, 1.0e308]},
                {"name": "huge_diff", "original": [1.3e308, -1.3e308], "transformed": [-1.3e308, 1.3e308]},
            ],
        },
    )
    rc = cg.main(["--audit-json", str(huge_file), "--warn-only", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] is False
    assert math.isclose(data["conserved"][0]["max_rel_drift"], 2.0, rel_tol=1e-9)
    assert data["conserved"][0]["max_abs_drift"] == "inf"
    assert data["bounds"][0]["worst_violation"] == "inf"
    assert math.isclose(data["symmetry"][0]["relative_l2_error"], 0.3 / math.hypot(1.3, 1.3), rel_tol=1e-9)
    assert math.isclose(data["symmetry"][1]["relative_l2_error"], 2.0, rel_tol=1e-9)
    assert data["symmetry"][1]["l2_residual"] == "inf"


def test_human_formatter_sanitizes_embedded_newlines(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    injected = _write_json(
        tmp_path / "newline.json",
        {
            "conserved": {"energy\n::error::forged": [100.0, 90.0]},
            "bounds": [{"name": "temp\n::warning::forged", "values": [30.0], "min": 40.0}],
            "symmetry": [{"name": "sym\r\n::notice::forged", "original": [10.0], "transformed": [9.0]}],
        },
    )
    assert cg.main(["--audit-json", str(injected), "--warn-only"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert not any(line.lstrip().startswith("::") for line in lines)


def test_exact_default_threshold_equality_passes_strict_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exact_file = _write_json(
        tmp_path / "exact_threshold.json",
        {
            "conserved": {"energy": [100, 99]},
            "symmetry": [{"name": "exact_1pct", "original": [100], "transformed": [99]}],
        },
    )
    rc = cg.main(["--audit-json", str(exact_file), "--fail-on-violation", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] is True
    assert data["max_conservation_drift"] == 0.01
    assert data["max_symmetry_error"] == 0.01
