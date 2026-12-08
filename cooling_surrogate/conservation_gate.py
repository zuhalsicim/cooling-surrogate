# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Pure-stdlib gate for conservation drift, physical bounds, and symmetry checks.

Checks serialized surrogate rollout quantities for conservation drift, physical
bounds, and symmetry or equivariance residuals using only the Python standard
library so it runs as a fast CLI check or GitHub Action without NumPy or PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ConservedReport:
    """Conservation drift summary for one scalar invariant across rollout steps."""

    name: str
    step_count: int
    baseline: float
    max_abs_drift: float
    max_rel_drift: float
    worst_step: int


@dataclass(frozen=True)
class BoundReport:
    """Out-of-bounds summary for one physical variable."""

    name: str
    total_count: int
    violation_count: int
    worst_violation: float
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class SymmetryReport:
    """Relative L2 symmetry or equivariance residual for one paired array."""

    name: str
    element_count: int
    l2_residual: float
    relative_l2_error: float


@dataclass(frozen=True)
class ConservationAuditReport:
    """Combined conservation, bounds, and symmetry audit metrics."""

    conserved: tuple[ConservedReport, ...]
    bounds: tuple[BoundReport, ...]
    symmetry: tuple[SymmetryReport, ...]
    max_conservation_drift: float
    bound_violations: int
    worst_bound_violation: float
    max_symmetry_error: float


@dataclass(frozen=True)
class GateResult:
    """Pass/fail verdict for a conservation audit against configured thresholds."""

    report: ConservationAuditReport
    passed: bool
    max_conservation_drift: float
    max_bound_violations: int
    max_symmetry_error: float
    violations: tuple[str, ...]

    @property
    def status(self) -> str:
        return "pass" if self.passed else "fail"

    def summary_line(self) -> str:
        r = self.report
        base = (
            f"{self.status}: "
            f"max_conservation_drift={_format_fixed(r.max_conservation_drift)} "
            f"bound_violations={r.bound_violations} "
            f"max_symmetry_error={_format_fixed(r.max_symmetry_error)}"
        )
        if self.violations:
            return f"{base} [{'; '.join(self.violations)}]"
        return base


def _format_fixed(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def _format_percent(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.4%}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return "nan"
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sanitize_single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def _md_escape(text: str) -> str:
    return _sanitize_single_line(text).replace("|", "\\|")


def _to_non_empty_name(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value.strip()


def _to_finite_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{context} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{context} must be finite, got {out!r}")
    return out


def _to_finite_sequence(seq: object, context: str) -> tuple[float, ...]:
    if isinstance(seq, (str, bytes, bytearray, Mapping)) or not isinstance(seq, Sequence):
        raise ValueError(f"{context} must be a sequence of numbers")
    if len(seq) == 0:
        raise ValueError(f"{context} must contain at least one value")
    return tuple(_to_finite_float(item, f"{context}[{idx}]") for idx, item in enumerate(seq))


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _validate_threshold_float(value: float, name: str) -> float:
    out = _to_finite_float(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


def _validate_threshold_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def audit_conserved(conserved: Mapping[str, Sequence[float]]) -> tuple[ConservedReport, ...]:
    """Audit relative and absolute drift for each conserved rollout quantity."""
    if not isinstance(conserved, Mapping):
        raise ValueError("'conserved' must be a mapping of quantity names to rollout sequences")
    reports: list[ConservedReport] = []
    for raw_name, raw_series in conserved.items():
        name = _to_non_empty_name(raw_name, "conserved quantity name")
        series = _to_finite_sequence(raw_series, f"conserved[{name!r}]")
        baseline = series[0]
        scale = max(abs(v) for v in series)
        max_abs_drift = 0.0
        max_rel_drift = 0.0
        worst_step = 0
        for step, val in enumerate(series):
            abs_drift = abs(val - baseline)
            if math.isfinite(abs_drift):
                rel_drift = _safe_ratio(abs_drift, abs(baseline))
            else:
                rel_drift = _safe_ratio(abs((val / scale) - (baseline / scale)), abs(baseline / scale))
            if rel_drift > max_rel_drift or (rel_drift == max_rel_drift and abs_drift > max_abs_drift):
                max_rel_drift = rel_drift
                max_abs_drift = abs_drift
                worst_step = step
        reports.append(
            ConservedReport(
                name=name,
                step_count=len(series),
                baseline=baseline,
                max_abs_drift=max_abs_drift,
                max_rel_drift=max_rel_drift,
                worst_step=worst_step,
            )
        )
    return tuple(reports)


def audit_bounds(bounds: Sequence[Mapping[str, Any]]) -> tuple[BoundReport, ...]:
    """Audit out-of-bounds counts and worst violations for each bounded field."""
    if isinstance(bounds, (str, bytes, bytearray, Mapping)) or not isinstance(bounds, Sequence):
        raise ValueError("'bounds' must be a list of bound check objects")
    reports: list[BoundReport] = []
    for idx, entry in enumerate(bounds):
        if not isinstance(entry, Mapping):
            raise ValueError(f"bounds[{idx}] must be an object")
        name = _to_non_empty_name(entry.get("name"), f"bounds[{idx}].name")
        values = _to_finite_sequence(entry.get("values"), f"bounds[{idx}].values")
        raw_min = entry.get("min")
        raw_max = entry.get("max")
        lower = None if raw_min is None else _to_finite_float(raw_min, f"bounds[{idx}].min")
        upper = None if raw_max is None else _to_finite_float(raw_max, f"bounds[{idx}].max")
        if lower is None and upper is None:
            raise ValueError(f"bounds[{idx}] ({name!r}) must specify at least one of 'min' or 'max'")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"bounds[{idx}] ({name!r}) has min ({lower}) greater than max ({upper})")

        violation_count = 0
        worst_violation = 0.0
        for val in values:
            below = (lower - val) if (lower is not None and val < lower) else 0.0
            above = (val - upper) if (upper is not None and val > upper) else 0.0
            margin = max(below, above)
            if margin > 0.0:
                violation_count += 1
                worst_violation = max(worst_violation, margin)
        reports.append(
            BoundReport(
                name=name,
                total_count=len(values),
                violation_count=violation_count,
                worst_violation=worst_violation,
                lower=lower,
                upper=upper,
            )
        )
    return tuple(reports)


def audit_symmetry(symmetry: Sequence[Mapping[str, Any]]) -> tuple[SymmetryReport, ...]:
    """Audit relative L2 symmetry or equivariance residuals for paired arrays."""
    if isinstance(symmetry, (str, bytes, bytearray, Mapping)) or not isinstance(symmetry, Sequence):
        raise ValueError("'symmetry' must be a list of symmetry check objects")
    reports: list[SymmetryReport] = []
    for idx, entry in enumerate(symmetry):
        if not isinstance(entry, Mapping):
            raise ValueError(f"symmetry[{idx}] must be an object")
        name = _to_non_empty_name(entry.get("name"), f"symmetry[{idx}].name")
        original = _to_finite_sequence(entry.get("original"), f"symmetry[{idx}].original")
        transformed = _to_finite_sequence(entry.get("transformed"), f"symmetry[{idx}].transformed")
        if len(original) != len(transformed):
            raise ValueError(
                f"symmetry[{idx}] ({name!r}) has mismatched lengths: "
                f"original has {len(original)}, transformed has {len(transformed)}"
            )
        orig_norm = math.hypot(*original)
        diff_norm = math.hypot(*(a - b for a, b in zip(original, transformed, strict=True)))
        if math.isfinite(orig_norm) and math.isfinite(diff_norm):
            relative_l2_error = _safe_ratio(diff_norm, orig_norm)
        else:
            scale = max(abs(v) for vec in (original, transformed) for v in vec)
            orig_norm_s = math.hypot(*(a / scale for a in original))
            diff_norm_s = math.hypot(*((a / scale) - (b / scale) for a, b in zip(original, transformed, strict=True)))
            diff_norm = diff_norm_s * scale
            relative_l2_error = _safe_ratio(diff_norm_s, orig_norm_s)
        reports.append(
            SymmetryReport(
                name=name,
                element_count=len(original),
                l2_residual=diff_norm,
                relative_l2_error=relative_l2_error,
            )
        )
    return tuple(reports)


def audit_payload(payload: Mapping[str, Any]) -> ConservationAuditReport:
    """Validate and audit a payload with conserved, bounds, and/or symmetry sections."""
    if not isinstance(payload, Mapping):
        raise ValueError("audit payload must be a JSON object")

    raw_conserved = payload.get("conserved")
    raw_bounds = payload.get("bounds")
    raw_symmetry = payload.get("symmetry")

    conserved_reports = () if raw_conserved is None else audit_conserved(raw_conserved)
    bound_reports = () if raw_bounds is None else audit_bounds(raw_bounds)
    symmetry_reports = () if raw_symmetry is None else audit_symmetry(raw_symmetry)

    if not conserved_reports and not bound_reports and not symmetry_reports:
        raise ValueError(
            "audit payload must contain at least one non-empty section among 'conserved', 'bounds', and 'symmetry'"
        )

    max_conservation_drift = max((c.max_rel_drift for c in conserved_reports), default=0.0)
    bound_violations = sum(b.violation_count for b in bound_reports)
    worst_bound_violation = max((b.worst_violation for b in bound_reports), default=0.0)
    max_symmetry_error = max((s.relative_l2_error for s in symmetry_reports), default=0.0)

    return ConservationAuditReport(
        conserved=conserved_reports,
        bounds=bound_reports,
        symmetry=symmetry_reports,
        max_conservation_drift=max_conservation_drift,
        bound_violations=bound_violations,
        worst_bound_violation=worst_bound_violation,
        max_symmetry_error=max_symmetry_error,
    )


def evaluate_gate(
    report: ConservationAuditReport,
    *,
    max_conservation_drift: float = 0.01,
    max_bound_violations: int = 0,
    max_symmetry_error: float = 0.01,
) -> GateResult:
    """Compare an audit report against conservation, bounds, and symmetry thresholds."""
    drift_limit = _validate_threshold_float(max_conservation_drift, "max_conservation_drift")
    bound_limit = _validate_threshold_int(max_bound_violations, "max_bound_violations")
    symmetry_limit = _validate_threshold_float(max_symmetry_error, "max_symmetry_error")

    violations: list[str] = []
    for item in report.conserved:
        if not (item.max_rel_drift <= drift_limit):
            safe_name = _sanitize_single_line(item.name)
            violations.append(
                f"conserved:{safe_name} drift {_format_percent(item.max_rel_drift)} > {_format_percent(drift_limit)}"
            )

    if report.bound_violations > bound_limit:
        failing = ", ".join(
            f"{_sanitize_single_line(b.name)}={b.violation_count}" for b in report.bounds if b.violation_count > 0
        )
        violations.append(f"bounds violations {report.bound_violations} > {bound_limit} ({failing})")

    for sym in report.symmetry:
        if not (sym.relative_l2_error <= symmetry_limit):
            safe_name = _sanitize_single_line(sym.name)
            violations.append(
                f"symmetry:{safe_name} rel_l2 {_format_percent(sym.relative_l2_error)} > "
                f"{_format_percent(symmetry_limit)}"
            )

    return GateResult(
        report=report,
        passed=len(violations) == 0,
        max_conservation_drift=drift_limit,
        max_bound_violations=bound_limit,
        max_symmetry_error=symmetry_limit,
        violations=tuple(violations),
    )


def demo_quantized_rollout() -> dict[str, Any]:
    """Built-in quantized thermal rollout that keeps low RMSE while breaking physics.

    Models an int8-quantized cooling surrogate rollout whose pointwise temperature error
    stays small while total energy drifts by 4.2%, boundary temperatures dip below the
    40 C mould wall and non-negative heat flux dips negative, and slab mid-plane mirror
    symmetry breaks by ~2.9%.
    """
    return {
        "conserved": {
            "total_enthalpy_plus_removed_kj_m2": [100.0, 99.6, 98.9, 97.8, 96.6, 95.8],
            "polymer_mass_kg_m2": [1.800, 1.800, 1.799, 1.798, 1.797, 1.796],
        },
        "bounds": [
            {
                "name": "wall_temperature_c",
                "values": [229.8, 194.2, 148.6, 100.4, 41.2, 38.7, 39.4],
                "min": 40.0,
                "max": 230.0,
            },
            {
                "name": "cumulative_heat_removed_kj_m2",
                "values": [-0.35, 14.2, 31.8, 52.4, 71.9],
                "min": 0.0,
                "max": None,
            },
        ],
        "symmetry": [
            {
                "name": "midplane_mirror_profile_c",
                "original": [100.2, 98.5, 92.1, 80.4, 62.0, 44.3],
                "transformed": [100.2, 97.9, 90.4, 77.2, 58.6, 42.1],
            }
        ],
    }


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def load_audit_json(path: Path) -> dict[str, Any]:
    """Read and parse a JSON audit payload, rejecting NaN and Infinity literals."""
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text, parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a top-level JSON object")
    return raw


def _serialize_report(result: GateResult) -> dict[str, Any]:
    report = result.report
    payload: dict[str, Any] = {
        "status": result.status,
        "passed": result.passed,
        "max_conservation_drift": report.max_conservation_drift,
        "bound_violations": report.bound_violations,
        "worst_bound_violation": report.worst_bound_violation,
        "max_symmetry_error": report.max_symmetry_error,
        "thresholds": {
            "max_conservation_drift": result.max_conservation_drift,
            "max_bound_violations": result.max_bound_violations,
            "max_symmetry_error": result.max_symmetry_error,
        },
        "violations": list(result.violations),
        "summary": result.summary_line(),
        "conserved": [asdict(c_item) for c_item in report.conserved],
        "bounds": [asdict(b_item) for b_item in report.bounds],
        "symmetry": [asdict(s_item) for s_item in report.symmetry],
    }
    sanitized: dict[str, Any] = _json_safe(payload)
    return sanitized


def _write_github_output(result: GateResult) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    r = result.report
    lines = [
        f"status={result.status}",
        f"passed={'true' if result.passed else 'false'}",
        f"max_conservation_drift={_format_fixed(r.max_conservation_drift)}",
        f"bound_violations={r.bound_violations}",
        f"max_symmetry_error={_format_fixed(r.max_symmetry_error)}",
        f"summary={_sanitize_single_line(result.summary_line())}",
    ]
    with Path(output_path).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def _write_github_step_summary(result: GateResult) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    r = result.report
    lines = [
        f"### Physics Conservation Audit Gate: `{result.status.upper()}`",
        "",
        "| Check | Measured | Threshold |",
        "|---|---:|---:|",
        f"| Max conservation drift | {_format_percent(r.max_conservation_drift)} | "
        f"{_format_percent(result.max_conservation_drift)} |",
        f"| Bound violations | {r.bound_violations} (worst {r.worst_bound_violation:.6g}) | "
        f"{result.max_bound_violations} |",
        f"| Max symmetry error | {_format_percent(r.max_symmetry_error)} | "
        f"{_format_percent(result.max_symmetry_error)} |",
        "",
    ]
    if r.conserved:
        lines += [
            "| Conserved quantity | Steps | Baseline | Max abs drift | Max rel drift | Worst step |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for item in r.conserved:
            lines.append(
                f"| `{_md_escape(item.name)}` | {item.step_count} | {item.baseline:.6g} | "
                f"{item.max_abs_drift:.6g} | {_format_percent(item.max_rel_drift)} | {item.worst_step} |"
            )
        lines.append("")
    if r.bounds:
        lines += [
            "| Bounded quantity | Values | Range | Violations | Worst margin |",
            "|---|---:|---|---:|---:|",
        ]
        for b in r.bounds:
            lo = "-inf" if b.lower is None else f"{b.lower:.6g}"
            hi = "+inf" if b.upper is None else f"{b.upper:.6g}"
            lines.append(
                f"| `{_md_escape(b.name)}` | {b.total_count} | [{lo}, {hi}] | "
                f"{b.violation_count} | {b.worst_violation:.6g} |"
            )
        lines.append("")
    if r.symmetry:
        lines += [
            "| Symmetry check | Elements | L2 residual | Relative L2 error |",
            "|---|---:|---:|---:|",
        ]
        for sym in r.symmetry:
            lines.append(
                f"| `{_md_escape(sym.name)}` | {sym.element_count} | "
                f"{sym.l2_residual:.6g} | {_format_percent(sym.relative_l2_error)} |"
            )
        lines.append("")
    if result.violations:
        lines.append("Violations:")
        lines.extend(f"- {_md_escape(msg)}" for msg in result.violations)
        lines.append("")

    with Path(summary_path).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))


def _format_human_report(result: GateResult) -> str:
    r = result.report
    lines = [
        f"Physics Conservation Audit Gate: {result.status.upper()}",
        f"  max conservation drift: {_format_percent(r.max_conservation_drift)} "
        f"(limit {_format_percent(result.max_conservation_drift)})",
        f"  bound violations:       {r.bound_violations} "
        f"(worst {r.worst_bound_violation:.6g}, limit {result.max_bound_violations})",
        f"  max symmetry error:     {_format_percent(r.max_symmetry_error)} "
        f"(limit {_format_percent(result.max_symmetry_error)})",
    ]
    for item in r.conserved:
        lines.append(
            f"  [conserved] {_sanitize_single_line(item.name)}: steps={item.step_count} "
            f"baseline={item.baseline:.6g} max_abs={item.max_abs_drift:.6g} "
            f"max_rel={_format_percent(item.max_rel_drift)} (step {item.worst_step})"
        )
    for b in r.bounds:
        lo = "-inf" if b.lower is None else f"{b.lower:.6g}"
        hi = "+inf" if b.upper is None else f"{b.upper:.6g}"
        lines.append(
            f"  [bounds]    {_sanitize_single_line(b.name)}: violations={b.violation_count}/{b.total_count} "
            f"range=[{lo}, {hi}] worst={b.worst_violation:.6g}"
        )
    for sym in r.symmetry:
        lines.append(
            f"  [symmetry]  {_sanitize_single_line(sym.name)}: n={sym.element_count} "
            f"l2={sym.l2_residual:.6g} rel_l2={_format_percent(sym.relative_l2_error)}"
        )
    if result.violations:
        lines.append("  violations: " + "; ".join(_sanitize_single_line(msg) for msg in result.violations))
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physics-conservation-audit",
        description="Check conservation drift, physical bounds, and symmetry residuals on surrogate rollouts.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in quantized thermal rollout demo.",
    )
    mode.add_argument(
        "--audit-json",
        type=Path,
        metavar="PATH",
        help="Path to a JSON file with conserved, bounds, and/or symmetry sections.",
    )
    parser.add_argument(
        "--max-conservation-drift",
        type=float,
        default=0.01,
        help="Maximum allowed relative conservation drift across rollout steps (default: 0.01).",
    )
    parser.add_argument(
        "--max-bound-violations",
        type=int,
        default=0,
        help="Maximum allowed total out-of-bounds entries across all bounded fields (default: 0).",
    )
    parser.add_argument(
        "--max-symmetry-error",
        type=float,
        default=0.01,
        help="Maximum allowed relative L2 symmetry residual (default: 0.01).",
    )
    enforcement = parser.add_mutually_exclusive_group()
    enforcement.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 1 when any threshold fails (default for --audit-json).",
    )
    enforcement.add_argument(
        "--warn-only",
        action="store_true",
        help="Exit with code 0 even when thresholds fail (default for --demo).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the audit report and verdict as JSON.",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Append structured outputs to the file named by GITHUB_OUTPUT.",
    )
    parser.add_argument(
        "--github-step-summary",
        action="store_true",
        help="Append a Markdown summary to the file named by GITHUB_STEP_SUMMARY.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``physics-conservation-audit`` and ``python -m cooling_surrogate.conservation_gate``."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        payload = demo_quantized_rollout() if args.demo else load_audit_json(args.audit_json)
        report = audit_payload(payload)
        result = evaluate_gate(
            report,
            max_conservation_drift=args.max_conservation_drift,
            max_bound_violations=args.max_bound_violations,
            max_symmetry_error=args.max_symmetry_error,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.github_output:
        _write_github_output(result)
    if args.github_step_summary:
        _write_github_step_summary(result)

    if args.json:
        print(json.dumps(_serialize_report(result), indent=2, allow_nan=False))
    else:
        print(_format_human_report(result))

    if args.fail_on_violation:
        should_fail = True
    elif args.warn_only:
        should_fail = False
    else:
        should_fail = not args.demo

    return 0 if (result.passed or not should_fail) else 1


if __name__ == "__main__":
    raise SystemExit(main())
