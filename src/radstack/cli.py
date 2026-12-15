"""Command line for radstack. Currently one subcommand:

    python -m radstack.cli backtest HISTORY.(csv|parquet) [options]

See radstack/backtest.py for the replay protocol and BACKTEST.md for
usage and a worked demonstration. Options may also be supplied via a
JSON config file (--config); explicit flags override config values.
Config keys are the long flag names with dashes as underscores
(e.g. "partition_col", "duplicate_keys": ["a", "b"]).
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .backtest import BacktestConfig, replay, split_batches

_CONFIG_KEYS = {
    "batch_col", "batch_size", "partition_col", "target_col",
    "secondary_col", "calibration_batches", "alpha", "clean_budget",
    "window_size", "max_reference_rows", "duplicate_keys",
    "keys_monitored", "seed", "trailing_window", "z_threshold",
    "psi_threshold", "n_windows", "recalibrate_every",
    "budget_layer1", "psi_threshold_floor", "target_slice",
    "temporal", "admission",
}


def _load_history(path: str) -> pd.DataFrame:
    if path.endswith((".parquet", ".pq")):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise SystemExit(f"unsupported history file {path!r}: "
                     "expected .csv or .parquet")


def _parse_inject(items: list[str] | None) -> dict[int, str]:
    injections = {}
    for item in items or []:
        try:
            defect, _, idx = item.partition("@")
            injections[int(idx)] = defect.strip().upper()
        except ValueError:
            raise SystemExit(f"--inject expects DEFECT@BATCH_INDEX, "
                             f"got {item!r}")
    return injections


def _fmt_rate(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _print_report(result, quiet: bool) -> None:
    cfg = result.config
    if not quiet:
        for r in result.records:
            marks = []
            if r.radstack_any:
                layers = [n for n, on in (("gates", r.radstack_gates),
                                          ("statistical",
                                           r.radstack_statistical)) if on]
                marks.append("radstack[" + "+".join(layers) + "]"
                             + (f" slices={r.radstack_flagged_slices}"
                                if r.radstack_flagged_slices else ""))
            if r.baseline_a_fired:
                marks.append(f"A-z slices={r.baseline_a_slices}")
            if r.baseline_b_fired:
                marks.append(f"B-global z={r.baseline_b_z:.2f} "
                             f"psi={r.baseline_b_psi:.3f}")
            tag = f"  <-- injected {r.injected}" if r.injected else ""
            print(f"batch {r.index:>3} {r.label:<14} rows={r.n_rows:<6} "
                  + ("; ".join(marks) if marks else "clean") + tag)
    print()
    print(result.headline)
    print()
    print(f"Scored batches: {result.n_scored} "
          f"(clean period: {result.clean_batches} batches before any "
          f"injection; configured budget {cfg.clean_budget:g}, "
          f"Layer 2 alpha {cfg.alpha:g}, Layer 1 allocation "
          f"{cfg.clean_budget - cfg.alpha:g})")
    print(f"{'detector':<28}{'alerts (all)':>13}{'clean alerts':>13}"
          f"{'clean rate':>12}")
    for name, s in (("radstack", result.radstack),
                    ("A: Elementary-style z", result.baseline_a),
                    ("B: global marginal", result.baseline_b)):
        print(f"{name:<28}{s.total_alerts:>13}{s.clean_alerts:>13}"
              f"{_fmt_rate(s.clean_any_rate):>12}")
    r = result.radstack
    print(f"{'  radstack gates (L1)':<28}{'':>13}{'':>13}"
          f"{_fmt_rate(r.clean_gates_rate):>12}")
    print(f"{'  radstack statistical (L2)':<28}{'':>13}{'':>13}"
          f"{_fmt_rate(r.clean_statistical_rate):>12}")
    if result.catches:
        print()
        print("Injected incidents (caught = detector fired on that batch):")
        print(f"{'defect':<8}{'batch':<14}{'radstack':>10}{'rad slice':>11}"
              f"{'A-z':>7}{'A slice':>9}{'B-global':>10}"
              f"{'disp(sd)':>10}  note")
        for c in result.catches.values():
            yn = lambda b: "yes" if b else "no"
            disp = (f"{c.displacement_sd:.2f}"
                    if c.displacement_sd is not None else "—")
            note = c.displacement_note or ""
            if c.admission is not None:
                # v2.0 (SPEC §9-A31): the injection's
                # admission outcome rides in the note
                # column — a screen rejection is not a
                # detection event and must not read as
                # a plain miss.
                adm = f"admission: {c.admission}"
                if c.admission_screens is not None:
                    adm += f" ({', '.join(c.admission_screens)})"
                note = f"{note}  [{adm}]" if note else f"[{adm}]"
            print(f"{c.defect:<8}{c.batch_label:<14}"
                  f"{yn(c.radstack_any):>10}"
                  f"{yn(c.radstack_target_slice):>11}"
                  f"{yn(c.baseline_a_any):>7}"
                  f"{yn(c.baseline_a_target_slice):>9}"
                  f"{yn(c.baseline_b_any):>10}"
                  f"{disp:>10}  {note}")


def _cmd_backtest(args) -> int:
    values: dict = {}
    if args.config:
        with open(args.config) as fh:
            values = {k: v for k, v in json.load(fh).items()
                      if k in _CONFIG_KEYS}
    for key in _CONFIG_KEYS:
        v = getattr(args, key, None)
        if v is not None:
            values[key] = v
    if args.no_budget_layer1:
        values["budget_layer1"] = False

    history = _load_history(args.history)
    batch_col = values.pop("batch_col", None)
    batch_size = values.pop("batch_size", None)
    target_slice = values.pop("target_slice", None)
    injections = _parse_inject(args.inject)
    if injections and target_slice is None:
        raise SystemExit("--inject requires --target-slice")

    detector_kwargs = {}
    for key in ("n_windows", "recalibrate_every", "budget_layer1"):
        if key in values:
            detector_kwargs[key] = values.pop(key)
    if "psi_threshold_floor" in values:
        detector_kwargs["psi_threshold"] = values.pop("psi_threshold_floor")
    if values.get("duplicate_keys") is not None:
        values["duplicate_keys"] = tuple(values["duplicate_keys"])

    if not values.get("target_col"):
        raise SystemExit(
            "backtest requires --target-col (a named monitored "
            "column); auto-monitor mode is not supported in "
            "backtest/CLI")
    config = BacktestConfig(batch_col=batch_col, detector_kwargs=detector_kwargs,
                            **{k: v for k, v in values.items()
                               if k in BacktestConfig.__dataclass_fields__})
    batches = split_batches(history, batch_col=batch_col,
                            batch_size=batch_size)
    result = replay(batches, config, injections=injections,
                    target_slice=target_slice)
    _print_report(result, quiet=args.quiet)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result.to_dict(), fh, indent=2, default=str)
    if args.findings_csv:
        rows = []
        for r in result.records:
            for f in r.radstack_findings:
                rows.append({"batch_index": r.index, "batch": r.label,
                             "injected": r.injected, **f})
        pd.DataFrame(rows).to_csv(args.findings_csv, index=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="radstack",
                                     description="radstack command line")
    sub = parser.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="replay a history batch by batch")
    bt.add_argument("history", help="history file (.csv or .parquet)")
    bt.add_argument("--config", help="JSON config file (flags override)")
    bt.add_argument("--batch-col", dest="batch_col",
                    help="column whose sorted distinct values are batches")
    bt.add_argument("--batch-size", dest="batch_size", type=int,
                    help="or: sequential chunks of this many rows")
    bt.add_argument("--partition-col", dest="partition_col")
    bt.add_argument("--target-col", dest="target_col")
    bt.add_argument("--secondary-col", dest="secondary_col",
                    help="non-target column (required for D-E injection)")
    bt.add_argument("--calibration-batches", dest="calibration_batches",
                    type=int)
    bt.add_argument("--alpha", type=float)
    bt.add_argument("--clean-budget", dest="clean_budget", type=float)
    bt.add_argument("--window-size", dest="window_size", type=int)
    bt.add_argument("--max-reference-rows", dest="max_reference_rows",
                    type=int)
    bt.add_argument("--duplicate-keys", dest="duplicate_keys",
                    help="comma-separated key columns for the duplicate "
                         "gate, e.g. 'pickup_ts,dropoff_ts,pu_id,do_id'")
    bt.add_argument("--keys-monitored", dest="keys_monitored",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="--no-keys-monitored: keys are hash-only inputs")
    bt.add_argument("--seed", type=int)
    bt.add_argument("--trailing-window", dest="trailing_window", type=int)
    bt.add_argument("--z-threshold", dest="z_threshold", type=float)
    bt.add_argument("--psi-threshold", dest="psi_threshold", type=float)
    bt.add_argument("--n-windows", dest="n_windows", type=int,
                    help="radstack Layer-2 calibration windows")
    bt.add_argument("--recalibrate-every", dest="recalibrate_every",
                    type=int)
    bt.add_argument("--no-budget-layer1", action="store_true",
                    help="disable v0.2 Layer-1 flag budgeting")
    bt.add_argument("--temporal", dest="temporal",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="fit radstack's Layer 2 in temporal mode "
                         "(SPEC §9-A12; requires --batch-col)")
    bt.add_argument("--admission", dest="admission",
                    choices=["clean_only", "screened"],
                    help="radstack rolling-admission policy: "
                         "clean_only (v0.2/v0.3 rule) or screened "
                         "(v0.4 admit() policy)")
    bt.add_argument("--inject", action="append", metavar="DEFECT@INDEX",
                    help="inject a defect (D-A..D-E) into the batch at "
                         "this 0-based index (calibration batches count); "
                         "repeatable")
    bt.add_argument("--target-slice", dest="target_slice",
                    help="slice the injected defects hit")
    bt.add_argument("--out", help="write the full result as JSON here")
    bt.add_argument("--findings-csv", dest="findings_csv",
                    help="write radstack's flagged findings as CSV here")
    bt.add_argument("--quiet", action="store_true",
                    help="summary only, no per-batch lines")
    bt.set_defaults(func=_cmd_backtest)

    args = parser.parse_args(argv)
    if getattr(args, "duplicate_keys", None):
        args.duplicate_keys = [c.strip()
                               for c in args.duplicate_keys.split(",")]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
