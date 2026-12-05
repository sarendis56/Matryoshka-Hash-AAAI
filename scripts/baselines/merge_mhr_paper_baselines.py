"""Merge independently evaluated paper-baseline method families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _merge_value(target: dict[str, Any], key: str, value: Any, *, context: str) -> None:
    if key not in target:
        target[key] = value
        return
    if target[key] != value:
        raise ValueError(f"Conflicting value for {context}.{key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    reports = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in args.inputs
    ]
    first = reports[0]
    datasets = first["_meta"]["datasets"]
    config = first["_meta"]["config"]
    merged_by_dataset: dict[str, dict[str, Any]] = {}
    merged_macro: dict[str, Any] = {}
    methods: set[str] = set()

    for report, input_path in zip(reports, args.inputs, strict=True):
        meta = report["_meta"]
        if meta["datasets"] != datasets or meta["config"] != config:
            raise ValueError(f"Incompatible baseline report: {input_path}")
        methods.update(meta["methods"])
        for row in report["per_dataset"]:
            dataset = row["dataset"]
            target = merged_by_dataset.setdefault(dataset, {})
            for key, value in row.items():
                _merge_value(target, key, value, context=dataset)
        for key, value in report["macro"].items():
            _merge_value(merged_macro, key, value, context="macro")

    ordered = [merged_by_dataset[dataset] for dataset in datasets]
    output = {
        "_meta": {
            **first["_meta"],
            "methods": sorted(methods),
            "merged_inputs": args.inputs,
        },
        "per_dataset": ordered,
        "macro": merged_macro,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"[merge] wrote {out_path}")


if __name__ == "__main__":
    main()
