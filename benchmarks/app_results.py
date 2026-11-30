"""Summarise on-device results from the app's "Export CSV" file.

Ground truth comes from the batch name typed in the app before capturing:
any batch whose name contains "good" holds known-good pills, any batch whose
name contains "defect" or "bad" holds known-defective pills.

Usage::

    adb pull /sdcard/Android/data/com.pharmavision.inspector/files/exports/ benchmarks/app_exports/
    python benchmarks/app_results.py benchmarks/app_exports/*.csv
"""

from __future__ import annotations

import csv
import statistics
import sys


def label(batch: str) -> str | None:
    name = batch.lower()
    if "good" in name:
        return "good"
    if "defect" in name or "bad" in name:
        return "defective"
    return None


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"


def main(paths: list[str]) -> None:
    rows: dict[str, dict] = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows[row["id"]] = row  # several exports may repeat rows
    rows = list(rows.values())
    if not rows:
        raise SystemExit("no rows: inspect some pills in the app, tap Export CSV, then adb pull")

    good = [r for r in rows if label(r["batch_id"]) == "good"]
    bad = [r for r in rows if label(r["batch_id"]) == "defective"]
    unlabelled = len(rows) - len(good) - len(bad)
    latency = sorted(int(r["latency_ms"]) for r in rows)
    llama = sum(r["source"] == "llama" for r in rows)
    overridden = sum(r["verdict"] != r["proposed"] for r in rows)

    table = [
        ("Units inspected on device", str(len(rows)) + (f" ({unlabelled} unlabelled)" if unlabelled else "")),
        ("Good pills accepted", pct(sum(r["verdict"] == "accept" for r in good), len(good))),
        ("Defective pills not accepted", pct(sum(r["verdict"] != "accept" for r in bad), len(bad))),
        ("Good pill score, median", f"{statistics.median(float(r['anomaly_score']) for r in good):.3f}" if good else "n/a"),
        ("Defective pill score, median", f"{statistics.median(float(r['anomaly_score']) for r in bad):.3f}" if bad else "n/a"),
        ("End-to-end latency, median", f"{statistics.median(latency):.0f} ms"),
        ("End-to-end latency, p95", f"{latency[min(len(latency) - 1, int(0.95 * len(latency)))]} ms"),
        ("Advice from Llama (vs template)", pct(llama, len(rows))),
        ("Llama proposal raised by SOP rules", pct(overridden, len(rows))),
    ]
    width = max(len(k) for k, _ in table)
    print(f"| {'On-device result':{width}} | Value |")
    print(f"|{'-' * (width + 2)}|-------|")
    for key, value in table:
        print(f"| {key:{width}} | {value} |")


if __name__ == "__main__":
    main(sys.argv[1:])
