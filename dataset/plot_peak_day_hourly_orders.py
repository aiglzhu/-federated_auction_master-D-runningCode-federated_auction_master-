"""Plot hourly order counts for each dataset's busiest calendar day."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
TIMEZONE = ZoneInfo("Asia/Shanghai")
SHANGHAI_PICKUPS = ROOT / "LaDe" / "Shanghai" / "pickup" / "pickup_new.txt"
CHENGDU_ORDERS = ROOT / "Didichuxing" / "Chengdu" / "dataset"
OUTPUT_CSV = ROOT / "peak_day_hourly_order_counts.csv"
OUTPUT_PNG = ROOT / "peak_day_hourly_order_counts.png"
SHANGHAI_OUTPUT_PNG = ROOT / "shanghai_2026-10-15_hourly_orders.png"


def hourly_counts(path: Path, delimiter: str) -> tuple[Counter[str], dict[str, Counter[int]]]:
    daily_counts: Counter[str] = Counter()
    counts_by_day: dict[str, Counter[int]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter=delimiter):
            if len(row) < 2:
                continue
            try:
                timestamp = int(row[1])
            except ValueError:
                continue
            local_time = datetime.fromtimestamp(timestamp, TIMEZONE)
            day = local_time.date().isoformat()
            daily_counts[day] += 1
            counts_by_day.setdefault(day, Counter())[local_time.hour] += 1
    return daily_counts, counts_by_day


def busiest_chengdu_day() -> tuple[str, str, Counter[int]]:
    busiest: tuple[int, str, str, Counter[int]] | None = None
    for path in sorted(CHENGDU_ORDERS.glob("order_*")):
        daily_counts, counts_by_day = hourly_counts(path, ",")
        for day, count in daily_counts.items():
            candidate = (count, path.name, day, counts_by_day[day])
            if busiest is None or candidate[0] > busiest[0]:
                busiest = candidate
    if busiest is None:
        raise ValueError("no Chengdu orders found")
    _, source, day, counts = busiest
    return source, day, counts


def most_complete_shanghai_day() -> tuple[str, Counter[int]]:
    daily_counts, counts_by_day = hourly_counts(SHANGHAI_PICKUPS, "\t")
    if not daily_counts:
        raise ValueError("no Shanghai pickup orders found")
    day = max(daily_counts, key=lambda item: (len(counts_by_day[item]), daily_counts[item]))
    return day, counts_by_day[day]


def main() -> None:
    shanghai_day, shanghai_counts = most_complete_shanghai_day()
    chengdu_source, chengdu_day, chengdu_counts = busiest_chengdu_day()
    results = [
        ("Shanghai", SHANGHAI_PICKUPS.name, shanghai_day, shanghai_counts),
        ("Chengdu", chengdu_source, chengdu_day, chengdu_counts),
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "source_file", "peak_day", "hour", "order_count"])
        for dataset, source, day, counts in results:
            writer.writerows((dataset, source, day, hour, counts[hour]) for hour in range(24))

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for axis, (dataset, source, day, counts) in zip(axes, results):
        axis.bar(range(24), [counts[hour] for hour in range(24)], color="#377eb8")
        label = "most complete day" if dataset == "Shanghai" else "busiest day"
        axis.set_title(f"{dataset}: {label} {day} ({source})")
        axis.set_ylabel("orders")
        axis.grid(axis="y", alpha=0.3)
    axes[-1].set_xlabel("hour of day")
    axes[-1].set_xticks(range(24))
    figure.tight_layout()
    figure.savefig(OUTPUT_PNG, dpi=160)
    shanghai_figure, shanghai_axis = plt.subplots(figsize=(11, 4.5))
    shanghai_axis.bar(range(24), [shanghai_counts[hour] for hour in range(24)], color="#377eb8")
    shanghai_axis.set_title(f"Shanghai: most complete day {shanghai_day} ({sum(shanghai_counts.values())} orders, {len(shanghai_counts)}/24 active hours)")
    shanghai_axis.set_xlabel("hour of day")
    shanghai_axis.set_ylabel("orders")
    shanghai_axis.set_xticks(range(24))
    shanghai_axis.grid(axis="y", alpha=0.3)
    shanghai_figure.tight_layout()
    shanghai_figure.savefig(SHANGHAI_OUTPUT_PNG, dpi=160)
    plt.close(shanghai_figure)
    print(f"Shanghai most complete day: {shanghai_day}, active_hours={len(shanghai_counts)}, orders={sum(shanghai_counts.values())}")
    print(f"Chengdu busiest day: {chengdu_day} ({chengdu_source}), orders={sum(chengdu_counts.values())}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"PNG: {OUTPUT_PNG}")
    print(f"Shanghai PNG: {SHANGHAI_OUTPUT_PNG}")


if __name__ == "__main__":
    main()
