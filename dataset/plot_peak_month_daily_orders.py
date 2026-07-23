"""Plot daily task counts for the highest-volume month in Shanghai and Chengdu."""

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
OUTPUT_CSV = ROOT / "peak_month_daily_order_counts.csv"
OUTPUT_PNG = ROOT / "peak_month_daily_order_counts.png"


def count_days(paths: list[Path], delimiter: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter=delimiter):
                if len(row) < 2:
                    continue
                try:
                    timestamp = int(row[1])
                except ValueError:
                    continue
                if timestamp > 0:
                    counts[datetime.fromtimestamp(timestamp, TIMEZONE).date().isoformat()] += 1
    return counts


def peak_month(counts: Counter[str]) -> tuple[str, Counter[str]]:
    months: Counter[str] = Counter()
    for day, value in counts.items():
        months[day[:7]] += value
    month = max(months, key=months.get)
    return month, Counter({day: value for day, value in counts.items() if day.startswith(month)})


def main() -> None:
    datasets = [
        ("Shanghai", count_days([SHANGHAI_PICKUPS], "\t")),
        ("Chengdu", count_days(sorted(CHENGDU_ORDERS.glob("order_*")), ",")),
    ]
    results = [(name, *peak_month(counts)) for name, counts in datasets]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "peak_month", "date", "task_count"])
        for name, month, daily_counts in results:
            writer.writerows((name, month, day, daily_counts[day]) for day in sorted(daily_counts))

    figure, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    for axis, (name, month, daily_counts) in zip(axes, results):
        days = sorted(daily_counts)
        axis.bar(range(1, len(days) + 1), [daily_counts[day] for day in days], color="#377eb8")
        axis.set_title(f"{name}: highest-volume month {month} ({sum(daily_counts.values())} tasks)")
        axis.set_xlabel("day of month")
        axis.set_ylabel("tasks")
        axis.set_xticks(range(1, len(days) + 1))
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(OUTPUT_PNG, dpi=160)

    for name, month, daily_counts in results:
        print(f"{name} peak month: {month}, tasks={sum(daily_counts.values())}, days={len(daily_counts)}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"PNG: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
