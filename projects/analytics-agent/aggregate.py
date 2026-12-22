"""Build the public demo fixture from the banking project without keeping account IDs."""

import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


def aggregate(source, target):
    buckets = defaultdict(lambda: [0, 0])
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["channel"], row["status"], row["transaction_type"])
            cents = Decimal(row["amount"]) * 100
            if cents < 0 or cents != int(cents):
                raise ValueError("Expected unsigned amounts with at most two decimal places")
            buckets[key][0] += 1
            buckets[key][1] += int(cents)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["channel", "status", "type", "count", "cents"])
        for key in sorted(buckets):
            writer.writerow([*key, *buckets[key]])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    aggregate(parser.parse_args().source, Path(__file__).with_name("summary.csv"))
