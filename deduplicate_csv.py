"""
Deduplicate experiment_results.csv produced by main.py.

Background
----------
The first run of the sweep was (hd=256, nc=100, sm=4, run=0), executed
alone before the full grid to estimate per-run cost. It became line 2
of the CSV. The full sweep then started and was interrupted after 41
runs; those 41 runs were re-executed when the job resumed, producing
duplicates of the same (hd, nc, sm, run) keys later in the file.

This script does the following:
    1. Move the first data row (the time-estimation run) to the end.
    2. Remove the next 41 data rows (the interrupted-then-rerun cohort).

After this, the CSV has exactly 1200 rows (one per unique (hd, nc, sm,
run_idx) combination from the 4 x 5 x 3 x 20 design grid).

Safety
------
- A timestamped .bak copy is saved before any change.
- Refuses to act if the row counts don't match the expected starting
  state (1241 data rows with exactly 41 duplicate keys).
- Verifies the result before overwriting (must be 1200 unique rows).
"""

import csv
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

CSV_PATH = Path("runs/experiment_results.csv")

# Expected starting state. Refuse to act otherwise so re-running the
# script on an already-deduplicated file (or on a different file) does
# not silently corrupt data.
EXPECTED_INITIAL_ROWS = 1241
EXPECTED_DUPLICATES = 41
EXPECTED_FINAL_ROWS = 1200


def read_csv(path):
    """Read CSV and return (header, rows). Detect line-ending convention."""
    raw = path.read_bytes()
    line_ending = b"\r\n" if b"\r\n" in raw[:2000] else b"\n"

    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if len(r) >= 7]

    return header, rows, line_ending.decode()


def write_csv(path, header, rows, line_ending):
    """Write CSV preserving the original line-ending convention."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator=line_ending)
        writer.writerow(header)
        writer.writerows(rows)


def verify_starting_state(rows):
    """Check that the CSV is in the state this script was written for."""
    if len(rows) != EXPECTED_INITIAL_ROWS:
        print(f"ERROR: expected {EXPECTED_INITIAL_ROWS} data rows, found {len(rows)}.")
        print(f"       The file may have already been deduplicated, or this is the wrong file.")
        return False

    keys = [(r[0], r[1], r[2], r[3]) for r in rows]
    unique = len(set(keys))
    duplicates = len(keys) - unique

    if duplicates != EXPECTED_DUPLICATES:
        print(f"ERROR: expected {EXPECTED_DUPLICATES} duplicate keys, found {duplicates}.")
        return False

    # The first data row should be (256, 100, 4, 0) — the time-estimation run.
    if keys[0] != ("256", "100", "4", "0"):
        print(f"ERROR: expected first data row to be (hd=256, nc=100, sm=4, run=0), "
              f"found {keys[0]}.")
        return False

    # The first row should be unique (not duplicated later).
    if keys.count(keys[0]) != 1:
        print(f"ERROR: the time-estimation run at line 2 has duplicates elsewhere "
              f"in the file. This script's assumption is violated; refusing to act.")
        return False

    # Rows 2..42 (data indices 1..41) should all be duplicated later.
    later_keys = set(keys[42:])
    interrupted = keys[1:42]
    not_duplicated = [k for k in interrupted if k not in later_keys]
    if not_duplicated:
        print(f"ERROR: among the supposedly-interrupted 41 runs, {len(not_duplicated)} "
              f"are NOT duplicated later in the file. Removing them would lose data.")
        for k in not_duplicated[:5]:
            print(f"       Would-be-lost key: {k}")
        return False

    return True


def verify_final_state(rows):
    """Confirm the post-operation CSV is what we expect."""
    if len(rows) != EXPECTED_FINAL_ROWS:
        print(f"ERROR: post-operation row count is {len(rows)}, expected {EXPECTED_FINAL_ROWS}.")
        return False

    keys = [(r[0], r[1], r[2], r[3]) for r in rows]
    if len(set(keys)) != EXPECTED_FINAL_ROWS:
        dupes = [k for k, c in Counter(keys).items() if c > 1]
        print(f"ERROR: post-operation file has {len(dupes)} duplicate keys.")
        return False

    return True


def main():
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} does not exist. Run from the project root.")
        sys.exit(1)

    print(f"Reading {CSV_PATH} ...")
    header, rows, line_ending = read_csv(CSV_PATH)
    print(f"  header:    {header}")
    print(f"  data rows: {len(rows)}")
    print()

    print("Verifying starting state ...")
    if not verify_starting_state(rows):
        sys.exit(1)
    print("  starting state matches expectations.")
    print()

    # Take a backup before touching anything.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = CSV_PATH.with_suffix(f".csv.bak_{timestamp}")
    shutil.copy2(CSV_PATH, backup_path)
    print(f"Backup written: {backup_path}")
    print()

    # Apply the two operations.
    time_estimation_run = rows[0]
    interrupted_runs = rows[1:42]
    rest = rows[42:]
    new_rows = rest + [time_estimation_run]

    print("Operation:")
    print(f"  Moved time-estimation run to end: {time_estimation_run[:4]}")
    print(f"  Removed first 41 interrupted-then-rerun rows.")
    print(f"  New row count: {len(new_rows)}")
    print()

    print("Verifying final state ...")
    if not verify_final_state(new_rows):
        print("  Refusing to write. Original file is untouched.")
        sys.exit(1)
    print("  final state matches expectations (1200 unique rows).")
    print()

    write_csv(CSV_PATH, header, new_rows, line_ending)
    print(f"Wrote deduplicated CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
