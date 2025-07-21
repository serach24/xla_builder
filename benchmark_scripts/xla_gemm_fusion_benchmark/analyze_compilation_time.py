#!/usr/bin/env python3

import os
from pathlib import Path
import argparse
from tabulate import tabulate


def analyze_compilation_time():
  parser = argparse.ArgumentParser(description="Analyze compilation time")
  parser.add_argument("src_dir1", help="First source directory")
  parser.add_argument("src_dir2", nargs="?", help="Second source directory (optional)")
  parser.add_argument("--table", action="store_true", help="Print output as a table")
  args = parser.parse_args()

  src_dir1 = args.src_dir1
  src_dir2 = Path(args.src_dir2) if args.src_dir2 else None

  files = Path(src_dir1).glob("**/time.txt")
  total1 = 0
  total2 = 0
  rows = []

  def fmt(x):
    return f"{x:.1f}"

  for fn in sorted(files):
    relpath = os.path.relpath(fn, src_dir1)
    if relpath == "time.txt":
      # summary file
      continue
    with open(fn) as f:
      t1 = float(f.read())

    if src_dir2 is not None:
      try:
        with open(src_dir2 / relpath) as f:
          t2 = float(f.read())
        total1 += t1
        total2 += t2
        row = [
          relpath.removesuffix("/time.txt"),
          fmt(t1),
          fmt(t2),
          fmt(t2 - t1),
          f"{t2 / t1:.2f}",
        ]
      except FileNotFoundError as e:
        print(e)
        continue
    else:
      total1 += t1
      row = [relpath.removesuffix("/time.txt"), fmt(t1)]

    rows.append(row)

  if args.table:
    if src_dir2 is not None:
      headers = ["benchmark", "t0 [s]", "t1 [s]", "t1-t0 [s]", "t1/t0"]
    else:
      headers = ["benchmark", "t [s]"]
    print(tabulate(rows, headers=headers, tablefmt="grid"))
  else:
    if src_dir2 is not None:
      print("benchmark, t0 [s], t1 [s], t1-t0 [s], t1/t0:")
      for row in rows:
        print(", ".join(map(str, row)))
    else:
      print("benchmark, t [s]")
      for row in rows:
        print(", ".join(map(str, row)))

  if src_dir2 is not None:
    if args.table:
      print(
        "\n"
        + tabulate(
          [[fmt(total1), fmt(total2), f"{total2 / total1:.2f}"]],
          headers=["t0 [s]", "t1 [s]", "t1/t0"],
          tablefmt="grid",
        )
      )
    else:
      print("\nt0 [s], t1 [s], t1/t0:")
      print(f"{total1:.1f}, {total2:.1f}, {total2 / total1:.2f}")
  else:
    if args.table:
      print("\n" + tabulate([[fmt(total1)]], headers=["total [s]"], tablefmt="grid"))
    else:
      print(f"\ntotal: {total1:.1f} s")


if __name__ == "__main__":
  analyze_compilation_time()
