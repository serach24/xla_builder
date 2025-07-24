#!/usr/bin/env python3

import argparse
import logging as log
from pathlib import Path
import tempfile
import zipfile

from nsys_jax import load_profiler_data


def process_extracted_report(path):
  try:
    df = load_profiler_data(prefix=Path(path), frames={"module"}).module
  except FileNotFoundError as e:
    log.warning(e)
    return None

  # leave only entries corresponding to full executions of a program
  index = df.index.get_level_values(df.index.names.index("ProgramId"))
  if isinstance(index[0], str):
    df = df[df.index.get_level_values(df.index.names.index("ProgramId")) != 'unknown']
  else:
    df = df[df.index.get_level_values(df.index.names.index("ProgramId")) >= 0]
  # skip first iteration
  df = df[df.index.get_level_values(df.index.names.index("ProgramExecution")) > 0]
  if len(df) == 0:
    log.warning("no data")
    return None

  # sanity check
  num_gpus = df["LocalDevice"].nunique()
  assert len(df) % num_gpus == 0

  dur = df["ProjDurMs"]
  mean_us = int(1000 * dur.mean())
  std_pct = 100 * dur.std() / dur.mean()
  return mean_us, std_pct


def process_zip_report(path):
  log.info(f"processing {path}")
  with tempfile.TemporaryDirectory() as tmp:
    zipfile.ZipFile(path).extractall(tmp)
    return process_extracted_report(tmp)


def process_tree(path):
  path = Path(path)
  if path.is_file():
    return {path: process_zip_report(path)}
  out = {}
  for d in sorted([x[0] for x in path.walk()]):
    zip_path = d / "nsys-jax-report.zip"
    if not zip_path.exists():
      continue
    out[str(d.relative_to(path))] = process_zip_report(zip_path)
  return out


def print_results(res):
  print("e2e:")
  for d in res.keys():
    r = res[d]
    try:
      print(f"{d}:\t{r[0]} us ± {r[1]:.1f} %")
    except TypeError:
      print(f"{d}:\tNone")


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("path", nargs="+")
  args = parser.parse_args()

  if len(args.path) == 1:
    print_results(process_tree(args.path[0]))
  elif len(args.path) == 2:
    r0 = process_tree(args.path[0])
    r1 = process_tree(args.path[1])
    print("e2e t(dir1) / t(dir0):")
    for d in sorted(r0.keys()):
      try:
        print(f"{d}:\t{r1[d][0] / r0[d][0]:.2f}x")
      except TypeError:
        log.warning(f"missing {d}")
  else:
    print("expected 1 or 2 directories to process")


if __name__ == "__main__":
  main()
