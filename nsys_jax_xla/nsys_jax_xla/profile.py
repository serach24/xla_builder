#!/usr/bin/env python3

import argparse
import logging
import os
from pathlib import Path

from . import e2e_time, hlo_runner, roofline
from .util import get_optimized_hlo


def main():
  # File dumps and console logs from auxillary processes (id > 0)
  # in multi-node setups are suppressed.
  is_aux_process = (
    int(os.getenv("SLURM_PROCID", os.getenv("OMPI_COMM_WORLD_RANK", 0))) != 0
  )
  if not is_aux_process:
    logging.basicConfig(level=logging.DEBUG)

  parser = argparse.ArgumentParser()
  # TODO: currently assuming that in a multi-process setup the
  # output_path written by the id=0 process is visible
  # to all processes on all nodes.
  parser.add_argument("-o", "--output_path", default="./profile_output")
  parser.add_argument("-v", "--verbose", action="store_true")
  parser.add_argument("-r", "--roofline", action="store_true")
  parser.add_argument("hlo_dir")
  args = parser.parse_args()

  out = Path(args.output_path)

  hlo_runner.process_tree(
    args.hlo_dir,
    out,
    profile=True,
    collect_cost_model_stats=args.roofline,
    is_aux_process=is_aux_process,
    quiet=not args.verbose,
  )

  if is_aux_process:
    return

  if args.roofline:
    for d in [x[0] for x in out.walk()]:
      if (d / "nsys-jax-report.zip").exists():
        roofline.process_hlo_and_nsys_jax_report(
          get_optimized_hlo(d), d / "nsys-jax-report.zip"
        )

  print()
  e2e_time.print_results(e2e_time.process_tree(out))


if __name__ == "__main__":
  main()
