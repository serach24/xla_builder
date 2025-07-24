import argparse
import datetime
import json
import logging
import os
from pathlib import Path
import socket
import time

import nsys_jax_xla.hlo_runner

from . import get_logo
from . import report
from .commands import (
  clean_dumps,
  cudnn_version,
  cublas_version,
  git_repo_ver,
  gpu_info,
)


def run_benchmark():
  parser = argparse.ArgumentParser(
    description="GEMM fusion autotuner benchmarking",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
    "-o",
    "--output",
    default="./out",
    help="Output directory to store the results",
  )
  parser.add_argument(
    "--no_report",
    action="store_true",
    help="Do only the compilation without generating the report.",
  )
  parser.add_argument(
    "-e",
    "--e2e",
    action="store_true",
    help="Run compatible benchmarks end-to-end.",
  )
  parser.add_argument(
    "--auto_resume",
    action="store_true",
    help="Resume interrupted runs. Results will be stored directly in the output directory without auto-generated subdirectories.",
  )
  parser.add_argument(
    "--dump_library_logs",
    action="store_true",
    help="Dump cuBLAS/Lt logs.",
  )
  parser.add_argument(
    "-k",
    "--keep_dumps",
    action="store_true",
    help="Keep non-essential intermediate files.",
  )
  parser.add_argument(
    "input",
    type=str,
    help="Path to the input directory with HLOs",
  )

  print(get_logo())
  args = parser.parse_args()
  hlo_path = args.input

  now = datetime.datetime.now().isoformat(timespec="minutes")
  cudnn_ver = cudnn_version()
  try:
    xla_ver = open("/opt/xla_ver.txt").read()
  except FileNotFoundError:
    xla_ver = "unknown"
  test_info = {
    "date": now,
    "host": socket.getfqdn(),
    "gpu": gpu_info(),
    "cudnn_ver": cudnn_ver,
    "cublas_ver": cublas_version(),
    "xla_ver": xla_ver,
    "xla_flags": os.getenv("XLA_FLAGS"),
    "hlo_ver": git_repo_ver(hlo_path),
  }
  output = Path(args.output)
  if not args.auto_resume:
    output = output / f"{now}_{cudnn_ver}"
  output.mkdir(parents=True, exist_ok=args.auto_resume)

  time_file = output / "time.txt"
  if args.auto_resume and time_file.exists():
    logging.info("skipping profiling because result files already exist")
    return

  json.dump(
    test_info,
    open(output / "test_info.json", "wt"),
    sort_keys=True,
    indent=4,
  )

  # Provide a default value of xla_gpu_cudnn_gemm_fusion_level but let
  # users override it with XLA_FLAGS.
  os.environ["XLA_FLAGS"] = "--xla_gpu_cudnn_gemm_fusion_level=5090 " + os.getenv(
    "XLA_FLAGS", ""
  )

  # printing ANSI style and color
  BLUE = "\033[34m"
  BOLD = "\033[1m"
  RESET = "\033[0m"

  print(f"{BOLD}{BLUE} compiling HLOs using multihost HLO runner{RESET}")
  t0 = time.time()
  
  try:
    nsys_jax_xla.hlo_runner.process_tree(
      src_dir=args.input,
      out_dir=output,
      autotuning_log_file_name=report.DEFAULT_LOG_FILE_NAME,
      profile=args.e2e,
      dump_library_logs=args.dump_library_logs,
      auto_resume=args.auto_resume,
    )
    print(f"{BOLD}{BLUE} HLO compilation completed successfully{RESET}")
  except Exception as e:
    print(f"{BOLD}\033[31m ERROR: HLO compilation failed: {e}{RESET}")
    print(f"{BOLD}\033[33m Continuing with report generation for any completed files...{RESET}")
  
  with open(time_file, "wt") as f:
    f.write("{:.1f}".format(time.time() - t0))

  if not args.no_report:
    print(f"{BOLD}{BLUE} generating the report{RESET}")
    report.generate(output)

  if not args.keep_dumps:
    clean_dumps(output)
