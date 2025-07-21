import glob
from pathlib import Path
import subprocess
import sys


def cudnn_version():
  prefix = "cudnn_version_"
  ret = subprocess.getoutput(
    f"strings /opt/nvidia/cudnn/lib/libcudnn_graph.so.9 | grep {prefix}"
  )
  return ret.removeprefix(prefix).replace("_", ".")


def cublas_version():
  prefix = "/usr/local/cuda/lib/libcublas.so."
  f = sorted(glob.glob(f"{prefix}*"))[-1]
  return f.removeprefix(prefix)


def git_repo_ver(path):
  try:
    return subprocess.run(
      "git show --oneline -s --no-color".split(),
      cwd=path,
      check=True,
      capture_output=True,
      text=True,
    ).stdout
  except subprocess.CalledProcessError:
    return "?"


def gpu_info():
  return subprocess.getoutput(
    "nvidia-smi --query-gpu=gpu_name,serial,driver_version,vbios_version,clocks.sm,clocks.mem,clocks.gr,power.limit,temperature.gpu --format=csv,noheader"
  ).splitlines()[0]


def clean_dumps(path: Path):
  for suffix in """
    .ptx .ll .ttir .pbtxt
    thunk_sequence.txt
    _optimizations.txt
    memory-usage-report.txt
    buffer-assignment.txt
    nsys-jax-report.zip""".split():
    for f in list(path.rglob(f"*{suffix}")):
      f.unlink()


def clean_dumps_entrypoint():
  clean_dumps(Path(sys.argv[1]))
