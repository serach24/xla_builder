import subprocess


def n_partitions(flags):
  prefix = "--num_partitions="
  for f in flags:
    if f.startswith(prefix):
      return int(f.removeprefix(prefix))
  return 1


def gpu_count():
  return len(subprocess.getoutput("nvidia-smi --list-gpus").splitlines())


def get_optimized_hlo(path):
  hlo = list(path.glob("*after_optimizations.txt"))
  assert len(hlo) == 1
  return hlo[0]
