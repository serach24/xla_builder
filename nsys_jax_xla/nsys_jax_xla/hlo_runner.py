import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

from .util import get_optimized_hlo, gpu_count, n_partitions

# TEST MARKER: Local nsys_jax_xla version with improved error handling
print("Using LOCAL nsys_jax_xla")


def multihost_hlo_runner(
  runner,
  hlo,
  flags,
  hlo_is_optimized=False,
  num_repeats=5,
  output_path=None,
  nsys_jax_report_file=None,
  autotuning_log_file=None,
  collect_cost_model_stats=False,
  dump_library_logs=False,
  is_aux_process=False,
  quiet=False,
):
  if is_aux_process:
    output_path = None
    nsys_jax_report_file = None
    autotuning_log_file = None
    dump_library_logs = False
    quiet = True

  env = os.environ

  cmd = [
    runner,
    f"--run_xla_backend_only={hlo_is_optimized}",
    "--xla_gpu_mock_custom_calls",
    "--xla_gpu_enable_command_buffer=",
    "--while_execution_count=1",
    "--hlo_argument_mode=uninitialized",
    f"--num_repeats={num_repeats}",
    "--num_replicas=1",
  ]

  num_nodes = int(os.getenv("SLURM_NTASKS", os.getenv("OMPI_COMM_WORLD_SIZE", 1)))
  if num_nodes > 1:
    cmd += [
      f"--task_id={os.getenv('SLURM_PROCID', os.getenv('OMPI_COMM_WORLD_RANK'))}",
      f"--num_nodes={num_nodes}",
      f"--address={os.getenv('SLURM_LAUNCH_NODE_IPADDR', '127.0.0.1')}:12345",
    ]
    env["CUDA_VISIBLE_DEVICES"] = (
      f"{os.getenv('SLURM_LOCALID', os.getenv('OMPI_COMM_WORLD_LOCAL_RANK'))}"
    )

  if output_path:
    cmd += [
      f"--xla_dump_to={output_path}",
      f"--xla_gpu_collect_cost_model_stats={collect_cost_model_stats}",
    ]

    if dump_library_logs:
      env |= {
        "CUBLAS_LOGINFO_DBG": "1",
        "CUBLAS_LOGDEST_DBG": str(output_path / "cublas_log.txt"),
        "CUBLASLT_LOG_LEVEL": "5",
        "CUBLASLT_LOG_FILE": str(output_path / "cublaslt_log.txt"),
        "CUDNN_LOGLEVEL_DBG": "3",
        "CUDNN_LOGDEST_DBG": str(output_path / "cudnn_log.txt"),
        "CUDNN_FRONTEND_LOG_INFO": "1",
        "CUDNN_FRONTEND_LOG_FILE": str(output_path / "cudnn_fe_log.txt"),
      }

  if autotuning_log_file:
    cmd += f"""--xla_gpu_dump_autotuned_gemm_fusions \
    --xla_gpu_dump_autotune_logs_to={autotuning_log_file}""".split()

  if nsys_jax_report_file:
    cmd = ["nsys-jax", "-o", nsys_jax_report_file] + cmd
  elif num_nodes == 1:
    # run=false should be set whenever not profiling e2e execution but it
    # isn't compatible with multi-process mode
    cmd += ["--run=false"]

  try:
    return subprocess.run(
      cmd + flags + [hlo],
      check=True,
      env=env,
      capture_output=quiet,
    )
  except subprocess.CalledProcessError as e:
    if e.stderr:
      logging.error(e.stderr.decode())
    else:
      logging.error(f"Command failed with return code {e.returncode}")
    raise e


def process_tree(
  src_dir,
  out_dir,
  autotuning_log_file_name=None,
  collect_cost_model_stats=False,
  profile=False,
  dump_library_logs=False,
  is_aux_process=False,
  quiet=False,
  auto_resume=False,
):
  runner = shutil.which("hlo_runner_main")
  if not runner:
    runner = "/opt/xla/bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main"
  n_gpus_available = gpu_count()

  if auto_resume:
    assert not is_aux_process, "auto resume is not supported in multi-process mode"

  for d in sorted([x[0] for x in Path(src_dir).walk()]):
    rel_src_path = os.path.relpath(d, src_dir)

    xla_flags = []
    flag_file = d / "xla_flags.txt"
    if flag_file.exists():
      xla_flags = open(flag_file).read().strip().split()
    n_gpus_required = n_partitions(xla_flags)

    noexec = (d / ".noexec").exists()

    # Find all HLO files: before_optimizations files AND standalone .hlo files
    hlo_files = (
        list(d.glob("*.before_optimizations.txt")) + 
        list(d.glob("*.before_optimizations.hlo.txt")) +
        list(d.glob("*.hlo"))
    )
    
    for hlo in sorted(hlo_files):
      # Handle different file extensions
      if hlo.name.endswith(".before_optimizations.hlo.txt"):
        base_name = hlo.name.replace(".before_optimizations.hlo.txt", "")
      elif hlo.name.endswith(".before_optimizations.txt"):
        base_name = hlo.name.replace(".before_optimizations.txt", "")
      elif hlo.name.endswith(".before_optimizations.hlo"):
        base_name = hlo.name.replace(".before_optimizations.hlo", "")
      elif hlo.name.endswith(".hlo"):
        # Standalone .hlo file
        base_name = hlo.name.replace(".hlo", "")
      else:
        # Fallback for unexpected patterns
        base_name = hlo.stem
        
      per_hlo_out_dir = Path(out_dir) / rel_src_path / base_name
      nsys_jax_report_file = (
        per_hlo_out_dir / "nsys-jax-report.zip" if profile else None
      )
      time_file = per_hlo_out_dir / "time.txt"
      if auto_resume and per_hlo_out_dir.exists():
        completion_marker = nsys_jax_report_file if nsys_jax_report_file else time_file
        if completion_marker.exists():
          logging.info(f"skipping {hlo} because {completion_marker} exists")
          continue
        else:
          logging.info(f"removing {per_hlo_out_dir} because it's incomplete")
          shutil.rmtree(per_hlo_out_dir)
      if not is_aux_process:
        per_hlo_out_dir.mkdir(parents=True, exist_ok=False)

      logging.info(f"processing {hlo}")

      t0 = time.time()
      try:
        multihost_hlo_runner(
          runner=runner,
          hlo=hlo,
          flags=xla_flags,
          output_path=per_hlo_out_dir,
          autotuning_log_file=per_hlo_out_dir / autotuning_log_file_name
          if autotuning_log_file_name
          else None,
          collect_cost_model_stats=collect_cost_model_stats,
          dump_library_logs=dump_library_logs,
          is_aux_process=is_aux_process,
          quiet=quiet,
        )
        
        if not is_aux_process:
          with open(time_file, "wt") as f:
            f.write("{:.1f}".format(time.time() - t0))

        # For benchmarking, we want to profile even if the model was designed for more GPUs
        # The HLO runner will handle partitioning appropriately
        if profile and not noexec:
          try:
            multihost_hlo_runner(
              runner=runner,
              hlo=get_optimized_hlo(per_hlo_out_dir),
              flags=xla_flags,
              hlo_is_optimized=True,
              output_path=per_hlo_out_dir,
              nsys_jax_report_file=nsys_jax_report_file,
              is_aux_process=is_aux_process,
              quiet=quiet,
            )
          except Exception as e:
            logging.error(f"Failed to run optimized HLO for {hlo}: {e}")
            logging.info(f"Continuing with next HLO file...")
            
      except Exception as e:
        logging.error(f"Failed to process {hlo}: {e}")
        logging.info(f"Skipping {hlo} and continuing with next file...")
        # Clean up the incomplete output directory
        if not is_aux_process and per_hlo_out_dir.exists():
          shutil.rmtree(per_hlo_out_dir)
        continue
