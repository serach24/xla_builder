import logging
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean
import subprocess

from google.protobuf import text_format
import numpy as np

# updating the generated protos from the XLA repository:
# protoc --python_out=. xla/autotune_results.proto xla/autotuning.proto tsl/protobuf/dnn.proto
from .xla import autotune_results_pb2

from .autotune_log_utils import (
  FusionData,
  ModelData,
  BenchmarkData,
  AutotuningConstants,
)


def load_autotune_results(s):
  m1 = autotune_results_pb2.AutotuneResults()
  m1.ParseFromString(s)
  return m1


def read_autotuning_results_file_binary(file_name):
  with open(file_name, "rb") as file1:
    # Reading from a file
    proto_read = load_autotune_results(file1.read())
  return proto_read


def read_autotuning_results_file_txt(file_name):
  with open(file_name, "r") as file1:
    # Reading from a file
    proto_read = file1.read()
  return proto_read


def find_file(base_dir, suffix):
  res = list(base_dir.glob("*" + suffix))
  return res[0] if len(res) == 1 else None


def hlo_describe_available():
  status, _ = subprocess.getstatusoutput("hlo_describe --help")
  return status == 0


def describe_hlo(hlo_file):
  status, result = subprocess.getstatusoutput(f"hlo_describe {hlo_file}")
  result = result.split("\n")[-1]
  # pred (bool) is treated as s8 in XLA->cuDNN conversion
  result = result.replace("pred", "s8")
  return result if status == 0 else ""


def read_autotune_logs(input_path: Path, binary, cudnn_num_plans, autotuning_log_name):
  benchmark_data = BenchmarkData()

  if not hlo_describe_available():
    logging.warning("hlo_describe is not available")

  if input_path.is_file():
    model_data = ModelData()
    results = process_one_file(input_path, binary, cudnn_num_plans, model_data)
    benchmark_data.model_details.append(model_data)
    (
      total,
      wins,
      wins_over_triton,
      rel_perf,
      rel_perf_triton,
      abs_improvements,
      rel_improvements,
      unsupported,
    ) = results
  else:
    result_files = sorted(input_path.glob(f"**/{autotuning_log_name}"))
    total = 0
    wins = 0
    wins_over_triton = 0
    unsupported = 0
    rel_perf = []
    rel_perf_triton = []
    abs_improvements = []
    rel_improvements = []
    for f in result_files:
      model_data = ModelData()
      model_data.model_name = os.path.relpath(os.path.dirname(f), input_path)
      (
        total1,
        wins1,
        wins_over_triton1,
        rel_perf1,
        rel_perf_triton1,
        abs_impr1,
        rel_improvements1,
        unsup1,
      ) = process_one_file(f, binary, cudnn_num_plans, model_data)
      benchmark_data.model_details.append(model_data)
      total += total1
      wins += wins1
      wins_over_triton += wins_over_triton1
      rel_perf += rel_perf1
      rel_perf_triton += rel_perf_triton1
      abs_improvements += abs_impr1
      rel_improvements += rel_improvements1
      unsupported += unsup1

  # whole benchmark data
  benchmark_data.total_num_cudnn_wins_over_triton = wins_over_triton
  benchmark_data.total_num_cudnn_wins_over_cublas = sum(m.num_cudnn_wins_over_cublas for m in benchmark_data.model_details)
  benchmark_data.total_num_fusions = total
  benchmark_data.geomean_cudnn_perf_vs_triton = (
    geometric_mean(rel_perf_triton) if rel_perf_triton else 0
  )
  benchmark_data.mean_cudnn_perf_vs_triton = (
    mean(rel_perf_triton) if rel_perf_triton else 0
  )
  
  # Add cuBLAS statistics
  all_rel_perf_cublas = []
  for model in benchmark_data.model_details:
    all_rel_perf_cublas.extend(model.rel_perf_vs_cublas)
  
  benchmark_data.geomean_cudnn_perf_vs_cublas = (
    geometric_mean(all_rel_perf_cublas) if all_rel_perf_cublas else 0
  )
  benchmark_data.mean_cudnn_perf_vs_cublas = (
    mean(all_rel_perf_cublas) if all_rel_perf_cublas else 0
  )
  
  benchmark_data.total_num_cudnn_wins = wins
  benchmark_data.total_num_unsupported = unsupported
  benchmark_data.geomean_cudnn_perf_vs_others = (
    geometric_mean(rel_perf) if rel_perf else 0
  )
  benchmark_data.mean_cudnn_perf_vs_others = mean(rel_perf) if rel_perf else 0
  benchmark_data.geomean_improvement = (
    geometric_mean(rel_improvements) if rel_improvements else 0
  )
  benchmark_data.mean_improvement = mean(rel_improvements) if rel_improvements else 0
  benchmark_data.max_improvement = max(rel_improvements) if rel_improvements else 0
  benchmark_data.total_improvement = sum(abs_improvements)

  return benchmark_data


def process_one_file(file_name: Path, binary, cudnn_num_plans, model_data):
  # read the proto
  if binary:
    try:
      proto_read = read_autotuning_results_file_binary(file_name)
    except Exception as e:
      logging.warning(
        f"{e}. if the file is text format, please refrain from using -b when you run the program"
      )
      proto_read = text_format.Parse(
        read_autotuning_results_file_txt(file_name),
        autotune_results_pb2.AutotuningLogs(),
      )
  else:
    try:
      proto_read = text_format.Parse(
        read_autotuning_results_file_txt(file_name),
        autotune_results_pb2.AutotuningLogs(),
      )
    except Exception as e:
      logging.warning(
        f"{e}. if the file is binary format, please specify option -b when you run the program"
      )
      proto_read = read_autotuning_results_file_binary(file_name)

  # sort based on fusion name
  # TODO: this is a string sort maybe we need a better way of sorting
  proto_read.logs.sort(key=lambda x: x.fusion_name)

  # collecting stats and details for each fusion
  is_duplicated_fusion_name = defaultdict(bool)
  n_cudnn_wins = 0
  n_cudnn_wins_over_triton = 0
  n_cudnn_wins_over_cublas = 0  # Add cuBLAS wins tracking
  n_unsupported = 0
  rel_perf = []
  rel_perf_triton = []
  rel_perf_cublas = []  # Add cuBLAS performance tracking
  abs_improvements = []
  rel_improvements = []
  num_fusions = 0
  cudnn_vs_triton = []
  cudnn_vs_cublas = []  # Add cuDNN vs cuBLAS tracking
  total_gemm_fusion_time = 0

  for log in proto_read.logs:
    name = log.fusion_name
    fusion_count = log.fusion_count
    num_fusions += 1
    hlo_path = find_file(file_name.parent, f".{name}.txt")
    if hlo_path is not None:
      computation = describe_hlo(hlo_path)
    else:
      logging.warning(f"hlo not found for {name}")
      computation = ""
    if is_duplicated_fusion_name[name]:
      continue
    is_duplicated_fusion_name[name] = True
    t_triton = float("inf")
    t_cublas = float("inf")
    t_cudnn = float("inf")
    cudnn_plan = None
    triton_config = None
    cudnn_plan_time = [np.inf for _ in range(cudnn_num_plans)]
    for result in log.results:
      run_time = result.run_time.nanos // 1000  # use microseconds
      if run_time == -1:
        run_time = float("inf")
      if result.HasField("triton"):
        if t_triton > run_time:
          t_triton = run_time
          triton_config = result.triton
      elif result.HasField("gemm"):
        if t_cublas > run_time:
          t_cublas = run_time
      elif result.HasField("algorithm"):
        if t_cudnn > run_time:
          t_cudnn = run_time
          cudnn_plan = result.algorithm.algo_id
        cudnn_plan_time[result.algorithm.algo_id] = run_time
    backends_map = {"cuDNN": t_cudnn, "Triton": t_triton, "cuBLAS": t_cublas}
    backend_choice = min(backends_map, key=backends_map.get)
    min_time = backends_map[backend_choice]

    if t_cudnn != float("inf") and t_triton != float("inf"):
      # only capture the diff if this fusion is supported by both cudnn and triton
      cudnn_vs_triton.append(t_triton / t_cudnn)

    if t_cudnn != float("inf") and t_cublas != float("inf"):
      # only capture the diff if this fusion is supported by both cudnn and cublas
      cudnn_vs_cublas.append(t_cublas / t_cudnn)

    if triton_config is not None:
      triton_config = [
        getattr(triton_config, x) for x in triton_config.DESCRIPTOR.fields_by_name
      ]
    else:
      triton_config = ["-"]
    t_min_non_cudnn = min(t_triton, t_cublas)
    rel_perf1 = None
    rel_perf_triton1 = None
    rel_perf_cublas1 = None  # Add cuBLAS performance ratio
    abs_improvement = None
    status = ""
    if not math.isfinite(t_cudnn):
      n_unsupported += 1
      status = f"! {t_cublas / t_triton:.1f}x"
    else:
      rel_perf1 = t_min_non_cudnn / t_cudnn
      rel_perf_triton1 = t_triton / t_cudnn
      rel_perf_cublas1 = t_cublas / t_cudnn  # Add cuBLAS performance ratio
      if t_cudnn < t_triton:
        n_cudnn_wins_over_triton += 1
      if t_cudnn < t_cublas:
        n_cudnn_wins_over_cublas += 1  # Track cuDNN wins over cuBLAS
      if t_cudnn < t_min_non_cudnn:
        n_cudnn_wins += 1
        abs_improvement = int(t_min_non_cudnn - t_cudnn)
        status = f"{rel_perf1:.2f}x = {abs_improvement} us"
      else:
        if t_cublas > t_triton:
          r = t_triton / t_cudnn
          if 0.99 <= r <= 1.01:
            status = "=T"
          else:
            status = f"{r:.2f}*T"
        else:
          r = t_cublas / t_cudnn
          if 0.99 <= r <= 1.01:
            status = "=C"
          else:
            status = f"{r:.2f}*C"
        if t_triton < AutotuningConstants.SMALL_FUSION_THRESHOLD_US.value:
          status += ", small"
    if cudnn_plan is not None:
      cudnn_plan = str(cudnn_plan)
    else:
      cudnn_plan = "-"

    fusion_data = FusionData(
      fusion_name=name,
      fusion_count=fusion_count,
      backend_choice=backend_choice,
      cudnn_exec_time=t_cudnn,
      triton_exec_time=t_triton,
      cublas_exec_time=t_cublas,
      min_time=min_time,
      cudnn_plan=cudnn_plan,
      triton_config=triton_config[:],
      status=status,
      computation=computation,
      cudnn_plan_time=cudnn_plan_time[:],
    )
    model_data.fusion_details.append(fusion_data)
    if rel_perf1 is not None:
      rel_perf += [rel_perf1]
      rel_perf_triton += [rel_perf_triton1]
      rel_perf_cublas += [rel_perf_cublas1]  # Add cuBLAS performance ratio
    if abs_improvement is not None:
      abs_improvements += [abs_improvement * fusion_count]
      rel_improvements += [rel_perf1]
    if backend_choice != "cuBLAS":
      total_gemm_fusion_time += fusion_count * min_time

  model_data.num_fusions = num_fusions
  model_data.num_cudnn_wins = n_cudnn_wins
  model_data.num_cudnn_wins_over_triton = n_cudnn_wins_over_triton
  model_data.num_cudnn_wins_over_cublas = n_cudnn_wins_over_cublas  # Add cuBLAS wins tracking
  model_data.num_unsupported = n_unsupported
  model_data.rel_perf = rel_perf[:]
  model_data.rel_perf_vs_triton = rel_perf_triton[:]
  model_data.rel_perf_vs_cublas = rel_perf_cublas[:]  # Add cuBLAS performance tracking
  model_data.abs_improvement = abs_improvements[:]
  model_data.rel_improvement = rel_improvements[:]
  model_data.total_improvement = int(sum(abs_improvements))
  model_data.cudnn_vs_triton = cudnn_vs_triton[:]
  model_data.cudnn_vs_cublas = cudnn_vs_cublas[:]  # Add cuDNN vs cuBLAS tracking
  model_data.total_gemm_fusion_time = total_gemm_fusion_time
  model_data.improvement_pct_total_gemm = (
    int(100.0 * model_data.total_improvement / total_gemm_fusion_time)
    if total_gemm_fusion_time
    else 0
  )

  return (
    num_fusions,
    n_cudnn_wins,
    n_cudnn_wins_over_triton,
    rel_perf,
    rel_perf_triton,
    abs_improvements,
    rel_improvements,
    n_unsupported,
  )
