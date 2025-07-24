from dataclasses import dataclass, field
from typing import List, Any, Optional
from enum import Enum


@dataclass
class FusionData:
  """
  contains details for a single fusion.  in case you need to add more details at
  individual fusion level, you should add them as fields in this dataclass.
  """

  fusion_name: Optional[str] = field(default=None)
  fusion_count: Optional[int] = field(default=None)
  backend_choice: Optional[str] = field(default=None)
  cudnn_exec_time: Optional[float] = field(default=None)
  triton_exec_time: Optional[float] = field(default=None)
  cublas_exec_time: Optional[float] = field(default=None)
  min_time: Optional[float] = field(default=None)
  cudnn_plan: Optional[str] = field(default=None)
  status: Optional[str] = field(default=None)
  computation: Optional[str] = field(default=None)
  triton_config: List[Any] = field(default_factory=list)
  cudnn_plan_time: List[float] = field(default_factory=list)


@dataclass
class ModelData:
  """
  contains details for a single model. in case you need to add more details at
  individual model level, you should add them as fields in this dataclass.
  """

  model_name: Optional[str] = field(default=None)
  num_fusions: Optional[int] = field(default=None)
  num_cudnn_wins: Optional[int] = field(default=None)
  num_cudnn_wins_over_triton: Optional[int] = field(default=None)
  num_cudnn_wins_over_cublas: Optional[int] = field(default=None)  # Add cuBLAS wins tracking
  num_unsupported: Optional[int] = field(default=None)
  total_improvement: Optional[int] = field(default=None)
  cudnn_vs_triton: List[float] = field(default_factory=list)
  cudnn_vs_cublas: List[float] = field(default_factory=list)  # Add cuDNN vs cuBLAS tracking
  rel_perf: List[float] = field(default_factory=list)
  rel_perf_vs_triton: List[float] = field(default_factory=list)
  rel_perf_vs_cublas: List[float] = field(default_factory=list)  # Add cuBLAS performance tracking
  abs_improvement: List[int] = field(default_factory=list)
  rel_improvement: List[float] = field(default_factory=list)
  fusion_details: List[FusionData] = field(default_factory=list)
  total_gemm_fusion_time: Optional[int] = field(default=None)
  improvement_pct_total_gemm: Optional[int] = field(default=None)


@dataclass
class BenchmarkData:
  """
  contains details for a benchmark. when you run the tool on a directory containing
  multiple models--each contain autotuning_log.txt--, you can expect this dataclass
  getting populated with details summarizing all models. in case you need to add more
  details for a benchmark, you should add them as fields in this dataclass.
  """

  total_num_cudnn_wins_over_triton: Optional[int] = field(default=None)
  total_num_cudnn_wins_over_cublas: Optional[int] = field(default=None)  # Add cuBLAS wins tracking
  total_num_fusions: Optional[int] = field(default=None)
  geomean_cudnn_perf_vs_triton: Optional[float] = field(default=None)
  mean_cudnn_perf_vs_triton: Optional[float] = field(default=None)
  geomean_cudnn_perf_vs_cublas: Optional[float] = field(default=None)  # Add cuBLAS performance tracking
  mean_cudnn_perf_vs_cublas: Optional[float] = field(default=None)  # Add cuBLAS performance tracking
  total_num_cudnn_wins: Optional[int] = field(default=None)
  total_num_unsupported: Optional[int] = field(default=None)
  geomean_cudnn_perf_vs_others: Optional[float] = field(default=None)
  mean_cudnn_perf_vs_others: Optional[float] = field(default=None)
  geomean_improvement: Optional[float] = field(default=None)
  mean_improvement: Optional[float] = field(default=None)
  max_improvement: Optional[float] = field(default=None)
  total_improvement: Optional[int] = field(default=None)
  model_details: List[ModelData] = field(default_factory=list)


class AutotuningConstants(Enum):
  SMALL_FUSION_THRESHOLD_US = 50
