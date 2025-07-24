"""
Report configuration and comparison mode handling for XLA GEMM Fusion Benchmark.
"""

import os
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class ComparisonConfig:
    """Configuration for backend comparison in reports."""
    
    # Backend being compared against cuDNN
    backend_name: str
    
    # Field names in the data structures
    wins_field: str  # e.g., "num_cudnn_wins_over_triton"
    rel_perf_field: str  # e.g., "rel_perf_vs_triton"
    comparison_data_field: str  # e.g., "cudnn_vs_triton"
    
    # Summary statistics field names
    total_wins_field: str  # e.g., "total_num_cudnn_wins_over_triton"
    geomean_field: str  # e.g., "geomean_cudnn_perf_vs_triton"
    mean_field: str  # e.g., "mean_cudnn_perf_vs_triton"
    
    # Plot file names
    comparison_plot_file: str  # e.g., "cudnn_vs_triton_performance.svg"
    summary_plot_file: str  # e.g., "all_cudnn_vs_triton.svg"
    
    # Display colors for charts
    chart_color: str


def get_comparison_config() -> ComparisonConfig:
    """Get the comparison configuration based on environment variable."""
    
    compare_cublas = os.getenv("COMPARE_CUBLAS", "0") == "1"
    
    if compare_cublas:
        return ComparisonConfig(
            backend_name="cuBLAS",
            wins_field="num_cudnn_wins_over_cublas",
            rel_perf_field="rel_perf_vs_cublas",
            comparison_data_field="cudnn_vs_cublas",
            total_wins_field="total_num_cudnn_wins_over_cublas",
            geomean_field="geomean_cudnn_perf_vs_cublas",
            mean_field="mean_cudnn_perf_vs_cublas",
            comparison_plot_file="cudnn_vs_cublas_performance.svg",
            summary_plot_file="all_cudnn_vs_cublas.svg",
            chart_color="orange"
        )
    else:
        return ComparisonConfig(
            backend_name="Triton",
            wins_field="num_cudnn_wins_over_triton",
            rel_perf_field="rel_perf_vs_triton",
            comparison_data_field="cudnn_vs_triton",
            total_wins_field="total_num_cudnn_wins_over_triton",
            geomean_field="geomean_cudnn_perf_vs_triton",
            mean_field="mean_cudnn_perf_vs_triton",
            comparison_plot_file="cudnn_vs_triton_performance.svg",
            summary_plot_file="all_cudnn_vs_triton.svg",
            chart_color="skyblue"
        )


def prepare_model_summary(model_detail: Dict[str, Any], e2e_times: Dict[str, Any], 
                         model_name: str, config: ComparisonConfig) -> Dict[str, str]:
    """Prepare model summary data for HTML template."""
    
    model_summary = {
        k: str(model_detail[k])
        for k in (
            "num_cudnn_wins",
            config.wins_field,
            "num_fusions", 
            "total_improvement",
            "total_gemm_fusion_time",
            "improvement_pct_total_gemm",
        )
    }
    
    # Handle None values from failed nsys report processing
    e2e_data = e2e_times.get(model_name) if model_name in e2e_times else None
    e2e_time = e2e_data[0] if e2e_data is not None else None
    model_summary["e2e_time"] = str(e2e_time) if e2e_time else "-"
    model_summary["gemm_pct_e2e"] = (
        str(int(100.0 * int(model_detail["total_gemm_fusion_time"]) / e2e_time))
        if e2e_time
        else "-"
    )
    
    return model_summary


def prepare_summary_statistics(benchmark_data: Dict[str, Any], config: ComparisonConfig) -> Dict[str, str]:
    """Prepare summary statistics for HTML template."""
    
    def fmt_2f(x):
        return "{:.2f}".format(x)
    
    summary = {}
    
    # Add comparison-specific fields
    summary[config.total_wins_field] = str(benchmark_data[config.total_wins_field])
    summary[config.geomean_field] = fmt_2f(benchmark_data[config.geomean_field])
    summary[config.mean_field] = fmt_2f(benchmark_data[config.mean_field])
    summary["comparison_name"] = config.backend_name
    summary["comparison_plot"] = config.summary_plot_file
    
    # Add common fields
    summary["total_num_fusions"] = str(benchmark_data["total_num_fusions"])
    summary["total_num_cudnn_wins"] = str(benchmark_data["total_num_cudnn_wins"])
    summary["total_num_unsupported"] = str(benchmark_data["total_num_unsupported"])
    summary["geomean_cudnn_perf_vs_others"] = fmt_2f(benchmark_data["geomean_cudnn_perf_vs_others"])
    summary["mean_cudnn_perf_vs_others"] = fmt_2f(benchmark_data["mean_cudnn_perf_vs_others"])
    summary["geomean_improvement"] = fmt_2f(benchmark_data["geomean_improvement"])
    summary["mean_improvement"] = fmt_2f(benchmark_data["mean_improvement"])
    summary["max_improvement"] = fmt_2f(benchmark_data["max_improvement"])
    summary["total_improvement"] = str(benchmark_data["total_improvement"])
    
    return summary 