"""
Text report generation utilities for XLA GEMM Fusion Benchmark.
"""

from .report_config import get_comparison_config


def generate_comparison_text(model_data, benchmark_data, config):
    """Generate comparison text for reports based on the configuration."""
    
    text_lines = []
    
    # Per-model comparison
    text_lines.append(f"cuDNN wins: {model_data.num_cudnn_wins} / {model_data.num_fusions}")
    
    if config.backend_name == "cuBLAS":
        text_lines.append(
            f"cuDNN wins over cuBLAS: {model_data.num_cudnn_wins_over_cublas} / {model_data.num_fusions}"
        )
    else:
        text_lines.append(
            f"cuDNN wins over Triton: {model_data.num_cudnn_wins_over_triton} / {model_data.num_fusions}"
        )
    
    text_lines.append(f"Total improvement: {model_data.total_improvement} us\n")
    
    return text_lines


def generate_summary_text(benchmark_data, config):
    """Generate summary text for reports based on the configuration."""
    
    text_lines = []
    
    # Overall summary
    if config.backend_name == "cuBLAS":
        total_wins = getattr(benchmark_data, config.total_wins_field, 0)
        geomean_perf = getattr(benchmark_data, config.geomean_field, 0.0)
        mean_perf = getattr(benchmark_data, config.mean_field, 0.0)
        
        text_lines.extend([
            f"Total cuDNN wins over cuBLAS: {total_wins} / {benchmark_data.total_num_fusions}",
            f"Geomean, mean cuDNN performance vs cuBLAS: {geomean_perf:.2f}x, {mean_perf:.2f}x",
        ])
    else:
        text_lines.extend([
            f"Total cuDNN wins over Triton: {benchmark_data.total_num_cudnn_wins_over_triton} / {benchmark_data.total_num_fusions}",
            f"Geomean, mean cuDNN performance vs Triton: {benchmark_data.geomean_cudnn_perf_vs_triton:.2f}x, {benchmark_data.mean_cudnn_perf_vs_triton:.2f}x",
        ])
    
    # Common summary
    text_lines.extend([
        f"\nTotal cuDNN wins: {benchmark_data.total_num_cudnn_wins} / {benchmark_data.total_num_fusions}; unsupported: {benchmark_data.total_num_unsupported}",
        f"Geomean, mean cuDNN performance vs other backends: {benchmark_data.geomean_cudnn_perf_vs_others:.2f}x, {benchmark_data.mean_cudnn_perf_vs_others:.2f}x",
        f"Geomean, mean, max improvement: {benchmark_data.geomean_improvement:.2f}x, {benchmark_data.mean_improvement:.2f}x, {benchmark_data.max_improvement:.2f}x",
        f"Total improvement: {benchmark_data.total_improvement} us"
    ])
    
    return text_lines


def get_plot_functions(config):
    """Get the appropriate plotting functions based on configuration."""
    
    if config.backend_name == "cuBLAS":
        from .plots import plot_cublas_vs_cudnn, plot_bar_chart_diff_cudnn_cublas
        return plot_cublas_vs_cudnn, plot_bar_chart_diff_cudnn_cublas
    else:
        from .plots import plot_triton_vs_cudnn, plot_bar_chart_diff_cudnn_triton
        return plot_triton_vs_cudnn, plot_bar_chart_diff_cudnn_triton 