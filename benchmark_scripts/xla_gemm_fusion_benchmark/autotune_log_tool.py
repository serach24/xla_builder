import argparse
from collections import defaultdict
import dataclasses
import io
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text
import json


from .autotune_log_reader import read_autotune_logs
from .plots import (
  plot_cudnn_heuristics_quality_one_fusion,
  plot_cudnn_heuristics_quality_all_fusions,
  plot_triton_vs_cudnn,
  plot_pie_chart_backend_choice,
  plot_bar_chart_diff_cudnn_triton,
)


def make_table(is_concise, is_no_color):
  if is_no_color:
    table = Table(show_header=True)
  else:
    table = Table(show_header=True, header_style="bold magenta")
  table.add_column("Fusion" if is_concise else "HLO Fusion Op Name", justify="left")
  table.add_column("Count" if is_concise else "Fusion Count", justify="right")
  if not is_concise:
    table.add_column("Backend Choice", justify="right")
  table.add_column("cuDNN" if is_concise else "cuDNN Exec Time", justify="right")
  table.add_column("Plan" if is_concise else "cuDNN plan", justify="right")
  table.add_column("Triton" if is_concise else "Triton Exec Time", justify="right")
  if not is_concise:
    table.add_column("Triton config", justify="right")
  table.add_column("cuBLAS" if is_concise else "cuBLAS Exec Time", justify="right")
  table.add_column("Status", justify="right")
  table.add_column("Computation", justify="right")
  return table


def get_theme():
  degree = [
    "chartreuse1",
    "pale_green1",
    "chartreuse2",
    "dark_slate_gray1",
    "steel_blue1",
    "green_yellow",
    "bright_yellow",
    "bright_red",
  ]
  return degree


def percentage_difference(v1, v2):
  pd = (abs(v1 - v2) / ((v1 + v2) / 2)) * 100
  return pd


def stylize(backend_time, min_time, threshold, is_no_color, show_pd):
  if is_no_color:
    return str(backend_time)
  stylized_text = Text(str(backend_time))
  degree = get_theme()
  if backend_time == float("inf"):
    stylized_text.stylize("on red")
    return stylized_text
  difference = percentage_difference(backend_time, min_time)
  tick = int(difference // threshold)
  if backend_time == min_time:
    stylized_text.stylize(degree[0])
    return stylized_text
  if tick < len(degree):
    stylized_text.stylize(degree[tick])
    style = degree[tick]
  else:
    stylized_text.stylize(degree[-1])
    style = degree[-1]
  if show_pd:
    pd_str = "(+" + str(f"{difference:.2f}") + "%)"
    pd_text = Text(pd_str)
    pd_text.stylize(style)
    stylized_text.append_text(pd_text)
  return stylized_text


DEFAULT_THRESHOLD = 10
DEFAULT_NUM_PLANS = 10


def process(
  input_path: Path,
  autotuning_log_name,
  json_file_name=None,
  text_output_file=None,
  threshold=DEFAULT_THRESHOLD,
  cudnn_num_plans=DEFAULT_NUM_PLANS,
  plot_dir=None,
  show_pd=False,
  concise=True,
  binary=False,
  no_color=True,
):
  is_plot = plot_dir is not None

  benchmark_data = read_autotune_logs(
    input_path, binary, cudnn_num_plans, autotuning_log_name
  )

  if json_file_name:
    benchmark_data_dict = dataclasses.asdict(benchmark_data)
    with open(json_file_name, "w") as json_file:
      json.dump(benchmark_data_dict, json_file, indent=2)

  # plot details
  if is_plot:
    if input_path.is_file():
      plots_path = input_path.parent / plot_dir
    else:
      plots_path = input_path / plot_dir
    plots_path.mkdir(parents=True, exist_ok=True)
    all_cudnn_vs_triton = []
    all_backend_count = defaultdict(int)

  # print the table
  out = io.StringIO()
  for model_data in benchmark_data.model_details:
    if is_plot:
      if model_data.model_name is not None:
        model_plots_path = plots_path / Path(model_data.model_name)
        model_plots_path.mkdir(parents=True, exist_ok=True)
      else:
        model_plots_path = plots_path
      all_cudnn_plans_times = []
      all_cudnn_plans_fname = []
    if len(benchmark_data.model_details) > 1:
      print(model_data.model_name, file=out)

    # initialize table
    table = make_table(concise, no_color)

    for fusion_data in model_data.fusion_details:
      name = fusion_data.fusion_name
      if concise:
        try:
          name = name.split(".")[1]
        except IndexError:
          pass
      row_entries = [name, str(fusion_data.fusion_count)]
      if not concise:
        row_entries += [fusion_data.backend_choice]
      row_entries += [
        stylize(
          fusion_data.cudnn_exec_time,
          fusion_data.min_time,
          threshold,
          no_color,
          show_pd,
        ),
        str(fusion_data.cudnn_plan),
        stylize(
          fusion_data.triton_exec_time,
          fusion_data.min_time,
          threshold,
          no_color,
          show_pd,
        ),
      ]
      if not concise:
        row_entries += [str(fusion_data.triton_config)]
      row_entries += [
        stylize(
          fusion_data.cublas_exec_time,
          fusion_data.min_time,
          threshold,
          no_color,
          show_pd,
        ),
        fusion_data.status,
        fusion_data.computation,
      ]
      table.add_row(*row_entries)

      # plot for fusion level details
      if is_plot:
        if fusion_data.cudnn_plan != "-":  # otherwise all plans failed
          plot_cudnn_heuristics_quality_one_fusion(
            model_plots_path,
            fusion_data.fusion_name + ".svg",
            fusion_data.cudnn_plan_time,
          )
          all_cudnn_plans_times.append(fusion_data.cudnn_plan_time)
          all_cudnn_plans_fname.append(name)
        all_backend_count[fusion_data.backend_choice] += fusion_data.fusion_count

    console = Console(width=200, file=out)
    console.print(table)

    # plot for model level details
    if is_plot:
      if len(all_cudnn_plans_times) > 0:
        plot_cudnn_heuristics_quality_all_fusions(
          model_plots_path, all_cudnn_plans_times, all_cudnn_plans_fname
        )
      if len(model_data.cudnn_vs_triton) > 0:
        plot_triton_vs_cudnn(model_plots_path, sorted(model_data.cudnn_vs_triton))
        all_cudnn_vs_triton.extend(model_data.cudnn_vs_triton[:])

    print(
      f"cuDNN wins: {model_data.num_cudnn_wins} / {model_data.num_fusions}", file=out
    )
    print(
      f"cuDNN wins over Triton: {model_data.num_cudnn_wins_over_triton} / {model_data.num_fusions}",
      file=out,
    )
    print(f"Total improvement: {model_data.total_improvement} us\n", file=out)

  # plot for benchmark level details
  if is_plot:
    plot_pie_chart_backend_choice(plots_path, backend_count=all_backend_count)
    plot_bar_chart_diff_cudnn_triton(plots_path, sorted(all_cudnn_vs_triton))

  print(
    f"Total cuDNN wins over Triton: {benchmark_data.total_num_cudnn_wins_over_triton} / {benchmark_data.total_num_fusions}",
    file=out,
  )
  print(
    f"Geomean, mean cuDNN performance vs Triton: {benchmark_data.geomean_cudnn_perf_vs_triton:.2f}x, {benchmark_data.mean_cudnn_perf_vs_triton:.2f}x",
    file=out,
  )
  print(
    f"\nTotal cuDNN wins: {benchmark_data.total_num_cudnn_wins} / {benchmark_data.total_num_fusions}; unsupported: {benchmark_data.total_num_unsupported}",
    file=out,
  )
  print(
    f"Geomean, mean cuDNN performance vs other backends: {benchmark_data.geomean_cudnn_perf_vs_others:.2f}x, {benchmark_data.mean_cudnn_perf_vs_others:.2f}x",
    file=out,
  )
  print(
    f"Geomean, mean, max improvement: {benchmark_data.geomean_improvement:.2f}x, {benchmark_data.mean_improvement:.2f}x, {benchmark_data.max_improvement:.2f}x",
    file=out,
  )
  print(f"Total improvement: {benchmark_data.total_improvement} us", file=out)

  out = out.getvalue()
  if text_output_file:
    open(text_output_file, "wt").write(out)
  else:
    print(out)


def main():
  # parse args
  parser = argparse.ArgumentParser(
    description="illustrate GEMM fusion autotuning results in XLA in a human readable format",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument("input", dest="input_path", help="Input file or folder path")
  parser.add_argument(
    "-b", "--binary", action="store_true", help="set if proto is in binary format"
  )
  parser.add_argument(
    "--threshold",
    type=float,
    default=DEFAULT_THRESHOLD,
    dest="threshold",
    help="percentage threshold to highlight",
  )
  parser.add_argument(
    "-c",
    "--concise",
    action="store_true",
    help="set if you want to print table with minimal header, this option is helpful if you want to copy the table in a text document",
  )
  parser.add_argument(
    "--no_color",
    action="store_true",
    help="using this option when you do not need to stylize the table with colors",
  )
  parser.add_argument(
    "--percentage_difference",
    action="store_true",
    dest="show_pd",
    help="using this option shows the percentage difference of time with the minimum",
  )
  parser.add_argument(
    "--no_sort",
    action="store_true",
    help="no sorting based on fusion name and use the order in the proto file",
  )
  parser.add_argument(
    "--plot",
    type=str,
    dest="plot_dir",
    help="directory name to store the plots. no plots are generated in case --plot is not set",
  )
  parser.add_argument(
    "--cudnn_num_plans",
    type=int,
    default=DEFAULT_NUM_PLANS,
    help="maximum number of plans for cuDNN, used in plotting",
  )
  parser.add_argument(
    "--autotuning_log",
    type=str,
    default="autotuning_log.txt",
    dest="autotuning_log_name",
    help="file name for autotuning logs",
  )
  parser.add_argument(
    "--json",
    type=str,
    dest="json_file_name",
    help="file name for json dump of the logs. no json dump in case --json is not set",
  )
  args = parser.parse_args()
  args.input_path = Path(args.input_path)
  process(*args)
