from collections import defaultdict
import json
import os
from pathlib import Path
from jinja2 import Environment, PackageLoader, select_autoescape

from .report_config import get_comparison_config, prepare_model_summary, prepare_summary_statistics


class Summary:
  _data = defaultdict(str)

  def __getitem__(self, name):
    return self._data[name]

  def __getattr__(self, name):
    return self._data[name]

  def __setitem__(self, name, value):
    assert name not in self._data
    self._data[name] = value

  def __setattr__(self, name, value):
    return self.__setitem__(name, value)


def configure_jinja2():
  env = Environment(
    loader=PackageLoader("xla_gemm_fusion_benchmark", "templates"),
    autoescape=select_autoescape(["html"]),
  )
  env.globals.update(zip=zip, str=str, enumerate=enumerate)
  template = env.get_template("template.html")
  return env, template


def get_link(root_path: Path, path: Path, name_pattern: str):
  files = list(path.glob(name_pattern))
  if len(files) == 1:
    return str(os.path.relpath(files[0], root_path))
  elif len(files) == 0:
    return None
  else:
    raise IndexError(f"Unexpected multiple files: {name_pattern}")


def generate_html_report(path: Path, benchmark_data, e2e_times):
  """Generate HTML report with configurable backend comparison."""
  
  # Get comparison configuration (Triton vs cuBLAS)
  config = get_comparison_config()
  compare_cublas = config.backend_name == "cuBLAS"
  
  tables = []

  for model_detail in benchmark_data["model_details"]:
    model_name = model_detail["model_name"]
    model_plot_path = path / "plots" / model_name
    links = {}
    rows = []

    for id_fusion, fusion_detail in enumerate(model_detail["fusion_details"]):
      fusion_name = fusion_detail["fusion_name"]
      links[id_fusion] = {
        "cuDNN time": get_link(path, model_plot_path, f"*{fusion_name}.svg"),
        "Name": os.path.relpath(
          next((path / model_name).glob(f"*{fusion_name}*.svg")), path
        ),
      }
      rows.append(
        [
          fusion_detail[x]
          for x in (
            "fusion_name",
            "fusion_count",
            "backend_choice",
            "cudnn_exec_time",
            "cudnn_plan",
            "triton_exec_time",
            "triton_config",
            "cublas_exec_time",
            "status",
            "computation",
          )
        ]
      )

    # Prepare model summary using the config
    model_summary = prepare_model_summary(model_detail, e2e_times, model_name, config)

    tables.append(
      {
        "name": model_name,
        "columns": [
          "Name",
          "Call count est.",
          "Fastest backend",
          "cuDNN time",
          "cuDNN plan id",
          "Triton time",
          "Triton config",
          "cuBLAS time",
          "Status",
          "Computation",
        ],
        "rows": rows,
        "links": links,
        "summary": model_summary,
        "colors": {},
        "cudnn_vs_comparison_link": get_link(
          path, model_plot_path, config.comparison_plot_file
        ),
        "cudnn_heuristics_quality_link": get_link(
          path, model_plot_path, "cudnn_heuristics_quality.svg"
        ),
        "comparison_name": config.backend_name,
      }
    )

  # Prepare summary statistics using the config
  summary_dict = prepare_summary_statistics(benchmark_data, config)
  
  # Convert to Summary object for template compatibility
  summary = Summary()
  for key, value in summary_dict.items():
    summary[key] = value

  env, template = configure_jinja2()
  html_content = template.render(
    title="XLA GEMM Fusion Benchmark Report",
    table_title="Individual benchmarks",
    tables=tables,
    summary=summary,
    test_info=json.load(open(path / "test_info.json")),
    compilation_time={"total": open(path / "time.txt").read()},
    compare_cublas=compare_cublas,
  )

  with open(path / "benchmark_result.html", "w") as f:
    f.write(html_content)
