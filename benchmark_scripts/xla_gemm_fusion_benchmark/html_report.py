from collections import defaultdict
import json
import os
from pathlib import Path
from jinja2 import Environment, PackageLoader, select_autoescape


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

    model_summary = {
      k: str(model_detail[k])
      for k in (
        "num_cudnn_wins",
        "num_cudnn_wins_over_triton",
        "num_fusions",
        "total_improvement",
        "total_gemm_fusion_time",
        "improvement_pct_total_gemm",
      )
    }
    e2e_time = e2e_times[model_name][0] if model_name in e2e_times else None
    model_summary["e2e_time"] = str(e2e_time) if e2e_time else "-"
    model_summary["gemm_pct_e2e"] = (
      str(int(100.0 * int(model_detail["total_gemm_fusion_time"]) / e2e_time))
      if e2e_time
      else "-"
    )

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
        "cudnn_vs_triton_link": get_link(
          path, model_plot_path, "cudnn_vs_triton_performance.svg"
        ),
        "cudnn_heuristics_quality_link": get_link(
          path, model_plot_path, "cudnn_heuristics_quality.svg"
        ),
      }
    )

  summary = Summary()

  def add(x, fmt):
    summary[x] = fmt(benchmark_data[x])

  def fmt_2f(x):
    return "{:.2f}".format(x)

  add("total_num_cudnn_wins_over_triton", str)
  add("total_num_fusions", str)
  add("geomean_cudnn_perf_vs_triton", fmt_2f)
  add("mean_cudnn_perf_vs_triton", fmt_2f)
  add("total_num_cudnn_wins", str)
  add("total_num_unsupported", str)
  add("geomean_cudnn_perf_vs_others", fmt_2f)
  add("mean_cudnn_perf_vs_others", fmt_2f)
  add("geomean_improvement", fmt_2f)
  add("mean_improvement", fmt_2f)
  add("max_improvement", fmt_2f)
  add("total_improvement", str)

  env, template = configure_jinja2()
  html_content = template.render(
    title="XLA GEMM Fusion Benchmark Report",
    table_title="Individual benchmarks",
    tables=tables,
    summary=summary,
    test_info=json.load(open(path / "test_info.json")),
    compilation_time={"total": open(path / "time.txt").read()},
  )

  with open(path / "benchmark_result.html", "w") as f:
    f.write(html_content)
