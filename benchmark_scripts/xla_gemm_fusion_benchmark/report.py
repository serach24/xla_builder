import argparse
import graphviz
import json
import os
from pathlib import Path
import subprocess

from . import get_logo
from . import autotune_log_tool
from .html_report import generate_html_report
import nsys_jax_xla.e2e_time

DEFAULT_LOG_FILE_NAME = "autotuning_log.txt"


def convert_dot_to_svg(src_path, out_base_path):
  subdirectories = [x[0] for x in os.walk(src_path)]
  for d in subdirectories:
    rel_src_path = os.path.relpath(d, src_path)
    out_dir_path = Path(out_base_path) / Path(rel_src_path)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    for dot_file in Path(d).glob("*.dot"):
      dot_file_name = os.path.basename(str(dot_file))
      svg_file_name = dot_file_name.replace(".dot", "")
      svg_file_path = out_dir_path / svg_file_name
      graph = graphviz.Source(open(dot_file, "r").read())
      graph.render(svg_file_path, format="svg", cleanup=True)
      dot_file.unlink()
      svg_file_path = str(svg_file_path) + ".svg"
      compressed = subprocess.check_output(["scour", svg_file_path])
      open(svg_file_path, "wb").write(compressed)


def generate(path: Path):
  json_log_file_name = DEFAULT_LOG_FILE_NAME.replace(".txt", ".json")
  convert_dot_to_svg(path, path)
  # JSON and plots
  autotune_log_tool.process(
    input_path=path,
    json_file_name=path / json_log_file_name,
    plot_dir="plots",
    autotuning_log_name=DEFAULT_LOG_FILE_NAME,
    text_output_file=path / "report.txt",
  )
  json_data = json.load(open(path / json_log_file_name, "r"))
  e2e_times = nsys_jax_xla.e2e_time.process_tree(path)
  if e2e_times:
    json.dump(e2e_times, open(path / "e2e.json", "wt"))
  generate_html_report(path, json_data, e2e_times)


def main():
  parser = argparse.ArgumentParser(
    description="GEMM fusion autotuner report tool",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
    "input", type=str, help="Path to the directory to process", nargs="?", default="."
  )
  print(get_logo())
  args = parser.parse_args()
  generate(Path(args.input))


if __name__ == "__main__":
  main()
