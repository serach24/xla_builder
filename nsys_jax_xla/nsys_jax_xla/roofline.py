#!/usr/bin/env python3

import argparse
import logging
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

import pandas as pd


def extract_gpu_properties(gpu_info_file: Path):
  df = pd.read_parquet(gpu_info_file)
  name = df["name"].values[0]
  mib_per_us = df["memoryBandwidth"].values[0] / (1024 * 1024 * 1000 * 1000)
  if name == "NVIDIA RTX 4000 Ada Generation":
    mflop_per_us = 82
  elif name.startswith("NVIDIA A100"):
    mflop_per_us = 312
  else:
    mflop_per_us = 990  # H100 SXM
  # FIXME: depends on compute dtype
  logging.warning(
    f"Assuming {mflop_per_us} MFLop/us for compute roofline, adjust the value if needed."
  )
  print(f"{name}: {mib_per_us:.2f} MiB/us")
  return mib_per_us, mflop_per_us


def compute_roofline(
  costs_file: Path, model_times: pd.DataFrame, trace_file: Path, gpu_info_file: Path
):
  mib_per_us, mflop_per_us = extract_gpu_properties(gpu_info_file)
  costs = pd.read_csv(
    costs_file,
    index_col=0,
    names=["deduplicated name", "bytes", "flop"],
    skiprows=1,
    skipfooter=1,
    engine="python",
  )
  assert costs.index.is_unique
  costs["MiB"] = costs["bytes"].astype("int64") / (1024 * 1024)
  costs["Mflop"] = costs["flop"].astype("int64") / 1e6
  costs = costs.drop(columns=["flop", "bytes"])

  df = pd.read_parquet(trace_file)
  picked_parent_id = df[df["Stack Level"] == 0].iloc[1].name
  df = df[
    (df["Stack Level"] == 1)
    & (df["Children Count"] == 0)
    & (df["Parent ID"] == picked_parent_id)
  ]
  # assert df['Start'].is_monotonic_increasing

  # TODO: also extract e2e program duration and add kernel % of e2e column

  df["hlo"] = df["Text"].str.extract(r"hlo_op=(.*)#")
  assert set(df["hlo"]).issubset(costs.index)
  df["duration_us"] = (df["End"] - df["Start"]) / 1000
  df = df[["hlo", "duration_us"]]

  df["count"] = df["hlo"].map(df["hlo"].value_counts())
  df = df.groupby(["hlo"]).agg({"duration_us": "mean", "count": "first"})
  df = df.drop(df[df["duration_us"] == 0].index)
  assert df.index.is_unique

  df = df.merge(costs, how="left", left_index=True, right_index=True)
  df = df.merge(model_times, how="left", left_index=True, right_index=True)

  df = df.groupby(["deduplicated name"]).agg(
    {
      "duration_us": "mean",
      "count": "sum",
      "MiB": "first",
      "Mflop": "first",
      "model_time_us": "min",
    }
  )

  df["mem %"] = (100 * df["MiB"] / (df["duration_us"] * mib_per_us)).astype("int")
  df["flop %"] = (
    100 * df["Mflop"].astype("int64") / (df["duration_us"] * mflop_per_us)
  ).astype("int")
  df["wasted_total_us"] = df["count"] * (
    df["duration_us"]
    * (
      1
      - pd.concat(
        [df["mem %"].clip(upper=100), df["flop %"].clip(upper=100)], axis=1
      ).max(axis=1)
      / 100
    )
  )
  df.loc[df["mem %"].eq(0) & df["flop %"].eq(0), "wasted_total_us"] = 0
  df["total_us"] = df["duration_us"] * df["count"]
  for col in df.columns:
    df[col] = df[col].astype(int, errors="ignore")

  df = df.loc[
    :,
    [
      "Mflop",
      "flop %",
      "MiB",
      "mem %",
      "duration_us",
      "model_time_us",
      "count",
      "total_us",
      "wasted_total_us",
    ],
  ]

  with pd.option_context("display.float_format", "{:.1f}".format):
    print(df.sort_values("total_us", ascending=False)[:40].to_string())

  total_ms = (df["duration_us"] * df["count"]).sum() / 1000
  print(f"\ntotal duration: {total_ms:.2f} ms")
  wasted_ms = df["wasted_total_us"].sum() / 1000
  print(f"total wasted: {wasted_ms:.2f} ms")
  print(f"{int(100 * (total_ms - wasted_ms) / total_ms)} % roofline")

  return df


def compute_costs(hlo, output_file):
  cmd = shutil.which("compute_cost")
  if not cmd:
    cmd = "/opt/xla/bazel-bin/xla/tools/compute_cost"

  return subprocess.run(
    f"""{cmd} --input={hlo} --gpu --all""".split(),
    check=True,
    stdout=open(output_file, "wt"),
  )


def generate_nsys_gpu_info(nsys_report, cwd):
  return subprocess.run(
    f"""nsys export -f true --type parquet --tables TARGET_INFO_GPU {nsys_report}""".split(),
    cwd=cwd,
    check=True,
    capture_output=True,
  )


def extract_model_estimates(hlo_file: Path):
  r = re.compile(r"\s*(.+) = .+exec_time_us\":(\d+\.\d+)")
  names = []
  times = []
  for line in open(hlo_file, "rt"):
    res = r.match(line)
    if not res:
      continue
    names.append(res.group(1).removeprefix("%"))
    times.append(float(res.group(2)))
  return pd.DataFrame(times, index=names, columns=["model_time_us"])


def process_hlo_and_nsys_jax_report(hlo, nsys_jax_report):
  with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with zipfile.ZipFile(nsys_jax_report) as z:
      z.extractall(tmp)
      trace = tmp / "nvtx_gpu_proj_trace" / "trace.parquet"
      generate_nsys_gpu_info(tmp / "nsys-jax-report.nsys-rep", tmp)
      gpu_info = tmp / "nsys-jax-report_pqtdir" / "TARGET_INFO_GPU.parquet"
      costs = Path(str(hlo) + "_costs.csv")
      if not costs.exists():
        compute_costs(hlo, costs)
      times = extract_model_estimates(hlo)
      compute_roofline(costs, times, trace, gpu_info)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("hlo")
  parser.add_argument("nsys_jax_report")
  args = parser.parse_args()
  process_hlo_and_nsys_jax_report(args.hlo, args.nsys_jax_report)


if __name__ == "__main__":
  main()
