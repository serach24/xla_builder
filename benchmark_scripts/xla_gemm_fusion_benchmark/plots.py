import logging
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gmean


def plot_cudnn_heuristics_quality_one_fusion(directory, fusion_name, times):
  ids = np.arange(len(times))
  filtered_times = [t if t != np.inf else -1 for t in times]
  perf = np.array([1 / t for t in times])
  pct = 100.0 * perf / max(perf)
  pct = pct.astype(int)
  acc_pct = [pct[0]]
  for p in pct[1:]:
    acc_pct += [max(p, acc_pct[-1])]

  plt.style.use("fivethirtyeight")
  fig, ax = plt.subplots(2, 1)
  ax[0].bar(ids, filtered_times)
  ax[0].get_xaxis().set_ticks(ids)
  ax[0].set_xticklabels(pct)
  ax[0].set_xlim(-1, len(times))
  ax[0].set(xlabel="perf [%]", ylabel="time [us]", title="cuDNN heuristics quality")

  ax[1].set_xlim(-1, len(times))
  ax[1].set_ylim(-5, 105)
  ax[1].plot(ids, acc_pct)
  ax[1].get_xaxis().set_ticks(ids)
  ax[1].set(xlabel="plan #", ylabel="perf [%]")

  plt.tight_layout()
  fig.savefig(directory / fusion_name, format="svg")
  plt.close()


def plot_cudnn_heuristics_quality_all_fusions(directory, ttimes, names):
  fig, ax = plt.subplots()
  res = []
  for idx, times in enumerate(ttimes):
    ids = np.arange(len(times))
    perf = np.array([1 / t for t in times])
    pct = 100.0 * perf / max(perf)
    pct = pct.astype(int)
    acc_pct = [pct[0]]
    for p in pct[1:]:
      acc_pct += [max(p, acc_pct[-1])]
    res.append(acc_pct)
    # plt.style.use("fivethirtyeight")
    ax.plot(ids, acc_pct, label=names[idx], linestyle=":")

  res = np.array(res)
  avg2 = np.mean(res, axis=0)
  avg = gmean(res, axis=0)
  ax.plot(ids, avg, label="geo mean")
  ax.plot(ids, avg2, label="arth mean")
  ax.set_xlim(0, len(times))
  ax.set_ylim(-5, 105)
  ax.get_xaxis().set_ticks(ids)
  ax.set(xlabel="plan #", ylabel="perf [%]")
  ax.legend(fontsize="x-small", loc="center left", bbox_to_anchor=(1, 0.5))
  plt.tight_layout()
  fig.savefig(directory / "cudnn_heuristics_quality.svg", format="svg")
  plt.close()


def plot_triton_vs_cudnn(directory, diff):
  instances = [i for i in range(len(diff))]
  paired_data = list(zip(instances, diff))
  sorted_paired_data = sorted(paired_data, key=lambda x: x[1])
  sorted_instances, sorted_differences = zip(*sorted_paired_data)
  plt.figure(figsize=(10, 7.5))
  plt.style.use("ggplot")
  # Set a fixed width for the bars
  bar_width = 0.8
  plt.bar(sorted_instances, sorted_differences, color="skyblue", width=bar_width)
  plt.axhline(1, color="black", linewidth=0.8)
  plt.xlabel("Fusion instance")
  plt.ylabel("t(Triton) / t(cuDNN)")
  plt.title("cuDNN vs Triton")
  # Adjust x-axis limits to center the bar when there's only one datapoint
  if len(diff) <= 2:
    plt.xlim(-3, 3)
  plt.savefig(directory / "cudnn_vs_triton_performance.svg", format="svg")
  plt.close()


def plot_pie_chart_backend_choice(directory, backend_count):
  labels = sorted(backend_count.keys())
  sizes = [backend_count[key] for key in labels]
  plt.pie(sizes, labels=labels, autopct="%1.1f%%", shadow=False, startangle=140)
  plt.axis("equal")
  plt.title("Backend choice for all GEMM fusions")
  plt.savefig(directory / "used_kernels.svg", format="svg")
  plt.close()


def plot_bar_chart_diff_cudnn_triton(directory, diff):
  instances = [i for i in range(len(diff))]
  paired_data = list(zip(instances, diff))
  sorted_paired_data = sorted(paired_data, key=lambda x: x[1])
  plt.figure(figsize=(10, 7.5))
  plt.title("cuDNN vs Triton")
  plt.axhline(1, color="black", linewidth=0.8)
  plt.xlabel("Fusion instance")
  plt.ylabel("t(Triton) / t(cuDNN)")
  try:
    sorted_instances, sorted_differences = zip(*sorted_paired_data)
    plt.bar(sorted_instances, sorted_differences, color="skyblue")
  except ValueError as e:
    logging.warning(e)
  plt.savefig(directory / "all_cudnn_vs_triton.svg", format="svg")
  plt.close()


def plot_cublas_vs_cudnn(directory, diff):
  instances = [i for i in range(len(diff))]
  paired_data = list(zip(instances, diff))
  sorted_paired_data = sorted(paired_data, key=lambda x: x[1])
  sorted_instances, sorted_differences = zip(*sorted_paired_data)
  plt.figure(figsize=(10, 7.5))
  plt.style.use("ggplot")
  # Set a fixed width for the bars
  bar_width = 0.8
  plt.bar(sorted_instances, sorted_differences, color="orange", width=bar_width)
  plt.axhline(1, color="black", linewidth=0.8)
  plt.xlabel("Fusion instance")
  plt.ylabel("t(cuBLAS) / t(cuDNN)")
  plt.title("cuDNN vs cuBLAS")
  # Adjust x-axis limits to center the bar when there's only one datapoint
  if len(diff) <= 2:
    plt.xlim(-3, 3)
  plt.savefig(directory / "cudnn_vs_cublas_performance.svg", format="svg")
  plt.close()


def plot_bar_chart_diff_cudnn_cublas(directory, diff):
  instances = [i for i in range(len(diff))]
  paired_data = list(zip(instances, diff))
  sorted_paired_data = sorted(paired_data, key=lambda x: x[1])
  plt.figure(figsize=(10, 7.5))
  plt.title("cuDNN vs cuBLAS")
  plt.axhline(1, color="black", linewidth=0.8)
  plt.xlabel("Fusion instance")
  plt.ylabel("t(cuBLAS) / t(cuDNN)")
  try:
    sorted_instances, sorted_differences = zip(*sorted_paired_data)
    plt.bar(sorted_instances, sorted_differences, color="orange")
  except ValueError as e:
    logging.warning(e)
  plt.savefig(directory / "all_cudnn_vs_cublas.svg", format="svg")
  plt.close()
