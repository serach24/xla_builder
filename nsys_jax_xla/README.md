`pip install git+https://gitlab-master.nvidia.com/isergachev/nsys_jax_xla.git`

## nsys-jax-profile-hlo

Profile HLOs using multihost HLO runner under nsys-jax. \
Optionally (`-r`) compare to XLA cost analysis output.
Requires `xla/tools/multihost_hlo_runner/hlo_runner_main` and `xla/tools/compute_cost`
tools built and available in `PATH` or under `/opt/xla/bazel-bin`. \
Example:
```
nsys-jax-profile-hlo -r examples/hlo/maxtext-gpt3-52k/

WARNING:root:Assuming 312 MFLop/us for compute roofline, adjust the value if needed.
NVIDIA A100-SXM4-80GB: 1.94 MiB/us
                                      Mflop  flop %  MiB  mem %  duration_us  count  total_us  wasted_total_us
deduplicated name
input_compare_reduce_subtract_fusion   3640       6  216     59          187      1       187               77
input_reduce_fusion.11                 1694       4  144     65          113      1       113               39
loop_convert_fusion.2                  1744       5  184     89          105      1       105               11
input_reduce_fusion.12                  301       1   72     41           89      1        89               52
gemm_fusion_dot.77.0                   1711       9   64     55           59      1        59               26
gemm_fusion_dot.79.0                   1711       9   64     60           55      1        55               22
<...>

total duration: 1.31 ms
total wasted: 0.53 ms
59 % roofline

e2e:
module_0024.jit_train_step:     1530 us ± 0.9 %
```

`./examples/profile*.sh` run self-sufficient demos using a container from CI.

## nsys-jax-e2e-time

Extract end-to-end durations of JAX/XLA programs from nsys-jax reports.

Single set of profiles:
```
nsys-jax-e2e-time ./examples/profiled/

e2e:
1/module_0024.jit_train_step:   1530 us ± 0.9 %
2/module_0024.jit_train_step:   1925 us ± 1.6 %
```

Compare two sets of profiles pairwise:
```
nsys-jax-e2e-time ./examples/profiled/1 ./examples/profiled/2

e2e t(dir1) / t(dir0):
module_0024.jit_train_step:     1.26x
```

`./examples/extract_e2e_times.sh` runs a self-sufficient demo using a container from CI.
