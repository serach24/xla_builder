# XLA Benchmarking
Benchmark XLA with HLO or JAX models, locally or on clusters. \
Get end-to-end execution times and nsys profiles; upload and share them.


## Prerequisites
- docker, python3, git, curl, tar, sed, grep, yq
- For cluster runs: [configured SSH access](#cluster-access) to NVIDIA clusters: Pre-Nyx (B200), Eos (H100), Draco-OCI (A100)


## Example workflows

### Single local HLO benchmark: --hlo
```
scripts/run.sh --hlo hlo/openxla/gemma3_4b_flax_call.hlo
```
->
```
e2e_execution_time_mean: 12893 us
e2e_execution_time_std:  ±  4.0 %
```

Output directory `consolidated_output_...` contains results in text and nsys-jax .zip file with nsys profile and optimized HLO.

By default `gitlab-master.nvidia.com:5005/dl/dgx/jax:maxtext` image regularly built by CI with XLA and JAX at head is used.


### Passing XLA flags: XLA_FLAGS
Flags picked from the standard environment variable XLA_FLAGS are appended
to those specified in flag files and scripts thus taking highest priority.
Example disabling CUDA graphs:
```
env XLA_FLAGS=--xla_gpu_enable_command_buffer= scripts/run.sh --hlo hlo/openxla/gemma3_4b_flax_sample_loop.hlo
```


### Run a group of HLO benchmarks on a cluster: --tags, --cluster_platform
```
scripts/run.sh --hlo --tags openxla --cluster_platform h100
```

a100 and b200 are the other two supported options for cluster execution.
On clusters multiple benchmarks run in parallel jobs.


### Build and use an image with specific software versions: build_image.sh
```
scripts/build_image.sh \
  --xla_path ssh://git@gitlab-master.nvidia.com:12051/dl/openxla/xla.git --xla_ref main \
  --cuda_path http://cuda-repo/release-candidates/kitpicks/cuda-r12-8/12.8.1/012/local_installers/cuda_12.8.1_570.124.06_linux.run \
  --cudnn_path https://urm.nvidia.com/artifactory/hw-cudnn-generic/CUDNN/v9.10_cuda_12.9/9.10.1.4/cudnn-linux-x86_64-9.10.1.4.tar.gz
```
->
```
Image built as: jax:local_custom_build_20250522152413
To push the image, run:
docker tag jax:local_custom_build_20250522152413 gitlab-master.nvidia.com:5005/dl/dgx/jax:local_custom_build_20250522152413-2025-05-22
docker push gitlab-master.nvidia.com:5005/dl/dgx/jax:local_custom_build_20250522152413-2025-05-22
```

See the usage string of `build_image.sh` for more options.

Custom images can be used to run benchmarks via `--container_image:`.
```
scripts/run.sh --hlo hlo/openxla/gemma3_1b_flax_call.hlo \
    --container_image gitlab-master.nvidia.com:5005/dl/dgx/jax:28192932-maxtext-final-amd64
```

For execution on clusters an image has to be first pushed to the GitLab container registry as the build script suggests.

Image builds use caching - rebuilds with small changes are quicker.


### Run a JAX model benchmark: --model
Model scripts that execute in the XLA Performance CI are available in a separate repository [jax-xla-workload-scripts](https://gitlab-master.nvidia.com/dl/openxla/jax-xla-workload-scripts) under `reproducible_workloads`.

```
scripts/run.sh \
  --model ../jax-xla-workload-scripts/reproducible_workloads/maxtext_llama2-7b_maxtext-build_perf-infer__nodes-1_gpus-1_bs-40/script.sh \
  --config 1N1G \
  --cluster_platform h100
```

Results can be found in `consolidated_output_.../logs/..._slurm.out`.

Caveats:
 - For local execution scripts currently require editing to remove Slurm-related variables.
 - Custom-built images are not supported yet.
 - Non-Maxtext models (T5X, AXLearn) require specific image flavors.


### Upload results: --upload
```
scripts/run.sh --hlo hlo/openxla/gemma3_1b_flax_call.hlo --upload
```
->
```
Data uploaded to: https://urm.nvidia.com/artifactory/sw-compiler-ml-xla-alpine/hlo_bench//1747919841.tar.gz
```

`consolidated_output_...` gets uploaded as an archive and can be shared by URL.


### List HLO benchmarks by tag name: --list_files
```
scripts/run.sh --hlo --tags ci_run --list_files
```

See `tags.yaml` in the repository root for the full list of used tags.


## Dashboard and periodic runs in CI

Benchmarks tagged with `ci_run` run periodically with XLA built at head.
Results can be found on the [dashboard](https://grafana.nvidia.com/d/eej52bzux3gn4c/hlo-performance-benchmarking-dashboard?orgId=53)
and used as a reference in comparisons.
[Documentation](https://confluence.nvidia.com/pages/viewpage.action?spaceKey=DL&title=HLO+Performance+Benchmarking) 


## Cluster access
GitLab access token configuration is documented on Confluence for
 -  [Pre-Nyx](https://confluence.nvidia.com/display/DSE/Getting+Started+on+Pre-Nyx#GettingStartedonPreNyx-SettingupEnrootCredentialsforRunningContainers)
 - [Eos](https://confluence.nvidia.com/display/HWINFCSSUP/Eos+HWInf+Getting+Started+Guide#EosHWInfGettingStartedGuide-SettingupEnrootCredentialsforRunningContainers)
 - [Draco-OCI](https://confluence.nvidia.com/display/HWINFCSSUP/Slurm+Cluster+Quick+Start+Guide#SlurmClusterQuickStartGuide-CreateEnrootFileCreatingthe~/.config/enroot/.credentialsFile).

## Registry login
Container registry login is documented on confluence for
- [nvcr.io](https://docs.nvidia.com/ngc/gpu-cloud/ngc-private-registry-user-guide/index.html#generating-personal-api-key)
- [gitlab](https://docs.gitlab.com/user/packages/container_registry/authenticate_with_container_registry/#authenticate-with-a-token). Registry name: gitlab-master.nvidia.com:5005

## Further details
[Separate doc](./doc/advanced.md)
