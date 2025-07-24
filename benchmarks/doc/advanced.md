## Downloading HLO from performance CI by pipeline ID or benchmark name
```
download_hlo.sh --pipeline_id 28774102
download_hlo.sh --dir maxtext_gemma2-27b_maxtext-build_perf-infer__nodes-1_gpus-4_bs-150
```
See the doc string in the [script](https://gitlab-master.nvidia.com/dl/openxla/xla-hlos/-/blob/main/scripts/download_hlo.sh?ref_type=heads) for more details.


## Adding new HLO benchmarks
HLO files in text format can be added to the directory `hlo/` along with `xla_flags.txt` and `tags.yaml` - use existing benchmarks as a reference.
New tags also have to be registered in `tags.yaml` in the root of the repository.

