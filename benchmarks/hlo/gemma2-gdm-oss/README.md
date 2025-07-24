Gemma2 27B inference benchmark optimized by NVIDIA for Google ~2H2024.

[Origin](https://gitlab-master.nvidia.com/dl/openxla/nvidia-google-workloads/-/tree/main/gemma2-gdm-oss?ref_type=heads).
Convenient [setup](https://gitlab-master.nvidia.com/isergachev/google_benchmarks) to run it.

The dumped configuration is BS4_SL16384_PDTYPEint8_CACHEDTYPEint8_DEC32_N1_n1.

The HLO is self-contained because of:
 - Pallas/Triton attention
 - ENABLE_TRTLLM_AR_NORM=0 - this disables the faster custom fused communication kernel registered in JAX

Approximate HLO execution times verified on H100 against the Python versions:
prefill ~1 second, decode ~7.5 ms/step * 32 steps = 240 ms.
