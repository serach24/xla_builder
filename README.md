# XLA Custom Benchmark Environment

This repository provides a flexible environment for building, developing, and benchmarking a custom version of XLA. It supports two main workflows: a reproducible build using a Dockerfile, and a rapid, interactive development cycle using a pre-built JAX container.

## Quick Start

1.  **Create your configuration:**
    Copy the environment template to create your local configuration file.
    ```bash
    cp .env_template .env
    ```

2.  **Review and edit `.env`:**
    Open the `.env` file and adjust any settings, such as the `BASE_IMAGE` or repository URLs, to match your environment.

3.  **Choose your workflow:**

    *   **For a clean, reproducible build:**
        ```bash
        ./build.sh build
        ```
        This will download all necessary source code and build a new Docker image from scratch using the `Dockerfile`.

    *   **For interactive development:**
        ```bash
        ./build.sh dev
        ```
        This will drop you into a `bash` shell inside a persistent development container that has all the necessary tools and your local code mounted at `/workspace`.

## Workflow Details

### The `build.sh` Script

This is the main entry point for all operations.

*   `./build.sh build`: (Default) Sets up the workspace and builds a clean image named `xla-custom-benchmark:latest` from the `Dockerfile`.
*   `./build.sh dev [base|local]`: Starts or attaches to a persistent development container.
    *   `base` (Default): Uses the pre-configured JAX container for rapid development. This is the only mode that works with the `commit` command.
    *   `local`: Uses the image you built with `./build.sh build`. This is useful for debugging and inspecting your final build artifact.
*   `./build.sh commit`: Saves the current state of the **base** development container as a new image, tagged as `xla-custom-benchmark:latest`.
*   `./build.sh push`: Pushes the `xla-custom-benchmark:latest` image to the remote registry defined in your `.env` file.
*   `./build.sh cleanup`: Stops and removes **all** development containers (`base` and `local`).

### Benchmarking

Once you have an image (either built or committed), you can run the benchmarks using the `run-benchmark.sh` script.

```bash
./run-benchmark.sh
```

This script is designed to be Slurm-friendly by decoupling the benchmark command from the container runtime. See `benchmark-command.sh` for the core benchmark logic. 