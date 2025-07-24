#!/usr/bin/env python3
"""
Script to execute HLO files and generate performance reports.

This script provides functionality to:
1. Execute HLO files either locally or in a distributed environment
2. Generate performance reports using nsys-jax
3. Process and analyze execution results
4. Support various input formats and configurations

Usage:
    python3 hlo_profile.py --hlo_dir <path to hlo dir> --xla_flags <path to xla flags txt file>
"""

import argparse
import os
import re
import glob
import shutil
import subprocess
import lzma
import time
from pathlib import Path
import sys


def process_report(zip_file: str, output_dir: str) -> None:
    """
    Process report files and extract performance metrics.

    Args:
        zip_file: Path to the zip file containing the report
        output_dir: Directory to store the processed output

    Raises:
        SystemExit: If any command fails during processing
    """
    profile_command = f"nsys-jax-e2e-time {zip_file}".split()
    install_nsys_jax_xla_tool_command = "pip3 install git+https://gitlab-master.nvidia.com/isergachev/nsys_jax_xla.git".split()

    subprocess.run(
        install_nsys_jax_xla_tool_command,
        check=True,
        capture_output=True,
        text=True,
    )

    process = subprocess.run(
        profile_command, check=True, capture_output=True, text=True
    )
    if process.stdout:
        output = str(process.stdout).split(":")[-1]
        print("Command output:", process.stdout)
        perf_numbers_output = (
            f"e2e_execution_time_mean: {output.split('±')[0]}\n"
            f"e2e_execution_time_std: ± {output.split('±')[1]}"
        )
        with open(f"{output_dir}/perf_numbers.txt", "w") as f:
            f.write(perf_numbers_output)


def profile_hlos(
    hlo_file: str,
    xla_flags: str,
    args: argparse.Namespace,
    nsys_jax_report_output_dir_path: str,
    nsys_jax_report_out_prefix: str,
) -> str:
    """
    Execute HLO files and generate performance reports.

    Args:
        hlo_file: Path to the HLO file to execute
        xla_flags: XLA flags to use during execution
        args: Command line arguments
        nsys_jax_report_output_dir_path: Directory to store the report output
        nsys_jax_report_out_prefix: Prefix for report files

    Returns:
        str: Path to the generated report file

    Raises:
        SystemExit: If execution fails or no report is generated
    """
    hlo_runner_target = "hlo_runner_main"

    # Set environment variables for distributed execution
    if not args.local_run:
        slurm_procid = os.getenv("SLURM_PROCID", "0")
        slurm_local_proc_id = os.getenv("SLURM_LOCALID", "0")
        slurm_ntasks = os.getenv("SLURM_NTASKS", "1")
        slurm_launch_node_addr = os.getenv("SLURM_LAUNCH_NODE_IPADDR", "127.0.0.1")
        # set CUDA_VISIBLE_DEVICES env var if multiprocess execution. Not needed in local run.
        os.environ["CUDA_VISIBLE_DEVICES"] = slurm_local_proc_id
        print(f"CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")

    # Construct command with appropriate arguments
    xla_command = f"""nsys-jax -o {nsys_jax_report_output_dir_path} -- {hlo_runner_target} \
        --input_format={args.input_format} \
        {"--task_id=" + str(slurm_procid) if not args.local_run else ""} \
        {"--num_nodes=" + str(slurm_ntasks) if not args.local_run else ""} \
        {"--address=" + str(slurm_launch_node_addr) + ":12345" if not args.local_run else ""} \
        {"--use_spmd_partitioning" if args.use_spmd_partitioning else ""} \
        {"--num_replicas=" + str(args.num_replicas) if args.num_replicas != 1 else ""} \
        {"--num_partitions=" + str(args.num_partitions) if args.num_partitions != 1 else ""} \
        --device_type={args.device_type} \
        {"--while_execution_count=" + str(args.while_execution_count) if args.while_execution_count != 1 else ""} \
        {"--num_repeats=" + str(args.num_repeats) if args.num_repeats != 1 else ""} \
        {"--hlo_argument_mode=" + str(args.hlo_argument_mode) if args.hlo_argument_mode else ""} \
        --output_mode=not_return_outputs \
        {xla_flags} \
        {hlo_file}""".split()

    print(f"Running XLA command: {xla_command}")
    process = subprocess.run(
        xla_command, check=True, text=True, stdout=None, stderr=None
    )
    if process.stdout:
        print("Command output:", process.stdout)

    # Wait for report generation and find the report file
    time.sleep(5)
    report = glob.glob(
        os.path.join(nsys_jax_report_out_prefix, "**", "*.zip"), recursive=True
    )
    if not report:
        print("Error: No report files found")
        sys.exit(1)

    report.sort()
    print(f"Report generated: {report[0]}")
    return report[0]


def process_hlos(hlo_files: list, args: argparse.Namespace) -> None:
    """
    Process multiple HLO files and generate reports.

    Args:
        hlo_files: List of HLO files to process
        args: Command line arguments

    Raises:
        SystemExit: If processing fails for any file
    """
    xla_flags = " ".join(
        filter(
            None,
            [
                open(args.xla_flags_file).read().strip()
                if os.path.exists(args.xla_flags_file)
                else "",
                os.getenv("XLA_FLAGS", "").strip(),
            ],
        )
    )

    # Set up report directory
    if args.nsys_report_dir:
        nsys_jax_report_out_prefix = f"{args.nsys_report_dir}/hlo_reports"
    else:
        nsys_jax_report_out_prefix = f"{os.getcwd()}/hlo_reports"

    # Process each HLO file
    for hlo_file in hlo_files:
        print(f"Processing {hlo_file}")
        hlo_file_name = os.path.basename(str(hlo_file).strip())
        hlo_file_name_mod = hlo_file_name.replace(".before_optimizations.hlo.pb", "")
        slurm_procid = os.getenv("SLURM_PROCID", "0")
        nsys_jax_report_output_dir_path = (
            f"{nsys_jax_report_out_prefix}/{hlo_file_name_mod}_{slurm_procid}"
        )
        Path(nsys_jax_report_output_dir_path).mkdir(parents=True, exist_ok=True)

        # Execute HLO and generate report
        ret = profile_hlos(
            hlo_file,
            xla_flags,
            args,
            nsys_jax_report_output_dir_path,
            nsys_jax_report_out_prefix,
        )
        if not ret:
            print("Error: profiling HLO failed")
            sys.exit(1)

        # Process report for process 0
        if slurm_procid == "0":
            process_report(ret, args.nsys_report_dir)

            # Clean up reports except for process 0
            process_0_zip = glob.glob(
                os.path.join(nsys_jax_report_out_prefix, "**", "*_0.zip"),
                recursive=True,
            )
            if process_0_zip:
                zip_file = process_0_zip[0]
                new_zip_path = os.path.join(
                    args.nsys_report_dir, os.path.basename(zip_file)
                )
                shutil.move(zip_file, new_zip_path)
                print(f"Preserved process 0 zip file: {new_zip_path}")

            shutil.rmtree(nsys_jax_report_out_prefix)
            print(f"Cleaned up reports directory: {nsys_jax_report_out_prefix}")


def get_last_module_file(directory: str, input_format: str, compressed: bool) -> str:
    """
    Find the last module file in the specified directory.

    Args:
        directory: Directory to search in
        input_format: Format of the HLO files
        compressed: Whether the files are compressed

    Returns:
        str: Path to the last module file, or None if not found

    Raises:
        FileNotFoundError: If no matching files are found
    """
    if not os.path.exists(directory):
        print(f"Error! Unable to access dir: {directory}")
        return None

    # Determine file patterns based on format
    glob_pat = ""
    train_step_file = None
    hlo_file = None

    if input_format == "text":
        glob_pat = "module_*.*.before_optimizations.txt*"
    elif input_format == "proto_text":
        glob_pat = "module_*.*.before_optimizations.pbtxt*"
    elif input_format == "proto_binary":
        glob_pat = "module_*.*.before_optimizations.hlo.pb*"
    else:
        print(f"Error! The format '{input_format}' is not supported.")
        return None

    # Add .xz extension if compressed
    if compressed:
        glob_pat += ".xz"

    # Find matching files
    search_path = os.path.join(directory, glob_pat)
    files = sorted(glob.glob(search_path))
    if not files:
        raise FileNotFoundError(
            f"No files found matching pattern: {glob_pat} in directory {directory}"
        )

    # Search for train_step file first
    for file in files:
        if "train_step" in os.path.basename(file):
            train_step_file = file
            break

    # If no train_step file found, get the last module file
    if train_step_file is None:

        def extract_module_number(filename):
            match = re.search(r"module_(\d+)\.", filename)
            return int(match.group(1)) if match else -1

        hlo_file = max(files, key=extract_module_number)
    else:
        hlo_file = train_step_file

    print(f"HLO file selected: {hlo_file}")

    # Handle file decompression if needed
    output_module_file = f"{directory}/{os.path.basename(hlo_file).rstrip('.xz')}"
    if compressed:
        with (
            lzma.open(hlo_file, "rb") as md_file,
            open(output_module_file, "wb") as out_file,
        ):
            shutil.copyfileobj(md_file, out_file)
    else:
        shutil.copy(str(hlo_file), output_module_file)

    return output_module_file


def get_decompressed_user_input_file(file: str) -> str:
    """
    Decompress a user-provided file.

    Args:
        file: Path to the compressed file

    Returns:
        str: Path to the decompressed file
    """
    output_file_name = file.rstrip(".xz")
    with lzma.open(file, "rb") as md_file, open(output_file_name, "wb") as out_file:
        shutil.copyfileobj(md_file, out_file)
    return output_file_name


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description="Execute and profile HLO files")

    # Input options
    parser.add_argument(
        "--hlo_dir", type=str, required=False, help="HLO directory path"
    )
    parser.add_argument(
        "--compressed",
        type=int,
        default=0,
        required=False,
        help="If the input HLO files are compressed files",
    )
    parser.add_argument(
        "--hlo_files",
        default=[],
        required=False,
        nargs="*",
        help="Optional specific comma separated HLO files path to generate profiler report and benchmark",
    )

    # Execution configuration
    parser.add_argument(
        "--use_spmd_partitioning",
        action="store_true",
        required=False,
        help="Partition the module using SPMD",
    )
    parser.add_argument(
        "--num_replicas",
        type=int,
        default=1,
        required=False,
        help="The number of replicas",
    )
    parser.add_argument(
        "--num_partitions",
        type=int,
        default=1,
        required=False,
        help="Number of partitions for SPMD",
    )
    parser.add_argument(
        "--device_type",
        type=str,
        default="gpu",
        required=False,
        help="Device type: gpu, host",
    )
    parser.add_argument(
        "--input_format",
        type=str,
        default="text",
        required=False,
        help="HLO input mode: text, proto_text, proto_binary, or snapshot_proto_binary",
    )
    parser.add_argument(
        "--while_execution_count",
        type=int,
        default=1,
        required=False,
        help="If set to a positive number, flatten all while loops to a certain number of iterations",
    )
    parser.add_argument(
        "--num_repeats",
        type=int,
        default=5,
        required=False,
        help="Repeatedly execute the HLO for this many times",
    )
    parser.add_argument(
        "--hlo_argument_mode",
        type=str,
        default="uninitialized",
        required=False,
        help="Specify how arguments to the HLO module are generated",
    )
    parser.add_argument(
        "--xla_flags_file",
        type=str,
        default="",
        required=False,
        help="Optional: file containing XLA flags set for the env",
    )

    # Output options
    parser.add_argument(
        "--nsys_report_dir",
        required=False,
        default="",
        help="Directory to dump the hlo execution report",
    )
    parser.add_argument(
        "--local_run",
        action="store_true",
        required=False,
        help="Local execution in single process",
    )

    return parser.parse_args()


def main() -> None:
    """
    Main execution function.

    Processes command line arguments and executes HLO profiling based on the provided configuration.
    """
    args = parse_args()
    files_to_process = []

    # Handle user-provided files
    if args.hlo_files:
        user_hlo_files = []
        print(f"Using provided file names: {args.hlo_files}")

        # Process each input file
        for file in args.hlo_files:
            if file.endswith(".xz"):
                decompressed_file = get_decompressed_user_input_file(file)
                user_hlo_files.append(decompressed_file)
            else:
                user_hlo_files.append(file)

        files_to_process = user_hlo_files
        process_hlos(files_to_process, args)

    # Handle directory-based processing
    elif args.hlo_dir:
        print(
            f"No files provided. Fetching last module file from directory: {args.hlo_dir}"
        )
        last_file = get_last_module_file(
            args.hlo_dir, args.input_format, args.compressed
        )

        if last_file:
            files_to_process = [last_file]
            process_hlos(files_to_process, args)
        else:
            print("No matching files found.")
            sys.exit(1)

    # Neither files nor directory provided
    else:
        print("Error! No hlo_files or hlo_dir provided.")
        sys.exit(1)


if __name__ == "__main__":
    main()
