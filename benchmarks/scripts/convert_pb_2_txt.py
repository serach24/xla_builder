#!/usr/bin/env python3
"""
Script to convert HLO proto binary format to text format.
"""

import os
import sys
import argparse
import subprocess
import lzma


def extract_xz_file(xz_file, output_file):
    """Extracts .xz file to the given output file."""
    with lzma.open(xz_file, "rb") as f_in, open(output_file, "wb") as f_out:
        f_out.write(f_in.read())


def process_directory(directory):
    """Finds and processes all .xz files in the given directory recursively."""
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".pb.xz"):
                xz_file_path = os.path.join(root, file)
                pb_file_path = xz_file_path[:-3]  # Remove .xz extension

                print(f"Extracting: {xz_file_path} -> {pb_file_path}")
                extract_xz_file(xz_file_path, pb_file_path)
            elif file.endswith(".pb"):
                pb_file_path = os.path.join(root, file)
            run_hlo_converter(pb_file_path)


def run_hlo_converter(pb_file_path):
    """Runs hlo-opt exe to convert the pb format file to text format"""
    print(f"Running hlo-opt for : {pb_file_path}")

    pb_dir = os.path.dirname(pb_file_path)
    pb_basename = os.path.basename(pb_file_path)
    txt_file_path = pb_basename.replace(".pb", ".txt")

    cwd = os.getcwd()

    # Only change directory if pb_file_path dir is different from current dir
    if pb_dir and pb_dir != cwd:
        os.chdir(pb_dir)
        command = ["hlo-opt", f"--o=./{txt_file_path}", f"./{pb_basename}"]
    else:
        command = ["hlo-opt", f"--o=./{txt_file_path}", pb_file_path]

    try:
        subprocess.run(command, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error processing {pb_file_path}: {e}")
        return

    # Change back to original directory if we changed it
    if pb_dir and pb_dir != cwd:
        os.chdir(cwd)
    print(
        f"File {pb_file_path} converted to text format, located at {pb_dir}/{txt_file_path}"
    )


def main():
    parser = argparse.ArgumentParser(description="Extract and process HLO .xz files.")
    parser.add_argument(
        "--dir", type=str, help="Directory to search for .xz files", required=False
    )
    parser.add_argument(
        "--hlo_file", type=str, help="Single .xz or .pb file to process", required=False
    )
    args = parser.parse_args()

    if args.hlo_file:
        hlo_file_path = args.hlo_file
        if hlo_file_path.endswith(".xz"):
            pb_file_path = hlo_file_path[:-3]  # Remove .xz extension
            print(f"Extracting: {hlo_file_path} -> {pb_file_path}")
            extract_xz_file(hlo_file_path, pb_file_path)
        elif hlo_file_path.endswith(".pb"):
            pb_file_path = hlo_file_path
        else:
            print("Error: Invalid file type. Provide a .xz or .pb file.")
            sys.exit(1)

        run_hlo_converter(pb_file_path)

    if args.dir:
        if not os.path.isdir(args.dir):
            print(f"Error: {args.dir} is not a valid directory")
            sys.exit(1)
        process_directory(args.dir)


if __name__ == "__main__":
    main()
