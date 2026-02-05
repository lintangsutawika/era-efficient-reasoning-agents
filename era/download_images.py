#!/usr/bin/env python3
"""
Script to download and build all unique Singularity images from a dataset.

Usage:
    python download_images.py <dataset_path> [--output-dir <dir>] [--singularity-exec <path>]

Example:
    python download_images.py data/swe_instances.parquet --output-dir /tmp --singularity-exec /home/lsutawik/singularity/bin/singularity
"""

import argparse
import os
import subprocess
import sys
import time
import uuid
from typing import List

import pandas as pd


def get_unique_images(dataset_path: str) -> List[str]:
    """
    Extract unique image names from the dataset.

    Args:
        dataset_path: Path to the parquet file

    Returns:
        List of unique image names
    """
    print(f"Reading dataset from: {dataset_path}")
    df = pd.read_parquet(dataset_path)

    if 'image_name' not in df.columns:
        raise ValueError(f"Column 'image_name' not found in dataset. Available columns: {df.columns.tolist()}")

    image_name_list = df['image_name'].unique()
    print(f"Found {len(image_name_list)} unique images")

    return image_name_list.tolist()


def build_singularity_image(
    image_name: str,
    output_dir: str,
    singularity_exec: str,
    dry_run: bool = False
) -> bool:
    """
    Build a Singularity sandbox image from a Docker image.

    Args:
        image_name: Docker image name (e.g., 'jyangballin/swesmith.x86_64.conan-io_1776_conan.86f29e13')
        output_dir: Directory to store the sandbox
        singularity_exec: Path to the singularity executable
        dry_run: If True, only print the command without executing

    Returns:
        True if successful, False otherwise
    """
    # Generate a randomized directory name
    random_suffix = uuid.uuid4().hex[:8]
    sandbox_path = os.path.join(output_dir, f"minisweagent-{random_suffix}")

    # Build the command
    cmd = [
        singularity_exec,
        "build",
        "--sandbox",
        sandbox_path,
        f"docker://{image_name}"
    ]

    print(f"\n{'[DRY RUN] ' if dry_run else ''}Building: {image_name}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"  Output: {sandbox_path}")

    if dry_run:
        return True

    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"  ✓ Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Failed with error code {e.returncode}")
        print(f"  Error: {e.stderr}")
        return False
    except Exception as e:
        print(f"  ✗ Failed with exception: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download and build all unique Singularity images from a dataset"
    )
    parser.add_argument(
        "dataset_path",
        type=str,
        help="Path to the parquet dataset file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp",
        help="Directory to store the sandbox images (default: /tmp)"
    )
    parser.add_argument(
        "--singularity-exec",
        type=str,
        default=os.environ.get("MSWEA_SINGULARITY_EXECUTABLE", "/home/lsutawik/singularity/bin/singularity"),
        help="Path to singularity executable (default: $MSWEA_SINGULARITY_EXECUTABLE or /home/lsutawik/singularity/bin/singularity)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of images to build (for testing)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between builds (default: 0)"
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.dataset_path):
        print(f"Error: Dataset file not found: {args.dataset_path}", file=sys.stderr)
        sys.exit(1)

    if not args.dry_run and not os.path.exists(args.singularity_exec):
        print(f"Error: Singularity executable not found: {args.singularity_exec}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isdir(args.output_dir):
        print(f"Error: Output directory not found: {args.output_dir}", file=sys.stderr)
        sys.exit(1)

    # Get unique images
    try:
        image_list = get_unique_images(args.dataset_path)
    except Exception as e:
        print(f"Error reading dataset: {e}", file=sys.stderr)
        sys.exit(1)

    # Apply limit if specified
    if args.limit:
        print(f"Limiting to first {args.limit} images")
        image_list = image_list[:args.limit]

    # Build each image
    success_count = 0
    failure_count = 0

    print(f"\n{'='*60}")
    print(f"Building {len(image_list)} images")
    print(f"Output directory: {args.output_dir}")
    print(f"Singularity executable: {args.singularity_exec}")
    print(f"{'='*60}")

    for i, image_name in enumerate(image_list, 1):
        print(f"\n[{i}/{len(image_list)}]", end=" ")

        success = build_singularity_image(
            image_name,
            args.output_dir,
            args.singularity_exec,
            args.dry_run
        )

        if success:
            success_count += 1
        else:
            failure_count += 1

        # Add delay between builds (except after the last one)
        if args.delay > 0 and i < len(image_list):
            print(f"  Waiting {args.delay} seconds before next build...")
            if not args.dry_run:
                time.sleep(args.delay)

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Total images: {len(image_list)}")
    print(f"  Successful: {success_count}")
    print(f"  Failed: {failure_count}")
    print(f"{'='*60}")

    if failure_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
