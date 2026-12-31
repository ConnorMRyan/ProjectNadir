#!/usr/bin/env python3
"""
ProjectNadir - Main Entry Point

This script serves as the main entry point for the ProjectNadir benchmarking framework.
It provides a simple command-line interface for running benchmarks.
"""

import argparse
import sys
from run_benchmark import run_benchmark

def main():
    """Main entry point for the ProjectNadir benchmarking framework."""
    parser = argparse.ArgumentParser(
        description="ProjectNadir - A modular benchmarking framework for optimization algorithms",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python Main.py benchmark                       # Run all benchmarks with default settings
  python Main.py benchmark --optimizer Adam      # Run benchmarks with only the Adam optimizer
  python Main.py benchmark --function Rastrigin  # Run benchmarks with only the Rastrigin function
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Benchmark command
    benchmark_parser = subparsers.add_parser('benchmark', help='Run optimization benchmarks')
    benchmark_parser.add_argument('--optimizer', nargs='+', help='Run only the specified optimizer(s)')
    benchmark_parser.add_argument('--function', nargs='+', help='Run only the specified benchmark function(s)')
    benchmark_parser.add_argument('--num-starts', type=int, default=1, help='The number of independent trials')
    benchmark_parser.add_argument('--num-workers', type=int, default=-1, help='The number of CPU cores to use')
    benchmark_parser.add_argument('--output', type=str, default=None, help='Specify a custom name for the output CSV file')

    args = parser.parse_args()

    if args.command == 'benchmark':
        run_benchmark(
            optimizers_to_run=args.optimizer,
            functions_to_run=args.function,
            num_starts=args.num_starts,
            num_workers=args.num_workers,
            output_filename=args.output
        )
    else:
        parser.print_help()
        return 0

    return 0

if __name__ == "__main__":
    sys.exit(main())
