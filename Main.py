#!/usr/bin/env python3
"""Main entry point for ProjectNadir."""
import argparse

from run_benchmark import add_benchmark_arguments, run_from_arguments


def main():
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
    add_benchmark_arguments(subparsers.add_parser('benchmark', help='Run optimization benchmarks'))

    args = parser.parse_args()
    if args.command == 'benchmark':
        run_from_arguments(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
