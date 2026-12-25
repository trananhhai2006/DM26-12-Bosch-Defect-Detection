
"""Nghiệm thu đồ án Bosch V2.4."""

import argparse
import subprocess
import sys

from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def run_tests():

    subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        check=True
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "compileall",
            "-q",
            "src",
            "tests",
            "run_all.py"
        ],
        cwd=ROOT,
        check=True
    )

    print("TESTS AND COMPILE: PASS")


def run(args):

    from src.experiment import (
        DATA,
        STUDY,
        development,
        final
    )

    from src.preprocessing import (
        load_processor_v24,
        audit_feature_inputs_v2
    )

    print("=" * 60)
    print("DM26-12 - BOSCH DEFECT DETECTION")
    print("VERSION 2.4")
    print("=" * 60)

    print("Python:", sys.version.split()[0])
    print("Environment:", Path(sys.prefix).name)
    print("Mode: Read-only verification")

    if not args.skip_tests:
        run_tests()

    print("\n[1/4] Development results")

    development(STUDY, DATA)

    print("\n[2/4] Locked processor")

    processor = load_processor_v24()

    assert len(processor.sensors) == 968

    print("PROCESSOR: PASS")

    print("\n[3/4] Feature matrices")

    if args.deep:
        audit = audit_feature_inputs_v2()
        print(audit.to_string(index=False))
    else:
        print("Skipped deep matrix audit.")

    print("\n[4/4] Final Test")

    if args.final:
        final(STUDY, DATA)
    else:
        print("Final Test not opened.")
        print("Use --final to verify saved results.")

    print("\nBOSCH V2.4 VERIFICATION: PASS")
    print("No model retrained.")
    print("No research results overwritten.")


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--final",
        action="store_true",
        help="Verify saved Final Test results."
    )

    parser.add_argument(
        "--deep",
        action="store_true",
        help="Audit all feature matrices."
    )

    parser.add_argument(
        "--skip-tests",
        action="store_true"
    )

    args = parser.parse_args()

    start = perf_counter()

    run(args)

    print(
        f"Elapsed: {perf_counter() - start:.2f}s"
    )


if __name__ == "__main__":
    main()
