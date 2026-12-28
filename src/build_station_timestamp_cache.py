
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CACHE = (
    ROOT
    / "results"
    / "data_understanding"
    / "station_analysis"
    / "cache"
)

CACHE.mkdir(parents=True, exist_ok=True)

OUTPUT = CACHE / "station_timestamps.parquet"

STATION_RE = re.compile(r"^(L\d+_S\d+)_D\d+$")

EXPECTED_ROWS = 1183747
EXPECTED_STATIONS = 52


# ============================================================
# FIND RAW DATA
# ============================================================

def find_date_file():

    candidates = sorted(
        ROOT.rglob("train_date.csv")
    )

    if not candidates:
        raise FileNotFoundError(
            "Cannot find train_date.csv. "
            "Please supply --date PATH"
        )

    if len(candidates) > 1:
        print("Multiple train_date.csv files found:")

        for path in candidates:
            print(path)

        raise ValueError(
            "Please select one file using --date PATH"
        )

    return candidates[0]


def station_sort_key(station):

    return tuple(
        map(int, re.findall(r"\d+", station))
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--date",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    args = parser.parse_args()

    if args.chunksize <= 0:
        raise ValueError("Invalid chunksize")

    start_time = time.perf_counter()

    print("=" * 70)
    print("BUILD STATION TIMESTAMP CACHE")
    print("=" * 70)

    if OUTPUT.exists() and not args.force:

        print("Timestamp cache already exists:")
        print(OUTPUT)

        print(
            "Use --force to rebuild."
        )

        return

    date_file = (
        args.date
        if args.date is not None
        else find_date_file()
    )

    if not date_file.is_file():
        raise FileNotFoundError(date_file)

    print(f"Input: {date_file}")

    print(
        f"File size: "
        f"{date_file.stat().st_size / 1024**3:.2f} GB"
    )

    # --------------------------------------------------------
    # Read header and group date columns by station
    # --------------------------------------------------------

    header = pd.read_csv(
        date_file,
        nrows=0
    ).columns.tolist()

    if "Id" not in header:
        raise ValueError("Id column not found")

    station_columns = {}

    for column in header:

        match = STATION_RE.match(column)

        if match is None:
            continue

        station = match.group(1)

        station_columns.setdefault(
            station, []
        ).append(column)

    stations = sorted(
        station_columns,
        key=station_sort_key
    )

    if len(stations) != EXPECTED_STATIONS:

        raise ValueError(
            f"Found {len(stations)} stations. "
            f"Expected {EXPECTED_STATIONS}."
        )

    date_columns = [
        column
        for station in stations
        for column in station_columns[station]
    ]

    print(f"Stations: {len(stations)}")
    print(f"Date columns: {len(date_columns)}")

    # --------------------------------------------------------
    # Data types
    # --------------------------------------------------------

    dtypes = {
        column: "float64"
        for column in date_columns
    }

    dtypes["Id"] = "int64"

    usecols = ["Id"] + date_columns

    # Temporary file prevents incomplete cache
    # from being mistaken for a completed cache.

    temp_output = OUTPUT.with_suffix(
        ".tmp.parquet"
    )

    writer = None

    total_rows = 0

    seen_ids = set()

    station_observations = {
        station: 0
        for station in stations
    }

    progress = tqdm(
        total=EXPECTED_ROWS,
        desc="Building timestamp cache",
        unit="products",
        dynamic_ncols=True
    )

    try:

        reader = pd.read_csv(
            date_file,
            usecols=usecols,
            dtype=dtypes,
            chunksize=args.chunksize
        )

        for chunk in reader:

            # Validate product identifiers

            ids = chunk["Id"]

            if ids.duplicated().any():

                raise ValueError(
                    "Duplicate Id inside chunk"
                )

            current_ids = set(ids.tolist())

            if seen_ids.intersection(current_ids):

                raise ValueError(
                    "Duplicate Id across chunks"
                )

            seen_ids.update(current_ids)

            result = {
                "Id": ids.to_numpy(
                    dtype=np.int64
                )
            }

            station_count = np.zeros(
                len(chunk),
                dtype=np.int16
            )

            # ------------------------------------------------
            # Extract first and last timestamps per station
            # ------------------------------------------------

            for station in stations:

                cols = station_columns[station]

                values = chunk[cols]

                if np.isinf(
                    values.to_numpy()
                ).any():

                    raise ValueError(
                        f"Infinite timestamp: {station}"
                    )

                # NaN is preserved for unobserved stations.
                # Zero is a valid timestamp.

                first = values.min(
                    axis=1,
                    skipna=True
                ).to_numpy(dtype=np.float64)

                last = values.max(
                    axis=1,
                    skipna=True
                ).to_numpy(dtype=np.float64)

                observed = np.isfinite(first)

                span = last - first

                result[f"{station}_first"] = first

                result[f"{station}_last"] = last

                result[f"{station}_span"] = span

                result[f"{station}_has"] = (
                    observed.astype(np.int8)
                )

                station_count += observed.astype(
                    np.int16
                )

                station_observations[station] += int(
                    observed.sum()
                )

                invalid = (
                    observed
                    & (last < first)
                )

                if invalid.any():

                    raise ValueError(
                        f"Invalid timestamps: {station}"
                    )

            result["station_count"] = station_count

            output_chunk = pd.DataFrame(result)

            table = pa.Table.from_pandas(
                output_chunk,
                preserve_index=False
            )

            if writer is None:

                writer = pq.ParquetWriter(
                    str(temp_output),
                    table.schema,
                    compression="snappy"
                )

            writer.write_table(table)

            total_rows += len(chunk)

            progress.update(len(chunk))

        # ----------------------------------------------------
        # Validate output
        # ----------------------------------------------------

        if total_rows != EXPECTED_ROWS:

            raise ValueError(
                f"Row count mismatch: "
                f"{total_rows:,} vs "
                f"{EXPECTED_ROWS:,}"
            )

        if writer is None:

            raise ValueError(
                "No data was processed"
            )

        writer.close()

        writer = None

        parquet = pq.ParquetFile(temp_output)

        try:
            if parquet.metadata.num_rows != total_rows:
                raise ValueError("Parquet row count mismatch")
        finally:            
            parquet.close()

        # Replace only after successful validation.

        temp_output.replace(OUTPUT)

    finally:

        if writer is not None:
            writer.close()

        progress.close()

    # --------------------------------------------------------
    # Save station coverage summary
    # --------------------------------------------------------

    summary = pd.DataFrame([
        {
            "station": station,
            "products": station_observations[station],
            "coverage_pct": (
                station_observations[station]
                / total_rows * 100
            )
        }
        for station in stations
    ])

    summary.to_csv(
        CACHE / "station_timestamp_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("TIMESTAMP CACHE COMPLETED")
    print("=" * 70)

    print(f"Products: {total_rows:,}")
    print(f"Stations: {len(stations)}")
    print(f"First timestamp columns: {len(stations)}")
    print(f"Last timestamp columns: {len(stations)}")
    print(f"Runtime: {elapsed / 60:.2f} minutes")
    print(f"Output: {OUTPUT}")

    print("Validation: PASS")


if __name__ == "__main__":
    main()
