from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSING_DIR = PROJECT_ROOT / "data" / "Processing"
STORAGE_INDEX_DIR = PROCESSING_DIR / "StorageIndex"

DEFAULT_MANIFEST_CSV = STORAGE_INDEX_DIR / "storage_index_sampling_manifest.csv"
DEFAULT_RESULTS_CSV = STORAGE_INDEX_DIR / "storage_index_results.csv"
DEFAULT_OUTPUT_DIR = PROCESSING_DIR / "StorageIndexResultsByPool"

# Number of manifest samples retained for EACH pool and EACH disturbance
# direction. Edit this tuple directly when running from PyCharm, for example:
# (1000,), (1500,), or (1000, 1500, 2000, 2500, 3000).
DEFAULT_SAMPLE_SIZES_PER_DIRECTION = (1000, 1500, 2000, 2500, 3000)

OUTPUT_FILE_SUFFIX = "_storage_index_results.csv"


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]

    return fieldnames, rows


def _required_columns(
    fieldnames: list[str], required: set[str], path: Path
) -> None:
    missing = sorted(required.difference(fieldnames))
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {', '.join(missing)}"
        )


def _safe_file_component(value: str) -> str:
    component = re.sub(r'[<>:"/\\|?*]+', "_", value.strip())
    component = component.rstrip(". ")
    if not component:
        raise ValueError(f"Cannot create a file name from pool_id={value!r}")
    return component


def split_results_by_pool(
    manifest_csv: Path,
    results_csv: Path,
    output_dir: Path,
    sample_sizes_per_direction: list[int],
) -> dict[int, dict[str, int]]:
    manifest_fields, manifest_rows = _read_csv(manifest_csv)
    result_fields, result_rows = _read_csv(results_csv)
    _required_columns(
        manifest_fields,
        {"case_name", "pool_id", "disturbance_direction", "nested_rank"},
        manifest_csv,
    )
    _required_columns(result_fields, {"case_name", "pool_id"}, results_csv)

    sample_sizes = sorted(set(sample_sizes_per_direction))
    if not sample_sizes or any(size <= 0 for size in sample_sizes):
        raise ValueError("Sample sizes per direction must be positive integers")

    manifest_pool_by_case: dict[str, str] = {}
    manifest_direction_by_case: dict[str, str] = {}
    manifest_rank_by_case: dict[str, int] = {}
    manifest_case_order: list[str] = []
    for row_number, row in enumerate(manifest_rows, start=2):
        case_name = row["case_name"].strip()
        pool_id = row["pool_id"].strip()
        direction = row["disturbance_direction"].strip().lower()
        if not case_name or not pool_id or not direction:
            raise ValueError(
                f"{manifest_csv.name} row {row_number}: case_name, pool_id, "
                "and disturbance_direction cannot be empty"
            )
        try:
            nested_rank = int(row["nested_rank"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{manifest_csv.name} row {row_number}: nested_rank must be "
                "an integer"
            ) from error
        if nested_rank <= 0:
            raise ValueError(
                f"{manifest_csv.name} row {row_number}: nested_rank must be "
                "positive"
            )
        previous_pool = manifest_pool_by_case.get(case_name)
        if previous_pool is not None:
            if (
                previous_pool != pool_id
                or manifest_direction_by_case[case_name] != direction
                or manifest_rank_by_case[case_name] != nested_rank
            ):
                raise ValueError(
                    f"Manifest case {case_name!r} has conflicting metadata"
                )
            continue
        manifest_pool_by_case[case_name] = pool_id
        manifest_direction_by_case[case_name] = direction
        manifest_rank_by_case[case_name] = nested_rank
        manifest_case_order.append(case_name)

    result_by_case: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(result_rows, start=2):
        case_name = row["case_name"].strip()
        if not case_name:
            raise ValueError(
                f"{results_csv.name} row {row_number}: case_name cannot be empty"
            )
        if case_name in result_by_case:
            raise ValueError(f"Duplicate result case_name: {case_name}")

        manifest_pool = manifest_pool_by_case.get(case_name)
        if manifest_pool is None:
            raise ValueError(
                f"Result case {case_name!r} is absent from {manifest_csv.name}"
            )
        result_pool = row["pool_id"].strip()
        if result_pool != manifest_pool:
            raise ValueError(
                f"Pool mismatch for {case_name}: manifest={manifest_pool!r}, "
                f"results={result_pool!r}"
            )
        result_by_case[case_name] = row

    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove flat files produced by the earlier single-size version so they
    # cannot be mistaken for one of the explicitly sized outputs.
    for old_output in output_dir.glob(f"*{OUTPUT_FILE_SUFFIX}"):
        old_output.unlink()

    counts_by_size: dict[int, dict[str, int]] = {}
    for sample_size in sample_sizes:
        rows_by_pool: dict[str, list[dict[str, str]]] = defaultdict(list)
        for case_name in manifest_case_order:
            if manifest_rank_by_case[case_name] > sample_size:
                continue
            row = result_by_case.get(case_name)
            if row is not None:
                rows_by_pool[manifest_pool_by_case[case_name]].append(row)

        size_output_dir = output_dir / f"sample_size_{sample_size}_per_direction"
        size_output_dir.mkdir(parents=True, exist_ok=True)
        for old_output in size_output_dir.glob(f"*{OUTPUT_FILE_SUFFIX}"):
            old_output.unlink()

        output_counts: dict[str, int] = {}
        for pool_id, rows in rows_by_pool.items():
            output_path = size_output_dir / (
                _safe_file_component(pool_id) + OUTPUT_FILE_SUFFIX
            )
            temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
            with temporary_path.open(
                "w", encoding="utf-8-sig", newline=""
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=result_fields,
                    extrasaction="raise",
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(rows)
            temporary_path.replace(output_path)
            output_counts[pool_id] = len(rows)
        counts_by_size[sample_size] = output_counts

    return counts_by_size


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split storage_index_results.csv into one identically formatted "
            "CSV file per pool, using the sampling manifest as the case-to-pool "
            "mapping and row order."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_CSV,
        help=f"Sampling manifest CSV (default: {DEFAULT_MANIFEST_CSV})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help=f"Storage-index results CSV (default: {DEFAULT_RESULTS_CSV})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Per-pool output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sample-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SAMPLE_SIZES_PER_DIRECTION),
        help=(
            "Nested sample counts retained per pool and per disturbance "
            "direction (default: "
            + " ".join(str(value) for value in DEFAULT_SAMPLE_SIZES_PER_DIRECTION)
            + ")"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    counts_by_size = split_results_by_pool(
        manifest_csv=args.manifest.resolve(),
        results_csv=args.results.resolve(),
        output_dir=args.output_dir.resolve(),
        sample_sizes_per_direction=args.sample_sizes,
    )

    print(f"Output directory: {args.output_dir.resolve()}")
    for sample_size, counts in counts_by_size.items():
        print(
            f"Sample size {sample_size} per direction: "
            f"{len(counts)} pool file(s), {sum(counts.values())} successful "
            "result row(s)"
        )
        for pool_id, row_count in counts.items():
            print(f"  {pool_id}: {row_count}")


if __name__ == "__main__":
    main()
