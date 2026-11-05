from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd


# ==================== Editable paths ====================
PROJECT_ROOT = Path(__file__).resolve().parents[1] / "data" / "VolumeCal"

EXE_PATH = PROJECT_ROOT / "COM_Element_Volume.exe"
COM_ELEMENT_PATH = PROJECT_ROOT / "COM-ELEMENT.txt"
SECTION_LEVEL_PATH = PROJECT_ROOT / "SECTION_LEVEL.txt"
VOLUME_RANGE_PATH = PROJECT_ROOT / "VOLUME_RANGE.txt"
OUTPUT_CSV_PATH = PROJECT_ROOT / "OUTPUTFILE" / "Volume_results.csv"
# ========================================================


def run_volume_model(
    exe_path: Path = EXE_PATH,
    com_element_path: Path = COM_ELEMENT_PATH,
    section_level_path: Path = SECTION_LEVEL_PATH,
    volume_range_path: Path = VOLUME_RANGE_PATH,
    output_csv_path: Path = OUTPUT_CSV_PATH,
) -> pd.DataFrame:
    """Run the COM-element volume model and return arbitrary-range results."""
    required_files = {
        "EXE": exe_path,
        "COM-ELEMENT": com_element_path,
        "SECTION_LEVEL": section_level_path,
        "VOLUME_RANGE": volume_range_path,
    }
    missing = [f"{name}: {path}" for name, path in required_files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required file not found:\n" + "\n".join(missing))

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(exe_path.resolve()),
        str(com_element_path.resolve()),
        str(section_level_path.resolve()),
        str(volume_range_path.resolve()),
        str(output_csv_path.resolve()),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="gbk",
        errors="replace",
        check=False,
    )

    if completed.stdout.strip():
        print(completed.stdout.strip())
    if completed.returncode != 0:
        error_message = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"COM_Element_Volume.exe failed with exit code "
            f"{completed.returncode}:\n{error_message}"
        )
    if not output_csv_path.is_file():
        raise RuntimeError(f"Volume executable did not create: {output_csv_path}")

    # The Fortran executable writes element names using the Windows GBK code page.
    result = pd.read_csv(output_csv_path, encoding="gbk")
    # Current EXE writes one delimiter fewer on the TotalVolume row, so its
    # 10,000-m3 value lands in Volume_m3. Normalize that row for callers.
    total_mask = result["RangeID"].astype(str).eq("TotalVolume")
    shifted_total_mask = (
        total_mask
        & result["Volume_10k_m3"].isna()
        & result["Volume_m3"].notna()
    )
    result.loc[shifted_total_mask, "Volume_10k_m3"] = result.loc[
        shifted_total_mask, "Volume_m3"
    ]
    result.loc[shifted_total_mask, "Volume_m3"] = (
        result.loc[shifted_total_mask, "Volume_10k_m3"] * 10000.0
    )
    expected_columns = {
        "RangeID",
        "StartGlobalID",
        "StartElementName",
        "StartStake_km",
        "EndGlobalID",
        "EndElementName",
        "EndStake_km",
        "Volume_m3",
        "Volume_10k_m3",
    }
    missing_columns = expected_columns.difference(result.columns)
    if missing_columns:
        raise ValueError(
            "Output CSV is missing columns: " + ", ".join(sorted(missing_columns))
        )
    return result


def main() -> None:
    result = run_volume_model()
    range_rows = result[result["RangeID"].astype(str) != "TotalVolume"]
    total_rows = result[result["RangeID"].astype(str) == "TotalVolume"]

    print("\nArbitrary section-range volume results (10,000 m3):")
    print(range_rows.to_string(index=False))
    if not total_rows.empty:
        total_volume = total_rows.iloc[-1]["Volume_10k_m3"]
        print(f"\nSum of requested ranges: {total_volume:.4f} (10,000 m3)")
    print(f"Output CSV: {OUTPUT_CSV_PATH.resolve()}")


if __name__ == "__main__":
    main()
