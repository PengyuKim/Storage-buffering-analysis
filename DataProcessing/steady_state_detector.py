from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


CONFIG = {
    "gate_workbook": r"../data/Processing/Input/古运河-北拒马.xlsx",
    "diversion_dir": r"../data/Processing/Input/intake",
    "model_param_workbook": r"../data/Processing/Input/模型参数表.xlsx",
    # Output path options:
    # 1) Set output_dir to a full folder path, and the script writes results there.
    # 2) Leave output_dir blank, then output_root/output_name will be used.
    "output_dir": "../data/Processing/Output",
    "output_root": r"",
    "output_name": "",
    "diversion_file_pattern": "*.xlsx",
    # Leave blank to scan all sheets and then keep only intakes listed in model_param_workbook.
    "diversion_sheet": "",
}


DEFAULT_LEVEL_FIELDS = ("前水位", "后水位")
DEFAULT_FLOW_FIELD = "实时流量"
DEFAULT_GATE_FIELD = "闸门平均开度"


@dataclass
class Thresholds:
    window_hours: float = 6.0
    window_tau_multiplier: float = 3.0
    step_hours: float = 0.5
    min_segment_hours: float = 4.0
    merge_gap_hours: float = 1.0
    level_slope_m_per_h: float = 0.005
    level_range_m: float = 0.04
    upstream_level_slope_m_per_h: float = 0.01
    upstream_level_range_m: float = 0.08
    q_range_abs: float = 3.0
    q_range_rel: float = 0.05
    q_noise_floor_abs: float = 1.0
    q_slope_m3s_per_h: float = 0.5
    qnet_range_abs: float = 3.0
    gate_range: float = 80.0
    disturbance_abs_threshold: float = 2.0
    effective_h_threshold: float = 0.03
    effective_q_threshold: float = 2.0
    attribution_ratio: float = 0.7
    diversion_match_tolerance_minutes: float = 10.0
    diversion_max_interp_hours: float = 1.0
    diversion_min_coverage: float = 0.8
    max_sample_gap_hours: float = 1.0
    similar_segment_merge_gap_hours: float = 6.0
    response_pre_hours: float = 6.0
    response_search_hours: float = 12.0
    response_threshold_fraction: float = 0.05
    response_reach_fraction: float = 0.90
    response_persistence_samples: int = 2


def to_float(value) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def obvious_outlier_mask(
    series: pd.Series,
    expected_nonnegative: bool = False,
    detect_isolated_spikes: bool = True,
) -> pd.Series:
    """Detect gross distributional outliers and isolated spikes adaptively."""
    values = pd.to_numeric(series, errors="coerce")
    mask = pd.Series(False, index=series.index)
    valid = values.dropna()
    if len(valid) < 20:
        return mask

    q01 = float(valid.quantile(0.01))
    q99 = float(valid.quantile(0.99))
    span = max(q99 - q01, 0.0)
    median = float(valid.median())
    mad = float((valid - median).abs().median())
    robust_scale = max(1.4826 * mad, span / 4.652 if span > 0 else 0.0)

    if expected_nonnegative:
        upper_reference = max(abs(q99), span, 1.0)
        mask |= values.gt(q99 + 20.0 * upper_reference)
    elif span > 0:
            mask |= values.gt(q99 + 6.0 * span)
            mask |= values.lt(q01 - 6.0 * span)

    if expected_nonnegative:
        nonnegative = valid[valid >= 0]
        reference = max(
            abs(median),
            float(nonnegative.quantile(0.999)) if not nonnegative.empty else 0.0,
            span,
            robust_scale,
            1e-9,
        )
        mask |= values.lt(-4.0 * reference)

    if detect_isolated_spikes:
        previous = values.shift(1)
        following = values.shift(-1)
        point_distance = pd.concat(
            [(values - previous).abs(), (values - following).abs()], axis=1
        ).min(axis=1)
        neighbor_distance = (previous - following).abs()
        step = valid.diff().abs().dropna()
        step_median = float(step.median()) if not step.empty else 0.0
        step_mad = float((step - step_median).abs().median()) if not step.empty else 0.0
        step_scale = max(step_median + 6.0 * 1.4826 * step_mad, robust_scale)
        magnitude = max(abs(median), q99 - q01, 1.0)
        spike_threshold = max(2.0 * span, 10.0 * step_scale, 0.02 * magnitude)
        neighbor_tolerance = max(0.25 * span, 4.0 * step_scale, 0.005 * magnitude)
        mask |= (
            previous.notna()
            & following.notna()
            & point_distance.gt(spike_threshold)
            & neighbor_distance.le(neighbor_tolerance)
        )
    return mask & values.notna()


def clean_monitoring_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleaned = df.sort_values(["station_id", "time"]).copy()
    issues = []
    specifications = {
        "front_level": (False, True),
        "back_level": (False, True),
        "flow": (True, False),
        "gate_mean": (True, False),
    }
    for station_id, group in cleaned.groupby("station_id", sort=False):
        for column, (expected_nonnegative, detect_spikes) in specifications.items():
            outlier = obvious_outlier_mask(
                group[column], expected_nonnegative, detect_spikes
            )
            bad_index = outlier[outlier].index
            for idx in bad_index:
                issues.append(
                    {
                        "time": cleaned.at[idx, "time"],
                        "entity_type": "gate_station",
                        "entity_id": station_id,
                        "entity_name": cleaned.at[idx, "station_name"],
                        "variable": column,
                        "raw_value": cleaned.at[idx, column],
                        "reason": "adaptive_robust_outlier",
                    }
                )
            cleaned.loc[bad_index, column] = math.nan
    return cleaned.sort_values(["time", "station_id"]).reset_index(drop=True), pd.DataFrame(issues)


def clean_diversion_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, pd.DataFrame()
    cleaned = df.sort_values(["intake_key", "aperture_order", "time"]).copy()
    issues = []
    for (intake_key, aperture_order), group in cleaned.groupby(
        ["intake_key", "aperture_order"], sort=False
    ):
        outlier = obvious_outlier_mask(
            group["diversion_flow"],
            expected_nonnegative=True,
            detect_isolated_spikes=False,
        )
        bad_index = outlier[outlier].index
        for idx in bad_index:
            issues.append(
                {
                    "time": cleaned.at[idx, "time"],
                    "entity_type": "diversion_intake",
                    "entity_id": intake_key,
                    "entity_name": cleaned.at[idx, "intake_name"],
                    "variable": "diversion_flow",
                    "raw_value": cleaned.at[idx, "diversion_flow"],
                    "reason": "adaptive_robust_outlier",
                }
            )
        cleaned.loc[bad_index, "diversion_flow"] = math.nan
    return cleaned.sort_values(["time", "intake_key", "aperture_order"]).reset_index(drop=True), pd.DataFrame(issues)


def read_monitoring_workbook(path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)

    for sheet in workbook.worksheets:
        sheet.reset_dimensions()
        iterator = sheet.iter_rows(values_only=True)
        try:
            header = list(next(iterator))
        except StopIteration:
            continue
        index = {name: i for i, name in enumerate(header)}
        required = ["闸站编号", "节制闸名称", "监测时间", *DEFAULT_LEVEL_FIELDS, DEFAULT_FLOW_FIELD]
        missing = [name for name in required if name not in index]
        if missing:
            raise ValueError(f"{sheet.title} missing columns: {missing}")

        for values in iterator:
            if not values or values[index["闸站编号"]] in (None, ""):
                continue
            rows.append(
                {
                    "station_id": str(values[index["闸站编号"]]).strip(),
                    "station_name": str(values[index["节制闸名称"]]).strip(),
                    "time": pd.to_datetime(values[index["监测时间"]], errors="coerce"),
                    "front_level": to_float(values[index["前水位"]]),
                    "back_level": to_float(values[index["后水位"]]),
                    "flow": to_float(values[index[DEFAULT_FLOW_FIELD]]),
                    "gate_mean": to_float(values[index[DEFAULT_GATE_FIELD]]) if DEFAULT_GATE_FIELD in index else math.nan,
                    "source_sheet": sheet.title,
                }
            )

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["time", "station_id"])
    numeric_cols = ["front_level", "back_level", "flow", "gate_mean"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = (
        df.sort_values(["time", "station_id"])
        .drop_duplicates(["time", "station_id"], keep="last")
        .reset_index(drop=True)
    )
    return df


def resolve_output_dir(args: argparse.Namespace | None = None) -> Path:
    if args is not None and getattr(args, "output_dir", None):
        return Path(args.output_dir)

    config_output_dir = str(CONFIG.get("output_dir", "")).strip()
    if config_output_dir:
        return Path(config_output_dir)

    output_root = Path(str(CONFIG.get("output_root", "outputs")).strip() or "outputs")
    output_name = str(CONFIG.get("output_name", "")).strip()
    if not output_name:
        gate_path = Path(str(CONFIG.get("gate_workbook", "result")))
        output_name = gate_path.stem or "result"
    return output_root / output_name


def normalize_name(value) -> str:
    text = "" if value is None else str(value)
    normalized = (
        text.strip()
        .replace("（", "(")
        .replace("）", ")")
        .replace(" ", "")
        .replace("　", "")
        .replace("倒虹吸出口", "")
        .replace("暗渠进口", "")
        .replace("渡槽进口", "")
        .replace("隧洞进口", "")
    )
    normalized = normalized.replace("沙河(北)", "沙河北")
    normalized = normalized.replace("沙河(北)退水闸", "沙河北退水闸")
    return normalized


def parse_stake(value) -> float:
    text = "" if value is None else str(value)
    match = re.search(r"桩号：?\((\d+)\+(\d+)\)", text)
    if not match:
        return math.nan
    return float(match.group(1)) * 1000.0 + float(match.group(2))


def split_intake_names(value) -> list[str]:
    if value is None or pd.isna(value) or str(value).strip().lower() in {"", "nan", "none"}:
        return []
    return [item.strip() for item in re.split(r"[,，]", str(value)) if item.strip()]


def parse_aperture_order(value, fallback: int) -> int:
    match = re.search(r"(\d+)\s*孔", "" if value is None else str(value))
    return int(match.group(1)) if match else fallback


def parse_flow_direction(value) -> float:
    """Return +1 for flow leaving the pool and -1 for flow entering it."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 1.0
    text = str(value).strip().lower()
    if text in {"-1", "流入", "补水", "in", "inflow"}:
        return -1.0
    return 1.0


def read_model_mapping(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    canal = pd.read_excel(path, sheet_name="canal_para")
    gate = pd.read_excel(path, sheet_name="gate_para")
    intake = pd.read_excel(path, sheet_name="intake_para")
    canal = canal.rename(
        columns={
            "渠段编号": "canal_id",
            "上游断面": "up_gate_name",
            "下游断面": "down_gate_name",
            "渠段分水口": "intake_names",
            "Td(min)": "tau_min",
        }
    )
    if "tau_min" not in canal:
        canal["tau_min"] = math.nan
    canal["tau_min"] = pd.to_numeric(canal["tau_min"], errors="coerce")
    canal["intake_list"] = canal["intake_names"].apply(split_intake_names)
    canal["up_gate_key"] = canal["up_gate_name"].apply(normalize_name)
    canal["down_gate_key"] = canal["down_gate_name"].apply(normalize_name)
    gate = gate.rename(columns={"闸门编号": "gate_code", "闸门名称": "gate_name"})
    gate["gate_key"] = gate["gate_name"].apply(normalize_name)
    intake = intake.rename(columns={"分水口编号": "intake_code", "分水口名称": "intake_name", "设计分水流量": "design_diversion"})
    intake["intake_key"] = intake["intake_name"].apply(normalize_name)
    direction_column = next(
        (name for name in ("流向系数", "流量方向", "flow_direction") if name in intake.columns),
        None,
    )
    intake["flow_direction"] = (
        intake[direction_column].apply(parse_flow_direction) if direction_column else 1.0
    )
    return canal, gate, intake


def infer_station_order(df: pd.DataFrame) -> list[str]:
    station_ids = df["station_id"].dropna().unique().tolist()
    try:
        return sorted(station_ids, key=lambda item: int(item))
    except ValueError:
        first_seen = df.drop_duplicates("station_id")["station_id"].tolist()
        return first_seen


def match_station_ids_to_model(df: pd.DataFrame, canal: pd.DataFrame, output_dir: Path | None = None) -> pd.DataFrame:
    station = df.drop_duplicates("station_id")[["station_id", "station_name"]].copy()
    station["station_key"] = station["station_name"].apply(normalize_name)
    key_to_station = dict(zip(station["station_key"], station["station_id"]))
    key_to_station_name = dict(zip(station["station_key"], station["station_name"]))

    rows = []
    for row in canal.to_dict("records"):
        up_id = key_to_station.get(row["up_gate_key"])
        down_id = key_to_station.get(row["down_gate_key"])
        rows.append(
            {
                "canal_id": row["canal_id"],
                "up_station_id": up_id,
                "down_station_id": down_id,
                "up_station_name": key_to_station_name.get(row["up_gate_key"], row["up_gate_name"]),
                "down_station_name": key_to_station_name.get(row["down_gate_key"], row["down_gate_name"]),
                "intake_names": row["intake_names"],
                "intake_list": row["intake_list"],
                "tau_min": row.get("tau_min", math.nan),
            }
        )
    mapping = pd.DataFrame(rows)
    missing = mapping[mapping["up_station_id"].isna() | mapping["down_station_id"].isna()]
    if not missing.empty:
        missing_file = (output_dir or resolve_output_dir()).resolve() / "unmatched_gate_mapping.csv"
        missing_file.parent.mkdir(parents=True, exist_ok=True)
        missing.to_csv(missing_file, index=False, encoding="utf-8-sig")
        raise ValueError(f"Some model gates were not matched to monitoring station names. See {missing_file}")
    mapping["pool_id"] = np.arange(1, len(mapping) + 1)
    return mapping


def read_diversion_workbooks(paths: list[Path], sheet_name: str | None = None) -> pd.DataFrame:
    records = []
    for path in paths:
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheets = [workbook[sheet_name]] if sheet_name and sheet_name in workbook.sheetnames else workbook.worksheets
        for sheet in sheets:
            sheet.reset_dimensions()
            rows = sheet.iter_rows(values_only=True)
            try:
                header1 = list(next(rows))
                header2 = list(next(rows))
                header3 = list(next(rows))
                header4 = list(next(rows))
            except StopIteration:
                continue

            flow_candidates = []
            for idx in range(1, len(header1)):
                metric = header4[idx] if idx < len(header4) else None
                if metric and "瞬时流量" in str(metric):
                    intake_name = str(header1[idx]).strip()
                    flow_candidates.append(
                        {
                            "idx": idx,
                            "intake_name": intake_name,
                            "intake_key": normalize_name(intake_name),
                            "stake": parse_stake(header2[idx] if idx < len(header2) else None),
                            "aperture_label": str(header3[idx]).strip() if idx < len(header3) else "",
                            "aperture_order": parse_aperture_order(
                                header3[idx] if idx < len(header3) else None,
                                idx,
                            ),
                        }
                    )

            # A multi-aperture intake is represented by its first aperture only.
            # This avoids empty uninstrumented apertures overwriting valid data.
            flow_cols = []
            selected_intakes = set()
            for candidate in sorted(
                flow_candidates,
                key=lambda item: (item["intake_key"], item["aperture_order"], item["idx"]),
            ):
                if candidate["intake_key"] in selected_intakes:
                    continue
                selected_intakes.add(candidate["intake_key"])
                flow_cols.append(candidate)

            for values in rows:
                if not values or values[0] in (None, ""):
                    continue
                time = pd.to_datetime(values[0], errors="coerce")
                if pd.isna(time):
                    continue
                for col in flow_cols:
                    value = values[col["idx"]] if col["idx"] < len(values) else None
                    records.append(
                        {
                            "time": time,
                            "intake_name": col["intake_name"],
                            "intake_key": col["intake_key"],
                            "stake": col["stake"],
                            "aperture_label": col["aperture_label"],
                            "aperture_order": col["aperture_order"],
                            "diversion_flow": to_float(value),
                            "source_file": path.name,
                            "source_sheet": sheet.title,
                        }
                    )

    df = pd.DataFrame(records)
    if df.empty:
        return df
    return (
        df.dropna(subset=["time", "intake_key"])
        .sort_values(["time", "intake_key"])
        .drop_duplicates(["time", "intake_key"], keep="last")
        .reset_index(drop=True)
    )


def build_pool_diversion_series(
    diversion: pd.DataFrame,
    mapping: pd.DataFrame,
    intake_parameters: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if diversion.empty:
        return pd.DataFrame(columns=["time", "pool_id", "q_diversion"]), pd.DataFrame()
    intake_to_pool = []
    for row in mapping.to_dict("records"):
        for intake_name in row["intake_list"]:
            intake_to_pool.append(
                {
                    "pool_id": row["pool_id"],
                    "canal_id": row["canal_id"],
                    "intake_name_model": intake_name,
                    "intake_key": normalize_name(intake_name),
                }
            )
    intake_map = pd.DataFrame(intake_to_pool)
    if intake_parameters is not None and not intake_parameters.empty:
        intake_map = intake_map.merge(
            intake_parameters[["intake_key", "flow_direction"]].drop_duplicates("intake_key"),
            on="intake_key",
            how="left",
        )
    if "flow_direction" not in intake_map:
        intake_map["flow_direction"] = 1.0
    intake_map["flow_direction"] = intake_map["flow_direction"].fillna(1.0)
    merged = diversion.merge(intake_map, on="intake_key", how="inner")
    merged["signed_diversion_flow"] = merged["diversion_flow"] * merged["flow_direction"]
    detail = merged[
        ["time", "pool_id", "canal_id", "intake_name_model", "intake_name", "stake", "aperture_label", "aperture_order", "diversion_flow", "flow_direction", "signed_diversion_flow", "source_file"]
    ].copy()
    pool_diversion = (
        merged.groupby(["time", "pool_id"], as_index=False)
        .agg(
            q_diversion=("signed_diversion_flow", lambda values: values.sum(min_count=1)),
            intake_count=("intake_key", "nunique"),
        )
        .sort_values(["pool_id", "time"])
    )
    return pool_diversion, detail


def build_pool_series(df: pd.DataFrame, station_order: list[str] | None = None, mapping: pd.DataFrame | None = None) -> pd.DataFrame:
    fields = ["station_name", "front_level", "back_level", "flow", "gate_mean"]
    wide = df.pivot(index="time", columns="station_id", values=fields).sort_index()
    pool_frames = []

    station_names = (
        df.drop_duplicates("station_id")
        .set_index("station_id")["station_name"]
        .to_dict()
    )

    if mapping is None:
        if station_order is None:
            station_order = infer_station_order(df)
        pairs = [
            {"pool_id": i, "canal_id": "", "up_station_id": up_id, "down_station_id": down_id}
            for i, (up_id, down_id) in enumerate(zip(station_order[:-1], station_order[1:]), start=1)
        ]
    else:
        pairs = mapping.to_dict("records")

    for pair in pairs:
        i = int(pair["pool_id"])
        up_id = str(pair["up_station_id"])
        down_id = str(pair["down_station_id"])
        pool = pd.DataFrame(index=wide.index)
        pool["pool_id"] = i
        pool["canal_id"] = pair.get("canal_id", "")
        pool["up_station_id"] = up_id
        pool["down_station_id"] = down_id
        pool["up_station_name"] = station_names.get(up_id, up_id)
        pool["down_station_name"] = station_names.get(down_id, down_id)
        pool["tau_min"] = pd.to_numeric(
            pd.Series([pair.get("tau_min", math.nan)]), errors="coerce"
        ).iloc[0]
        pool["h_up"] = wide[("back_level", up_id)]
        pool["h_down"] = wide[("front_level", down_id)]
        pool["h_mean"] = (pool["h_up"] + pool["h_down"]) / 2.0
        pool["q_in"] = wide[("flow", up_id)]
        pool["q_out"] = wide[("flow", down_id)]
        pool["q_net"] = pool["q_in"] - pool["q_out"]
        pool["q_diversion"] = 0.0
        pool["q_imbalance"] = pool["q_net"]
        pool["q_balance_residual"] = pool["q_imbalance"]
        pool["diversion_observed"] = True
        pool["diversion_imputed"] = False
        pool["gate_up"] = wide[("gate_mean", up_id)]
        pool["gate_down"] = wide[("gate_mean", down_id)]
        pool["gate_mean_pair"] = (pool["gate_up"] + pool["gate_down"]) / 2.0
        pool_frames.append(pool.reset_index())

    return pd.concat(pool_frames, ignore_index=True)


def robust_smooth(series: pd.Series) -> pd.Series:
    return (
        series.astype(float)
        .rolling(3, center=True, min_periods=1)
        .median()
        .rolling(3, center=True, min_periods=1)
        .mean()
    )


def attach_diversion(
    pool_series: pd.DataFrame,
    pool_diversion: pd.DataFrame,
    match_tolerance_minutes: float,
    max_interp_hours: float,
    no_diversion_pool_ids: set[int] | None = None,
) -> pd.DataFrame:
    no_diversion_pool_ids = no_diversion_pool_ids or set()
    tolerance = pd.Timedelta(minutes=match_tolerance_minutes)
    frames = []
    for pool_id, pool in pool_series.groupby("pool_id", sort=True):
        pool = pool.sort_values("time").copy()
        if int(pool_id) in no_diversion_pool_ids:
            pool["q_diversion_observed"] = 0.0
        elif pool_diversion.empty:
            pool["q_diversion_observed"] = math.nan
        else:
            diversion = (
                pool_diversion[pool_diversion["pool_id"] == pool_id][["time", "q_diversion"]]
                .sort_values("time")
                .rename(columns={"q_diversion": "q_diversion_observed"})
            )
            if diversion.empty:
                pool["q_diversion_observed"] = math.nan
            else:
                pool = pd.merge_asof(
                    pool,
                    diversion,
                    on="time",
                    direction="nearest",
                    tolerance=tolerance,
                )

        pool["diversion_observed"] = pool["q_diversion_observed"].notna()
        median_step_h = pool["time"].diff().dt.total_seconds().dropna().median() / 3600.0
        if not np.isfinite(median_step_h) or median_step_h <= 0:
            median_step_h = 0.5
        interp_limit = max(0, int(math.floor(max_interp_hours / median_step_h)))
        if interp_limit > 0:
            pool["q_diversion"] = pool["q_diversion_observed"].interpolate(
                limit=interp_limit,
                limit_direction="forward",
                limit_area="inside",
            )
        else:
            pool["q_diversion"] = pool["q_diversion_observed"]
        pool["diversion_imputed"] = pool["q_diversion"].notna() & ~pool["diversion_observed"]
        pool["q_imbalance"] = pool["q_in"] - pool["q_out"] - pool["q_diversion"]
        pool["q_balance_residual"] = pool["q_imbalance"]
        pool = pool.drop(columns=["q_diversion_observed"])
        frames.append(pool)
    return pd.concat(frames, ignore_index=True)


def slope_per_hour(times: pd.Series, values: pd.Series) -> float:
    clean = pd.DataFrame({"time": times, "value": values}).dropna()
    if len(clean) < 3:
        return math.nan
    hours = (clean["time"] - clean["time"].iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    y = clean["value"].to_numpy(dtype=float)
    if np.nanmax(hours) <= 0:
        return math.nan
    return float(np.polyfit(hours, y, 1)[0])


def span(series: pd.Series) -> float:
    clean = series.dropna()
    if clean.empty:
        return math.nan
    return float(clean.max() - clean.min())


def rel_span(series: pd.Series) -> float:
    clean = series.dropna()
    if clean.empty:
        return math.nan
    mean_abs = abs(float(clean.mean()))
    if mean_abs < 1e-6:
        return math.inf
    return span(clean) / mean_abs


def classify_windows(pool_series: pd.DataFrame, thresholds: Thresholds) -> pd.DataFrame:
    results = []

    for pool_id, group in pool_series.groupby("pool_id", sort=True):
        group = group.sort_values("time").copy()
        group = group.drop_duplicates("time", keep="last").reset_index(drop=True)
        if len(group) < 4:
            continue

        time_delta_h = group["time"].diff().dt.total_seconds().dropna().median() / 3600.0
        if not np.isfinite(time_delta_h) or time_delta_h <= 0:
            time_delta_h = thresholds.step_hours
        tau_values = pd.to_numeric(group.get("tau_min"), errors="coerce").dropna()
        tau_hours = float(tau_values.median()) / 60.0 if not tau_values.empty else math.nan
        window_hours = thresholds.window_hours
        if np.isfinite(tau_hours) and tau_hours > 0:
            window_hours = max(
                window_hours,
                thresholds.window_tau_multiplier * tau_hours,
            )
        window_n = max(4, int(round(window_hours / time_delta_h)) + 1)
        step_n = max(1, int(round(thresholds.step_hours / time_delta_h)))
        if len(group) < window_n:
            continue

        group["h_up_smooth"] = robust_smooth(group["h_up"])
        group["h_down_smooth"] = robust_smooth(group["h_down"])
        group["h_mean_smooth"] = robust_smooth(group["h_mean"])
        group["q_in_smooth"] = robust_smooth(group["q_in"])
        group["q_out_smooth"] = robust_smooth(group["q_out"])
        group["q_net_smooth"] = robust_smooth(group["q_net"])
        group["q_diversion_smooth"] = robust_smooth(group["q_diversion"])
        group["q_imbalance_smooth"] = robust_smooth(group["q_imbalance"])
        group["gate_pair_smooth"] = robust_smooth(group["gate_mean_pair"])
        group["sample_gap_h"] = group["time"].diff().dt.total_seconds() / 3600.0

        x = np.arange(window_n, dtype=float) * time_delta_h
        x_centered = x - x.mean()
        x_den = float((x_centered * x_centered).sum())

        def rolling_slope(values: np.ndarray) -> float:
            if np.isnan(values).sum() > max(1, window_n // 5):
                return math.nan
            y = values.astype(float)
            y_mean = np.nanmean(y)
            return float(np.nansum(x_centered * (y - y_mean)) / x_den)

        h_up_roll = group["h_up_smooth"].rolling(window_n, min_periods=window_n)
        h_down_roll = group["h_down_smooth"].rolling(window_n, min_periods=window_n)
        h_roll = group["h_mean_smooth"].rolling(window_n, min_periods=window_n)
        qin_roll = group["q_in_smooth"].rolling(window_n, min_periods=window_n)
        qout_roll = group["q_out_smooth"].rolling(window_n, min_periods=window_n)
        qnet_roll = group["q_net_smooth"].rolling(window_n, min_periods=window_n)
        qdiv_roll = group["q_diversion_smooth"].rolling(window_n, min_periods=window_n)
        qimb_roll = group["q_imbalance_smooth"].rolling(window_n, min_periods=window_n)
        gate_roll = group["gate_pair_smooth"].rolling(window_n, min_periods=window_n)

        metrics = pd.DataFrame(
            {
                "window_end_idx": np.arange(len(group)),
                "actual_window_hours": (
                    group["time"] - group["time"].shift(window_n - 1)
                ).dt.total_seconds() / 3600.0,
                "max_sample_gap_h": group["sample_gap_h"].rolling(
                    window_n - 1, min_periods=window_n - 1
                ).max(),
                "h_up_slope_m_per_h": h_up_roll.apply(rolling_slope, raw=True),
                "h_down_slope_m_per_h": h_down_roll.apply(rolling_slope, raw=True),
                "h_slope_m_per_h": h_roll.apply(rolling_slope, raw=True),
                "q_in_slope_m3s_per_h": qin_roll.apply(rolling_slope, raw=True),
                "q_out_slope_m3s_per_h": qout_roll.apply(rolling_slope, raw=True),
                "h_up_range_m": h_up_roll.max() - h_up_roll.min(),
                "h_down_range_m": h_down_roll.max() - h_down_roll.min(),
                "h_range_m": h_roll.max() - h_roll.min(),
                "q_in_mean": group["q_in"].rolling(window_n, min_periods=window_n).mean(),
                "q_out_mean": group["q_out"].rolling(window_n, min_periods=window_n).mean(),
                "q_net_mean": group["q_net"].rolling(window_n, min_periods=window_n).mean(),
                "q_diversion_mean": group["q_diversion"].rolling(window_n, min_periods=window_n).mean(),
                "q_imbalance_mean": group["q_imbalance"].rolling(window_n, min_periods=window_n).mean(),
                "q_in_range": qin_roll.max() - qin_roll.min(),
                "q_out_range": qout_roll.max() - qout_roll.min(),
                "q_net_range": qnet_roll.max() - qnet_roll.min(),
                "q_diversion_range": qdiv_roll.max() - qdiv_roll.min(),
                "q_imbalance_range": qimb_roll.max() - qimb_roll.min(),
                "gate_range": gate_roll.max() - gate_roll.min(),
                "h_up_mean": group["h_up"].rolling(window_n, min_periods=window_n).mean(),
                "h_down_mean": group["h_down"].rolling(window_n, min_periods=window_n).mean(),
                "h_mean": group["h_mean"].rolling(window_n, min_periods=window_n).mean(),
                "diversion_coverage": group["diversion_observed"].astype(float).rolling(window_n, min_periods=window_n).mean(),
                "diversion_imputed_fraction": group["diversion_imputed"].astype(float).rolling(window_n, min_periods=window_n).mean(),
            }
        )
        metrics["q_in_rel"] = metrics["q_in_range"] / metrics["q_in_mean"].abs().replace(0, np.nan)
        metrics["q_out_rel"] = metrics["q_out_range"] / metrics["q_out_mean"].abs().replace(0, np.nan)
        metrics = metrics.dropna(
            subset=[
                "h_up_slope_m_per_h",
                "h_down_slope_m_per_h",
                "h_up_range_m",
                "h_down_range_m",
                "q_in_slope_m3s_per_h",
                "q_out_slope_m3s_per_h",
                "q_in_mean",
                "q_out_mean",
                "q_net_mean",
                "q_diversion_mean",
                "q_imbalance_mean",
            ]
        )
        metrics = metrics[metrics["window_end_idx"] % step_n == 0]

        for metric in metrics.to_dict("records"):
            end_idx = int(metric["window_end_idx"])
            start_idx = end_idx - window_n + 1
            if start_idx < 0:
                continue

            # Downstream gate-front level is the primary steady-state criterion.
            downstream_level_ok = (
                abs(metric["h_down_slope_m_per_h"]) <= thresholds.level_slope_m_per_h
                and metric["h_down_range_m"] <= thresholds.level_range_m
            )
            # Upstream gate-back level is an auxiliary criterion with wider limits.
            upstream_level_ok = (
                abs(metric["h_up_slope_m_per_h"]) <= thresholds.upstream_level_slope_m_per_h
                and metric["h_up_range_m"] <= thresholds.upstream_level_range_m
            )
            level_ok = downstream_level_ok and upstream_level_ok
            diversion_data_ok = metric["diversion_coverage"] >= thresholds.diversion_min_coverage
            time_continuous = (
                abs(metric["actual_window_hours"] - window_hours)
                <= max(0.05, 0.25 * time_delta_h)
                and metric["max_sample_gap_h"] <= thresholds.max_sample_gap_hours
            )
            def flow_range_ok(range_value: float, mean_value: float) -> bool:
                relative_limit = thresholds.q_range_rel * abs(mean_value)
                allowed_range = max(
                    thresholds.q_noise_floor_abs,
                    min(thresholds.q_range_abs, relative_limit),
                )
                return range_value <= allowed_range

            q_ok = (
                flow_range_ok(metric["q_in_range"], metric["q_in_mean"])
                and flow_range_ok(metric["q_out_range"], metric["q_out_mean"])
                and abs(metric["q_in_slope_m3s_per_h"]) <= thresholds.q_slope_m3s_per_h
                and abs(metric["q_out_slope_m3s_per_h"]) <= thresholds.q_slope_m3s_per_h
                and metric["q_net_range"] <= thresholds.qnet_range_abs
                and metric["q_diversion_range"] <= thresholds.qnet_range_abs
                and metric["q_imbalance_range"] <= thresholds.qnet_range_abs
            )
            gate_ok = pd.isna(metric["gate_range"]) or metric["gate_range"] <= thresholds.gate_range
            is_steady = bool(level_ok and q_ok and gate_ok and diversion_data_ok and time_continuous)

            results.append(
                {
                    "pool_id": int(pool_id),
                    "canal_id": group["canal_id"].iloc[0],
                    "up_station_id": group["up_station_id"].iloc[0],
                    "up_station_name": group["up_station_name"].iloc[0],
                    "down_station_id": group["down_station_id"].iloc[0],
                    "down_station_name": group["down_station_name"].iloc[0],
                    "window_start": group["time"].iloc[start_idx],
                    "window_end": group["time"].iloc[end_idx],
                    "n_points": window_n,
                    "is_steady": is_steady,
                    "downstream_level_ok": downstream_level_ok,
                    "upstream_level_ok": upstream_level_ok,
                    "diversion_data_ok": diversion_data_ok,
                    "time_continuous": time_continuous,
                    "actual_window_hours": metric["actual_window_hours"],
                    "configured_window_hours": window_hours,
                    "tau_min": tau_hours * 60.0 if np.isfinite(tau_hours) else math.nan,
                    "max_sample_gap_h": metric["max_sample_gap_h"],
                    "h_up_slope_m_per_h": metric["h_up_slope_m_per_h"],
                    "h_down_slope_m_per_h": metric["h_down_slope_m_per_h"],
                    "h_slope_m_per_h": metric["h_slope_m_per_h"],
                    "h_up_range_m": metric["h_up_range_m"],
                    "h_down_range_m": metric["h_down_range_m"],
                    "h_range_m": metric["h_range_m"],
                    "q_in_mean": metric["q_in_mean"],
                    "q_out_mean": metric["q_out_mean"],
                    "q_net_mean": metric["q_net_mean"],
                    "q_diversion_mean": metric["q_diversion_mean"],
                    "q_imbalance_mean": metric["q_imbalance_mean"],
                    "q_in_range": metric["q_in_range"],
                    "q_out_range": metric["q_out_range"],
                    "q_in_slope_m3s_per_h": metric["q_in_slope_m3s_per_h"],
                    "q_out_slope_m3s_per_h": metric["q_out_slope_m3s_per_h"],
                    "q_net_range": metric["q_net_range"],
                    "q_diversion_range": metric["q_diversion_range"],
                    "q_imbalance_range": metric["q_imbalance_range"],
                    "gate_range": metric["gate_range"],
                    "h_up_mean": metric["h_up_mean"],
                    "h_down_mean": metric["h_down_mean"],
                    "h_mean": metric["h_mean"],
                    "diversion_coverage": metric["diversion_coverage"],
                    "diversion_imputed_fraction": metric["diversion_imputed_fraction"],
                }
            )

    return pd.DataFrame(results)


def merge_steady_segments(windows: pd.DataFrame, thresholds: Thresholds) -> pd.DataFrame:
    segments = []
    min_duration = pd.Timedelta(hours=thresholds.min_segment_hours)
    merge_gap = pd.Timedelta(hours=thresholds.merge_gap_hours)

    for pool_id, group in windows[windows["is_steady"]].groupby("pool_id", sort=True):
        group = group.sort_values("window_start")
        current = None
        rows = []

        for row in group.to_dict("records"):
            if current is None:
                current = [row["window_start"], row["window_end"]]
                rows = [row]
                continue
            if row["window_start"] <= current[1] + merge_gap:
                current[1] = max(current[1], row["window_end"])
                rows.append(row)
            else:
                append_segment(segments, rows, min_duration)
                current = [row["window_start"], row["window_end"]]
                rows = [row]

        if rows:
            append_segment(segments, rows, min_duration)

    if not segments:
        return pd.DataFrame()

    out = pd.DataFrame(segments)
    out = out.sort_values(["pool_id", "segment_start"]).reset_index(drop=True)
    out["segment_no"] = out.groupby("pool_id").cumcount() + 1
    columns = ["pool_id", "segment_no"] + [c for c in out.columns if c not in ("pool_id", "segment_no")]
    return out[columns]


def append_segment(segments: list[dict], rows: list[dict], min_duration: pd.Timedelta) -> None:
    start = min(row["window_start"] for row in rows)
    end = max(row["window_end"] for row in rows)
    if end - start < min_duration:
        return
    df = pd.DataFrame(rows)
    segments.append(
        {
            "pool_id": int(df["pool_id"].iloc[0]),
            "canal_id": df["canal_id"].iloc[0] if "canal_id" in df else "",
            "up_station_id": df["up_station_id"].iloc[0],
            "up_station_name": df["up_station_name"].iloc[0],
            "down_station_id": df["down_station_id"].iloc[0],
            "down_station_name": df["down_station_name"].iloc[0],
            "segment_start": start,
            "segment_end": end,
            "duration_h": (end - start).total_seconds() / 3600.0,
            "window_count": len(df),
            "configured_window_hours": float(df["configured_window_hours"].median()),
            "tau_min": float(df["tau_min"].median()) if df["tau_min"].notna().any() else math.nan,
            "h_up_slope_m_per_h": float(df["h_up_slope_m_per_h"].mean()),
            "h_down_slope_m_per_h": float(df["h_down_slope_m_per_h"].mean()),
            "h_slope_m_per_h": float(df["h_slope_m_per_h"].mean()),
            "h_up_range_m": float(df["h_up_range_m"].median()),
            "h_down_range_m": float(df["h_down_range_m"].median()),
            "h_range_m": float(df["h_range_m"].median()),
            "h_up_mean": float(df["h_up_mean"].mean()),
            "h_down_mean": float(df["h_down_mean"].mean()),
            "h_mean": float(df["h_mean"].mean()),
            "q_in_mean": float(df["q_in_mean"].mean()),
            "q_out_mean": float(df["q_out_mean"].mean()),
            "q_in_slope_m3s_per_h": float(df["q_in_slope_m3s_per_h"].mean()),
            "q_out_slope_m3s_per_h": float(df["q_out_slope_m3s_per_h"].mean()),
            "q_net_mean": float(df["q_net_mean"].mean()),
            "q_diversion_mean": float(df["q_diversion_mean"].mean()) if "q_diversion_mean" in df else 0.0,
            "q_imbalance_mean": float(df["q_imbalance_mean"].mean()) if "q_imbalance_mean" in df else float(df["q_net_mean"].mean()),
            "q_net_range": float(df["q_net_range"].median()),
            "q_diversion_range": float(df["q_diversion_range"].median()) if "q_diversion_range" in df else 0.0,
            "q_imbalance_range": float(df["q_imbalance_range"].median()) if "q_imbalance_range" in df else 0.0,
            "diversion_coverage": float(df["diversion_coverage"].mean()),
            "diversion_imputed_fraction": float(df["diversion_imputed_fraction"].mean()),
        }
    )


def interval_has_continuous_data(
    pool_series: pd.DataFrame,
    pool_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_gap_hours: float,
) -> bool:
    times = pool_series.loc[
        (pool_series["pool_id"] == pool_id)
        & (pool_series["time"] >= start)
        & (pool_series["time"] <= end),
        "time",
    ].drop_duplicates().sort_values()
    check = pd.Series([start, *times.tolist(), end]).drop_duplicates().sort_values()
    if len(check) < 2:
        return False
    return bool(
        (check.diff().dt.total_seconds().dropna() / 3600.0).max()
        <= max_gap_hours
    )


def combine_segment_records(before: dict, after: dict) -> dict:
    combined = before.copy()
    before_weight = max(float(before.get("window_count", 1)), 1.0)
    after_weight = max(float(after.get("window_count", 1)), 1.0)
    total_weight = before_weight + after_weight
    combined["segment_start"] = min(before["segment_start"], after["segment_start"])
    combined["segment_end"] = max(before["segment_end"], after["segment_end"])
    combined["duration_h"] = (
        combined["segment_end"] - combined["segment_start"]
    ).total_seconds() / 3600.0
    combined["window_count"] = int(before_weight + after_weight)

    weighted_fields = [
        "h_up_slope_m_per_h", "h_down_slope_m_per_h", "h_slope_m_per_h",
        "q_in_slope_m3s_per_h", "q_out_slope_m3s_per_h",
        "h_up_mean", "h_down_mean", "h_mean", "q_in_mean", "q_out_mean",
        "q_net_mean", "q_diversion_mean", "q_imbalance_mean",
        "diversion_coverage", "diversion_imputed_fraction",
    ]
    for field in weighted_fields:
        if field in before and field in after:
            combined[field] = (
                float(before[field]) * before_weight + float(after[field]) * after_weight
            ) / total_weight

    range_fields = [
        "h_up_range_m", "h_down_range_m", "h_range_m", "q_net_range",
        "q_diversion_range", "q_imbalance_range",
    ]
    for field in range_fields:
        if field in before and field in after:
            combined[field] = max(float(before[field]), float(after[field]))
    return combined


def merge_similar_steady_segments(
    segments: pd.DataFrame,
    pool_series: pd.DataFrame,
    thresholds: Thresholds,
) -> pd.DataFrame:
    if segments.empty:
        return segments
    merged_rows = []
    max_merge_gap = pd.Timedelta(hours=thresholds.similar_segment_merge_gap_hours)

    for pool_id, group in segments.groupby("pool_id", sort=True):
        records = group.sort_values("segment_start").to_dict("records")
        current = records[0]
        for candidate in records[1:]:
            gap = candidate["segment_start"] - current["segment_end"]
            dq_in = candidate["q_in_mean"] - current["q_in_mean"]
            dq_out = candidate["q_out_mean"] - current["q_out_mean"]
            dq_net = candidate["q_net_mean"] - current["q_net_mean"]
            dq_diversion = candidate["q_diversion_mean"] - current["q_diversion_mean"]
            dq_imbalance = candidate["q_imbalance_mean"] - current["q_imbalance_mean"]
            dh_down = candidate["h_down_mean"] - current["h_down_mean"]
            dh_up = candidate["h_up_mean"] - current["h_up_mean"]
            effective, _, _ = classify_transition(
                dq_in, dq_out, dq_net, dq_diversion, dq_imbalance,
                dh_down, dh_up, thresholds,
            )
            continuous = interval_has_continuous_data(
                pool_series,
                int(pool_id),
                current["segment_end"],
                candidate["segment_start"],
                thresholds.max_sample_gap_hours,
            )
            if gap <= max_merge_gap and not effective and continuous:
                current = combine_segment_records(current, candidate)
            else:
                merged_rows.append(current)
                current = candidate
        merged_rows.append(current)

    output = pd.DataFrame(merged_rows).sort_values(["pool_id", "segment_start"]).reset_index(drop=True)
    output["segment_no"] = output.groupby("pool_id").cumcount() + 1
    columns = ["pool_id", "segment_no"] + [
        column for column in output.columns if column not in {"pool_id", "segment_no"}
    ]
    return output[columns]


def classify_transition(
    dq_in: float,
    dq_out: float,
    dq_net: float,
    dq_diversion: float,
    dq_imbalance: float,
    dh_down: float,
    dh_up: float,
    thresholds: Thresholds,
) -> tuple[bool, str, str]:
    flow_threshold = max(thresholds.disturbance_abs_threshold, thresholds.effective_q_threshold)
    downstream_level_changed = abs(dh_down) >= thresholds.effective_h_threshold
    flow_changed = any(
        [
            abs(dq_in) >= flow_threshold,
            abs(dq_out) >= flow_threshold,
            abs(dq_net) >= flow_threshold,
            abs(dq_diversion) >= flow_threshold,
            abs(dq_imbalance) >= flow_threshold,
        ]
    )
    if not downstream_level_changed and not flow_changed:
        return False, "same_steady_state_should_merge", "low"
    if not downstream_level_changed:
        return False, "flow_change_without_downstream_level_response", "low"
    if not flow_changed:
        return False, "water_level_change_without_flow_evidence", "low"

    # dq_imbalance is a balance residual: dq_net - dq_diversion. A diversion
    # attribution is strong only when the observed diversion explains dq_net.
    consistency_limit = max(
        flow_threshold,
        (1.0 - thresholds.attribution_ratio) * max(abs(dq_diversion), abs(dq_net)),
    )
    diversion_changed = abs(dq_diversion) >= flow_threshold
    net_changed = abs(dq_net) >= flow_threshold
    residual_changed = abs(dq_imbalance) >= flow_threshold
    through_flow_changed = (
        abs(dq_in) >= flow_threshold
        and abs(dq_out) >= flow_threshold
        and abs(dq_net) < flow_threshold
    )

    if diversion_changed and abs(dq_imbalance) <= consistency_limit:
        reason = "diversion_dominated"
        confidence = "high"
    elif diversion_changed:
        reason = "mixed_diversion_and_balance_residual"
        confidence = "medium"
    elif through_flow_changed:
        reason = "through_flow_regime_change"
        confidence = "high"
    elif residual_changed:
        reason = "imbalance_or_unmonitored_disturbance"
        confidence = "medium"
    elif net_changed:
        reason = "net_flow_change_not_explained_by_diversion"
        confidence = "medium"
    else:
        reason = "flow_related_water_level_regime_change"
        confidence = "low"

    max_change = max(abs(dq_in), abs(dq_out), abs(dq_net), abs(dq_diversion), abs(dq_imbalance))
    if max_change < 2 * flow_threshold and confidence == "high":
        confidence = "medium"
    return True, reason, confidence


def estimate_transitions(
    segments: pd.DataFrame,
    thresholds: Thresholds,
    pool_series: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    if segments.empty:
        return pd.DataFrame()

    for pool_id, group in segments.groupby("pool_id", sort=True):
        group = group.sort_values("segment_start").reset_index(drop=True)
        for i in range(len(group) - 1):
            before = group.iloc[i]
            after = group.iloc[i + 1]
            dq_in = after["q_in_mean"] - before["q_in_mean"]
            dq_out = after["q_out_mean"] - before["q_out_mean"]
            dq_net = after["q_net_mean"] - before["q_net_mean"]
            dq_diversion = after.get("q_diversion_mean", 0.0) - before.get("q_diversion_mean", 0.0)
            dq_imbalance = after.get("q_imbalance_mean", after["q_net_mean"]) - before.get("q_imbalance_mean", before["q_net_mean"])
            dh_up = after["h_up_mean"] - before["h_up_mean"]
            dh_down = after["h_down_mean"] - before["h_down_mean"]
            dh = after["h_mean"] - before["h_mean"]
            data_continuous = True
            if pool_series is not None:
                data_continuous = interval_has_continuous_data(
                    pool_series,
                    int(pool_id),
                    before["segment_end"],
                    after["segment_start"],
                    thresholds.max_sample_gap_hours,
                )
            if data_continuous:
                is_effective, reason, confidence = classify_transition(
                    dq_in,
                    dq_out,
                    dq_net,
                    dq_diversion,
                    dq_imbalance,
                    dh_down,
                    dh_up,
                    thresholds,
                )
            else:
                is_effective, reason, confidence = False, "data_gap", "low"
            if confidence == "high" and (before["duration_h"] < 6 or after["duration_h"] < 6):
                confidence = "medium"
            rows.append(
                {
                    "pool_id": int(pool_id),
                    "canal_id": before.get("canal_id", ""),
                    "from_segment": int(before["segment_no"]),
                    "to_segment": int(after["segment_no"]),
                    "transition_start": before["segment_end"],
                    "transition_end": after["segment_start"],
                    "transition_duration_h": (after["segment_start"] - before["segment_end"]).total_seconds() / 3600.0,
                    "transition_data_continuous": data_continuous,
                    "q_in_before": before["q_in_mean"],
                    "q_out_before": before["q_out_mean"],
                    "q_net_before": before["q_net_mean"],
                    "q_diversion_before": before.get("q_diversion_mean", 0.0),
                    "q_imbalance_before": before.get("q_imbalance_mean", before["q_net_mean"]),
                    "q_in_after": after["q_in_mean"],
                    "q_out_after": after["q_out_mean"],
                    "q_net_after": after["q_net_mean"],
                    "q_diversion_after": after.get("q_diversion_mean", 0.0),
                    "q_imbalance_after": after.get("q_imbalance_mean", after["q_net_mean"]),
                    "delta_q_in": dq_in,
                    "delta_q_out": dq_out,
                    "delta_q_net": dq_net,
                    "delta_q_diversion_measured": dq_diversion,
                    "delta_q_imbalance": dq_imbalance,
                    "delta_q_balance_residual": dq_imbalance,
                    "closure_error_delta": dq_net - dq_diversion,
                    "estimated_diversion_disturbance": dq_diversion,
                    "h_mean_before": before["h_mean"],
                    "h_mean_after": after["h_mean"],
                    "delta_h_mean": dh,
                    "h_up_before": before["h_up_mean"],
                    "h_up_after": after["h_up_mean"],
                    "delta_h_up": dh_up,
                    "h_down_before": before["h_down_mean"],
                    "h_down_after": after["h_down_mean"],
                    "delta_h_down": dh_down,
                    "diversion_coverage_before": before.get("diversion_coverage", math.nan),
                    "diversion_coverage_after": after.get("diversion_coverage", math.nan),
                    "is_effective_transition": is_effective,
                    "transition_reason": reason,
                    "confidence": confidence,
                    "interpretation": (
                        "after diverts more"
                        if dq_diversion > 0
                        else "after diverts less"
                        if dq_diversion < 0
                        else "no measured diversion change"
                    ),
                }
            )

    return pd.DataFrame(rows)


def keep_effective_transitions(transitions: pd.DataFrame) -> pd.DataFrame:
    if transitions.empty:
        return transitions
    filtered = transitions[
        transitions["transition_data_continuous"].fillna(False)
        & transitions["is_effective_transition"].fillna(False)
        & transitions["transition_reason"].ne("data_gap")
        & transitions["confidence"].isin(["high", "medium"])
    ].copy()
    return filtered.reset_index(drop=True)


def build_pool_operating_ranges(
    segments: pd.DataFrame,
    transitions: pd.DataFrame,
    thresholds: Thresholds,
) -> pd.DataFrame:
    """Summarize steady operating points and independent disturbance envelopes."""
    columns = [
        "pool_id", "canal_id", "up_station_name", "down_station_name",
        "q_in_min", "q_in_max", "q_net_min", "q_net_max",
        "h_down_min", "h_down_max",
        "delta_q_out_min", "delta_q_out_max",
        "delta_q_diversion_min", "delta_q_diversion_max",
        "delta_q_min", "delta_q_max",
    ]
    if segments.empty:
        return pd.DataFrame(columns=columns)

    group_keys = ["pool_id", "canal_id"]
    result = (
        segments.groupby(group_keys, as_index=False)
        .agg(
            up_station_name=("up_station_name", "first"),
            down_station_name=("down_station_name", "first"),
            q_in_min=("q_in_mean", "min"),
            q_in_max=("q_in_mean", "max"),
            q_net_min=("q_net_mean", "min"),
            q_net_max=("q_net_mean", "max"),
            h_down_min=("h_down_mean", "min"),
            h_down_max=("h_down_mean", "max"),
        )
    )

    disturbance_frames = []
    disturbance_specs = [
        (
            "delta_q_out",
            thresholds.effective_q_threshold,
            "delta_q_out_min",
            "delta_q_out_max",
        ),
        (
            "delta_q_diversion_measured",
            thresholds.disturbance_abs_threshold,
            "delta_q_diversion_min",
            "delta_q_diversion_max",
        ),
    ]
    for source_column, minimum_change, minimum_name, maximum_name in disturbance_specs:
        if transitions.empty or source_column not in transitions:
            continue
        source = transitions[group_keys + [source_column]].copy()
        source[source_column] = pd.to_numeric(source[source_column], errors="coerce")
        source = source[source[source_column].abs().ge(minimum_change)].copy()
        if source.empty:
            continue
        source_stats = (
            source.groupby(group_keys, as_index=False)[source_column]
            .agg(**{minimum_name: "min", maximum_name: "max"})
        )
        result = result.merge(source_stats, on=group_keys, how="left")
        disturbance_frames.append(
            source.rename(columns={source_column: "delta_q"})[
                group_keys + ["delta_q"]
            ]
        )

    if disturbance_frames:
        all_disturbances = pd.concat(disturbance_frames, ignore_index=True)
        overall_stats = (
            all_disturbances.groupby(group_keys, as_index=False)["delta_q"]
            .agg(delta_q_min="min", delta_q_max="max")
        )
        result = result.merge(overall_stats, on=group_keys, how="left")

    return result.reindex(columns=columns).sort_values("pool_id").reset_index(drop=True)


def robust_noise_scale(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) < 3:
        return math.nan
    median = float(values.median())
    mad = float((values - median).abs().median())
    return 1.4826 * mad


def first_persistent_response(
    frame: pd.DataFrame,
    column: str,
    baseline: float,
    direction: float,
    threshold: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    persistence_samples: int,
) -> pd.Timestamp | None:
    candidate = frame.loc[
        frame["time"].between(start, end), ["time", column]
    ].dropna()
    if candidate.empty or not np.isfinite(baseline):
        return None
    candidate = candidate.sort_values("time").drop_duplicates("time", keep="last")
    aligned_change = direction * (
        pd.to_numeric(candidate[column], errors="coerce") - baseline
    )
    reached = aligned_change.ge(threshold).to_numpy(dtype=bool)
    required = max(int(persistence_samples), 1)
    for index in range(0, len(candidate) - required + 1):
        if reached[index : index + required].all():
            return pd.Timestamp(candidate.iloc[index]["time"])
    return None


def equivalent_response_time_minutes(
    frame: pd.DataFrame,
    baseline: float,
    target_change: float,
    event_time: pd.Timestamp,
    completion_time: pd.Timestamp,
) -> float:
    if (
        frame.empty
        or not np.isfinite(baseline)
        or not np.isfinite(target_change)
        or abs(target_change) < 1e-12
        or completion_time < event_time
    ):
        return math.nan

    series = frame.loc[
        frame["time"].between(event_time, completion_time), ["time", "q_in"]
    ].dropna()
    if series.empty:
        return math.nan
    series = series.sort_values("time").drop_duplicates("time", keep="last")

    direction = 1.0 if target_change > 0 else -1.0
    progress = (
        direction * (series["q_in"].to_numpy(dtype=float) - baseline)
        / abs(target_change)
    )
    progress = np.clip(progress, 0.0, 1.0)
    elapsed_seconds = (
        series["time"] - event_time
    ).dt.total_seconds().to_numpy(dtype=float)

    if elapsed_seconds[0] > 0:
        elapsed_seconds = np.insert(elapsed_seconds, 0, 0.0)
        progress = np.insert(progress, 0, 0.0)
    if elapsed_seconds[-1] < (completion_time - event_time).total_seconds():
        elapsed_seconds = np.append(
            elapsed_seconds, (completion_time - event_time).total_seconds()
        )
        progress = np.append(progress, progress[-1])
    return float(np.trapz(1.0 - progress, elapsed_seconds) / 60.0)


def estimate_control_response_times(
    transitions: pd.DataFrame,
    pool_series: pd.DataFrame,
    thresholds: Thresholds,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate downstream-disturbance to upstream-flow response times."""
    event_columns = [
        "event_id", "pool_id", "canal_id", "up_station_name",
        "down_station_name", "from_segment", "to_segment",
        "disturbance_source", "direction", "transition_reason", "confidence",
        "search_start", "search_end", "disturbance_time",
        "upstream_response_time", "upstream_90pct_time",
        "tr_onset_min", "tr_onset_lower_min", "tr_onset_upper_min",
        "tr_to_90pct_min", "tr_equivalent_min", "tau_min",
        "tr_onset_over_tau", "tr_equivalent_over_tau",
        "sampling_interval_min", "source_baseline_m3s",
        "source_steady_change_m3s", "source_detection_threshold_m3s",
        "q_in_baseline_m3s", "q_in_steady_change_m3s",
        "q_in_detection_threshold_m3s", "response_status",
    ]
    summary_columns = [
        "pool_id", "canal_id", "disturbance_source", "direction", "event_count",
        "valid_onset_count", "valid_equivalent_count",
        "tr_onset_median_min", "tr_onset_p90_min", "tr_onset_p95_min",
        "tr_onset_upper_p95_min", "tr_onset_max_min", "tr_equivalent_median_min",
        "tr_equivalent_p90_min", "tr_equivalent_p95_min",
        "tr_onset_over_tau_median", "tr_onset_over_tau_p95",
    ]
    if transitions.empty or pool_series.empty:
        return pd.DataFrame(columns=event_columns), pd.DataFrame(columns=summary_columns)

    rows = []
    flow_threshold = max(
        thresholds.disturbance_abs_threshold,
        thresholds.effective_q_threshold,
    )
    pre_window = pd.Timedelta(hours=thresholds.response_pre_hours)
    max_search = pd.Timedelta(hours=thresholds.response_search_hours)

    pool_metadata = (
        pool_series.sort_values("time")
        .drop_duplicates("pool_id")
        .set_index("pool_id")
    )
    for event_number, transition in enumerate(
        transitions.sort_values(["pool_id", "transition_start"]).to_dict("records"),
        start=1,
    ):
        pool_id = int(transition["pool_id"])
        pool = (
            pool_series[pool_series["pool_id"] == pool_id]
            .sort_values("time")
            .drop_duplicates("time", keep="last")
            .copy()
        )
        search_start = pd.Timestamp(transition["transition_start"])
        transition_end = pd.Timestamp(transition["transition_end"])
        search_end = min(transition_end, search_start + max_search)
        sample_steps = (
            pool.loc[pool["time"].between(search_start - pre_window, search_end), "time"]
            .sort_values()
            .diff()
            .dt.total_seconds()
            .dropna()
            / 60.0
        )
        sampling_interval = (
            float(sample_steps.median()) if not sample_steps.empty else math.nan
        )
        pre_data = pool[
            (pool["time"] >= search_start - pre_window)
            & (pool["time"] < search_start)
        ]

        diversion_change = to_float(transition.get("delta_q_diversion_measured"))
        diversion_coverage = min(
            to_float(transition.get("diversion_coverage_before")),
            to_float(transition.get("diversion_coverage_after")),
        )
        if (
            np.isfinite(diversion_change)
            and abs(diversion_change) >= flow_threshold
            and np.isfinite(diversion_coverage)
            and diversion_coverage >= thresholds.diversion_min_coverage
        ):
            source_column = "q_diversion"
            source_name = "diversion_flow"
            source_baseline = to_float(transition.get("q_diversion_before"))
            source_change = diversion_change
            source_after = to_float(transition.get("q_diversion_after"))
        else:
            source_column = "q_out"
            source_name = "downstream_outflow"
            source_baseline = to_float(transition.get("q_out_before"))
            source_change = to_float(transition.get("delta_q_out"))
            source_after = to_float(transition.get("q_out_after"))

        local_source = pd.to_numeric(
            pre_data.get(source_column, pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        if not local_source.empty:
            source_baseline = float(local_source.median())
            if np.isfinite(source_after):
                source_change = source_after - source_baseline

        q_in_baseline = to_float(transition.get("q_in_before"))
        local_q_in = pd.to_numeric(
            pre_data.get("q_in", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        if not local_q_in.empty:
            q_in_baseline = float(local_q_in.median())
        q_in_after = to_float(transition.get("q_in_after"))
        q_in_change = (
            q_in_after - q_in_baseline
            if np.isfinite(q_in_after) and np.isfinite(q_in_baseline)
            else to_float(transition.get("delta_q_in"))
        )

        metadata = pool_metadata.loc[pool_id]
        base_row = {
            "event_id": event_number,
            "pool_id": pool_id,
            "canal_id": transition.get("canal_id", ""),
            "up_station_name": metadata.get("up_station_name", ""),
            "down_station_name": metadata.get("down_station_name", ""),
            "from_segment": transition.get("from_segment"),
            "to_segment": transition.get("to_segment"),
            "disturbance_source": source_name,
            "direction": (
                "increase" if source_change > 0 else "decrease"
                if source_change < 0 else "unknown"
            ),
            "transition_reason": transition.get("transition_reason", ""),
            "confidence": transition.get("confidence", ""),
            "search_start": search_start,
            "search_end": search_end,
            "tau_min": to_float(metadata.get("tau_min")),
            "sampling_interval_min": sampling_interval,
            "source_baseline_m3s": source_baseline,
            "source_steady_change_m3s": source_change,
            "q_in_baseline_m3s": q_in_baseline,
            "q_in_steady_change_m3s": q_in_change,
        }

        if (
            not np.isfinite(source_change)
            or abs(source_change) < flow_threshold
            or not np.isfinite(source_baseline)
        ):
            rows.append(
                {
                    **base_row,
                    "response_status": "no_identifiable_downstream_disturbance",
                }
            )
            continue

        direction = 1.0 if source_change > 0 else -1.0
        source_noise = robust_noise_scale(pre_data[source_column])
        source_threshold = max(
            thresholds.q_noise_floor_abs,
            3.0 * source_noise if np.isfinite(source_noise) else 0.0,
            thresholds.response_threshold_fraction * abs(source_change),
        )
        event_time = first_persistent_response(
            pool,
            source_column,
            source_baseline,
            direction,
            source_threshold,
            search_start,
            search_end,
            thresholds.response_persistence_samples,
        )
        base_row["source_detection_threshold_m3s"] = source_threshold
        if source_threshold > abs(source_change):
            rows.append(
                {
                    **base_row,
                    "response_status": "downstream_change_below_pre_event_noise",
                }
            )
            continue
        base_row["disturbance_time"] = event_time
        if event_time is None:
            rows.append(
                {
                    **base_row,
                    "response_status": "downstream_disturbance_onset_not_found",
                }
            )
            continue

        if (
            not np.isfinite(q_in_change)
            or not np.isfinite(q_in_baseline)
            or direction * q_in_change <= 0
            or abs(q_in_change) < thresholds.q_noise_floor_abs
        ):
            rows.append(
                {
                    **base_row,
                    "response_status": "no_matching_upstream_steady_response",
                }
            )
            continue

        q_in_noise = robust_noise_scale(pre_data["q_in"])
        q_in_threshold = max(
            thresholds.q_noise_floor_abs,
            3.0 * q_in_noise if np.isfinite(q_in_noise) else 0.0,
            thresholds.response_threshold_fraction * abs(q_in_change),
        )
        response_time = first_persistent_response(
            pool,
            "q_in",
            q_in_baseline,
            direction,
            q_in_threshold,
            event_time,
            search_end,
            thresholds.response_persistence_samples,
        )
        base_row["q_in_detection_threshold_m3s"] = q_in_threshold
        if q_in_threshold > abs(q_in_change):
            rows.append(
                {
                    **base_row,
                    "response_status": "upstream_change_below_pre_event_noise",
                }
            )
            continue
        base_row["upstream_response_time"] = response_time
        if response_time is None:
            rows.append(
                {
                    **base_row,
                    "response_status": "upstream_response_onset_not_found",
                }
            )
            continue

        reach_threshold = thresholds.response_reach_fraction * abs(q_in_change)
        completion_time = first_persistent_response(
            pool,
            "q_in",
            q_in_baseline,
            direction,
            reach_threshold,
            response_time,
            search_end,
            thresholds.response_persistence_samples,
        )
        tr_onset = (response_time - event_time).total_seconds() / 60.0
        uncertainty = sampling_interval if np.isfinite(sampling_interval) else 0.0
        tau_min = base_row["tau_min"]
        result = {
            **base_row,
            "upstream_90pct_time": completion_time,
            "tr_onset_min": tr_onset,
            "tr_onset_lower_min": max(0.0, tr_onset - uncertainty),
            "tr_onset_upper_min": tr_onset + uncertainty,
            "tr_to_90pct_min": (
                (completion_time - event_time).total_seconds() / 60.0
                if completion_time is not None else math.nan
            ),
            "tr_equivalent_min": (
                equivalent_response_time_minutes(
                    pool,
                    q_in_baseline,
                    q_in_change,
                    event_time,
                    completion_time,
                )
                if completion_time is not None else math.nan
            ),
            "tr_onset_over_tau": (
                tr_onset / tau_min
                if np.isfinite(tau_min) and tau_min > 0 else math.nan
            ),
            "response_status": (
                "ok_interval_censored"
                if completion_time is not None and tr_onset == 0
                else "ok"
                if completion_time is not None
                else "onset_interval_censored_90pct_not_reached"
                if tr_onset == 0
                else "onset_found_90pct_not_reached"
            ),
        }
        equivalent = result["tr_equivalent_min"]
        result["tr_equivalent_over_tau"] = (
            equivalent / tau_min
            if np.isfinite(equivalent) and np.isfinite(tau_min) and tau_min > 0
            else math.nan
        )
        rows.append(result)

    events = pd.DataFrame(rows).reindex(columns=event_columns)
    valid = events[events["tr_onset_min"].notna()].copy()
    if valid.empty:
        return events, pd.DataFrame(columns=summary_columns)

    def percentile(values: pd.Series, probability: float) -> float:
        clean = pd.to_numeric(values, errors="coerce").dropna()
        return float(clean.quantile(probability)) if not clean.empty else math.nan

    summaries = []
    for keys, group in events.groupby(
        ["pool_id", "canal_id", "disturbance_source", "direction"],
        dropna=False,
    ):
        onset = pd.to_numeric(group["tr_onset_min"], errors="coerce")
        onset_upper = pd.to_numeric(group["tr_onset_upper_min"], errors="coerce")
        equivalent = pd.to_numeric(group["tr_equivalent_min"], errors="coerce")
        ratio = pd.to_numeric(group["tr_onset_over_tau"], errors="coerce")
        summaries.append(
            {
                "pool_id": keys[0],
                "canal_id": keys[1],
                "disturbance_source": keys[2],
                "direction": keys[3],
                "event_count": len(group),
                "valid_onset_count": int(onset.notna().sum()),
                "valid_equivalent_count": int(equivalent.notna().sum()),
                "tr_onset_median_min": percentile(onset, 0.50),
                "tr_onset_p90_min": percentile(onset, 0.90),
                "tr_onset_p95_min": percentile(onset, 0.95),
                "tr_onset_upper_p95_min": percentile(onset_upper, 0.95),
                "tr_onset_max_min": float(onset.max()) if onset.notna().any() else math.nan,
                "tr_equivalent_median_min": percentile(equivalent, 0.50),
                "tr_equivalent_p90_min": percentile(equivalent, 0.90),
                "tr_equivalent_p95_min": percentile(equivalent, 0.95),
                "tr_onset_over_tau_median": percentile(ratio, 0.50),
                "tr_onset_over_tau_p95": percentile(ratio, 0.95),
            }
        )
    summary = pd.DataFrame(summaries).reindex(columns=summary_columns)
    return events, summary


def save_control_response_time_results(
    output_dir: Path,
    events: pd.DataFrame,
    summary: pd.DataFrame,
) -> Path:
    output_path = output_dir / "control_response_time_results.xlsx"
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        events.to_excel(writer, sheet_name="events", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        notes = pd.DataFrame(
            {
                "item": [
                    "tr_onset_min",
                    "tr_equivalent_min",
                    "disturbance_time",
                    "upstream_response_time",
                    "time_resolution",
                ],
                "definition": [
                    "Minutes from detected downstream disturbance onset to the first persistent upstream inflow response.",
                    "Area-equivalent response time including the gradual upstream inflow adjustment until 90% of the steady change.",
                    "First persistent downstream diversion/outflow change; diversion flow is preferred when reliably observed.",
                    "First persistent same-direction upstream inflow change.",
                    "With sampled monitoring data, onset times are interval-censored; use the reported lower/upper bounds.",
                ],
            }
        )
        notes.to_excel(writer, sheet_name="definitions", index=False)
    return output_path


def save_outputs(
    output_dir: Path,
    segments: pd.DataFrame,
    transitions: pd.DataFrame,
    quality_issues: pd.DataFrame,
    operating_ranges: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    segment_columns = [
        "pool_id", "segment_no", "canal_id", "up_station_name",
        "down_station_name", "segment_start", "segment_end", "duration_h",
        "tau_min", "configured_window_hours",
        "h_up_mean", "h_down_mean", "h_up_slope_m_per_h",
        "h_down_slope_m_per_h", "h_up_range_m", "h_down_range_m",
        "q_in_mean", "q_out_mean", "q_in_slope_m3s_per_h",
        "q_out_slope_m3s_per_h", "q_net_mean", "q_diversion_mean",
        "q_balance_residual_mean", "diversion_coverage",
    ]
    segment_output = segments.rename(
        columns={"q_imbalance_mean": "q_balance_residual_mean"}
    ).reindex(columns=segment_columns)

    transition_columns = [
        "pool_id", "canal_id", "from_segment", "to_segment",
        "transition_start", "transition_end", "transition_duration_h",
        "q_in_before", "q_in_after", "delta_q_in",
        "q_out_before", "q_out_after", "delta_q_out", "delta_q_net",
        "q_diversion_before", "q_diversion_after", "delta_q_diversion_measured",
        "delta_q_balance_residual", "h_up_before", "h_up_after", "delta_h_up",
        "h_down_before", "h_down_after", "delta_h_down",
        "diversion_coverage_before", "diversion_coverage_after",
        "transition_reason", "confidence", "interpretation",
    ]
    transition_output = transitions.reindex(columns=transition_columns)

    quality_columns = [
        "time", "entity_type", "entity_id", "entity_name", "variable",
        "raw_value", "reason",
    ]
    quality_output = quality_issues.reindex(columns=quality_columns)

    segment_output.to_csv(
        output_dir / "steady_segments.csv", index=False, encoding="utf-8-sig"
    )
    transition_output.to_csv(
        output_dir / "steady_transitions.csv", index=False, encoding="utf-8-sig"
    )
    quality_output.to_csv(
        output_dir / "data_quality_issues.csv", index=False, encoding="utf-8-sig"
    )
    operating_ranges.to_csv(
        output_dir / "pool_operating_ranges.csv", index=False, encoding="utf-8-sig"
    )

    obsolete_files = [
        "station_profile.csv", "pool_timeseries.csv", "steady_windows.csv",
        "pool_mapping.csv", "diversion_detail_matched.csv", "unmatched_intakes.csv",
        "unmatched_gate_mapping.csv",
    ]
    for filename in obsolete_files:
        path = output_dir / filename
        if path.exists():
            path.unlink()


def build_station_profile(df: pd.DataFrame, station_order: list[str]) -> pd.DataFrame:
    profile = (
        df.groupby(["station_id", "station_name"])
        .agg(
            records=("time", "size"),
            first_time=("time", "min"),
            last_time=("time", "max"),
            flow_mean=("flow", "mean"),
            front_level_mean=("front_level", "mean"),
            back_level_mean=("back_level", "mean"),
        )
        .reset_index()
    )
    order = {sid: i + 1 for i, sid in enumerate(station_order)}
    profile["station_order"] = profile["station_id"].map(order)
    return profile.sort_values("station_order")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect steady states and diversion disturbances from canal monitoring data.")
    parser.add_argument("input", type=Path, nargs="?", default=Path(CONFIG["gate_workbook"]), help="Gate monitoring workbook path (.xlsx)")
    parser.add_argument("--output-dir", default="", help="Full directory for CSV outputs; overrides CONFIG output settings when provided")
    parser.add_argument("--model-param", type=Path, default=Path(CONFIG["model_param_workbook"]), help="Model parameter workbook with canal_para/gate_para/intake_para")
    parser.add_argument("--diversion-dir", type=Path, default=Path(CONFIG["diversion_dir"]), help="Directory containing monthly diversion workbooks")
    parser.add_argument("--diversion-pattern", default=CONFIG["diversion_file_pattern"], help="Glob pattern for diversion workbooks")
    parser.add_argument("--diversion-sheet", default=CONFIG["diversion_sheet"], help="Sheet name for the relevant canal reach; blank means all sheets")
    parser.add_argument("--no-diversion", action="store_true", help="Run old mode without diversion monitoring data")
    parser.add_argument("--window-hours", type=float, default=6.0)
    parser.add_argument("--window-tau-multiplier", type=float, default=3.0, help="Minimum steady window as a multiple of Td")
    parser.add_argument("--step-hours", type=float, default=0.5)
    parser.add_argument("--min-segment-hours", type=float, default=4.0)
    parser.add_argument("--merge-gap-hours", type=float, default=1.0)
    parser.add_argument("--level-slope", type=float, default=0.005, help="Max absolute level slope in m/h")
    parser.add_argument("--level-range", type=float, default=0.04, help="Max smoothed level range in m")
    parser.add_argument("--upstream-level-slope", type=float, default=0.01, help="Auxiliary max upstream level slope in m/h")
    parser.add_argument("--upstream-level-range", type=float, default=0.08, help="Auxiliary max upstream smoothed level range in m")
    parser.add_argument("--q-range-abs", type=float, default=3.0, help="Maximum absolute flow range cap in m3/s")
    parser.add_argument("--q-range-rel", type=float, default=0.05, help="Maximum relative flow range")
    parser.add_argument("--q-noise-floor-abs", type=float, default=1.0, help="Minimum flow-range allowance in m3/s")
    parser.add_argument("--q-slope", type=float, default=0.5, help="Max absolute inlet/outlet flow slope in m3/s/h")
    parser.add_argument("--qnet-range-abs", type=float, default=3.0, help="Max net/diversion/residual flow range in m3/s")
    parser.add_argument("--gate-range", type=float, default=80.0, help="Max paired gate mean opening range")
    parser.add_argument("--disturbance-threshold", type=float, default=2.0, help="Minimum absolute diversion disturbance in m3/s")
    parser.add_argument("--effective-h-threshold", type=float, default=0.03, help="Minimum mean level change for effective transition")
    parser.add_argument("--effective-q-threshold", type=float, default=2.0, help="Minimum flow change for effective transition")
    parser.add_argument("--attribution-ratio", type=float, default=0.7, help="Dominance ratio for transition attribution")
    parser.add_argument("--diversion-match-minutes", type=float, default=10.0, help="Nearest-time tolerance for diversion data")
    parser.add_argument("--diversion-max-interp-hours", type=float, default=1.0, help="Maximum internal diversion-data gap to interpolate")
    parser.add_argument("--diversion-min-coverage", type=float, default=0.8, help="Minimum observed diversion coverage in a steady window")
    parser.add_argument("--max-sample-gap-hours", type=float, default=1.0, help="Maximum allowed sample gap inside a continuous period")
    parser.add_argument("--similar-merge-gap-hours", type=float, default=6.0, help="Maximum gap for merging statistically identical steady segments")
    parser.add_argument("--response-pre-hours", type=float, default=6.0, help="Pre-event window used to estimate upstream/downstream flow noise")
    parser.add_argument("--response-search-hours", type=float, default=12.0, help="Maximum time after a steady segment ends to search for disturbance and upstream response")
    parser.add_argument("--response-threshold-fraction", type=float, default=0.05, help="Minimum persistent response as a fraction of the steady flow change")
    parser.add_argument("--response-reach-fraction", type=float, default=0.90, help="Fraction of the upstream steady flow change used as response completion")
    parser.add_argument("--response-persistence-samples", type=int, default=2, help="Consecutive samples required to confirm a flow change")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args)
    thresholds = Thresholds(
        window_hours=args.window_hours,
        window_tau_multiplier=args.window_tau_multiplier,
        step_hours=args.step_hours,
        min_segment_hours=args.min_segment_hours,
        merge_gap_hours=args.merge_gap_hours,
        level_slope_m_per_h=args.level_slope,
        level_range_m=args.level_range,
        upstream_level_slope_m_per_h=args.upstream_level_slope,
        upstream_level_range_m=args.upstream_level_range,
        q_range_abs=args.q_range_abs,
        q_range_rel=args.q_range_rel,
        q_noise_floor_abs=args.q_noise_floor_abs,
        q_slope_m3s_per_h=args.q_slope,
        qnet_range_abs=args.qnet_range_abs,
        gate_range=args.gate_range,
        disturbance_abs_threshold=args.disturbance_threshold,
        effective_h_threshold=args.effective_h_threshold,
        effective_q_threshold=args.effective_q_threshold,
        attribution_ratio=args.attribution_ratio,
        diversion_match_tolerance_minutes=args.diversion_match_minutes,
        diversion_max_interp_hours=args.diversion_max_interp_hours,
        diversion_min_coverage=args.diversion_min_coverage,
        max_sample_gap_hours=args.max_sample_gap_hours,
        similar_segment_merge_gap_hours=args.similar_merge_gap_hours,
        response_pre_hours=args.response_pre_hours,
        response_search_hours=args.response_search_hours,
        response_threshold_fraction=args.response_threshold_fraction,
        response_reach_fraction=args.response_reach_fraction,
        response_persistence_samples=args.response_persistence_samples,
    )

    raw = read_monitoring_workbook(args.input)
    raw, monitoring_issues = clean_monitoring_outliers(raw)
    diversion_issues = pd.DataFrame()
    mapping = None
    if args.no_diversion:
        station_order = infer_station_order(raw)
        pool_series = build_pool_series(raw, station_order)
    else:
        canal, _gate, intake = read_model_mapping(args.model_param)
        mapping = match_station_ids_to_model(raw, canal, output_dir)
        station_order = infer_station_order(raw)
        pool_series = build_pool_series(raw, mapping=mapping)
        diversion_pattern = args.diversion_pattern or "*.xlsx"
        diversion_paths = sorted(
            path for path in args.diversion_dir.glob(diversion_pattern)
            if not path.name.startswith("~$")
        )
        if not diversion_paths:
            raise FileNotFoundError(f"No diversion workbooks found: {args.diversion_dir / diversion_pattern}")
        diversion = read_diversion_workbooks(diversion_paths, args.diversion_sheet or None)
        diversion, diversion_issues = clean_diversion_outliers(diversion)
        pool_diversion, _diversion_detail = build_pool_diversion_series(diversion, mapping, intake)
        no_diversion_pool_ids = {
            int(row["pool_id"])
            for row in mapping.to_dict("records")
            if not row["intake_list"]
        }
        pool_series = attach_diversion(
            pool_series,
            pool_diversion,
            thresholds.diversion_match_tolerance_minutes,
            thresholds.diversion_max_interp_hours,
            no_diversion_pool_ids,
        )

    windows = classify_windows(pool_series, thresholds)
    segments = merge_steady_segments(windows, thresholds)
    segments = merge_similar_steady_segments(segments, pool_series, thresholds)
    transitions = estimate_transitions(segments, thresholds, pool_series)
    transitions = keep_effective_transitions(transitions)
    operating_ranges = build_pool_operating_ranges(segments, transitions, thresholds)
    response_events, response_summary = estimate_control_response_times(
        transitions,
        pool_series,
        thresholds,
    )
    quality_issues = pd.concat(
        [frame for frame in (monitoring_issues, diversion_issues) if not frame.empty],
        ignore_index=True,
    ) if (not monitoring_issues.empty or not diversion_issues.empty) else pd.DataFrame(
        columns=["time", "entity_type", "entity_id", "entity_name", "variable", "raw_value", "reason"]
    )
    save_outputs(
        output_dir,
        segments,
        transitions,
        quality_issues,
        operating_ranges,
    )
    response_output = save_control_response_time_results(
        output_dir,
        response_events,
        response_summary,
    )

    print(f"records={len(raw)} stations={len(station_order)} pools={pool_series['pool_id'].nunique()}")
    print(f"steady_windows={int(windows['is_steady'].sum())}/{len(windows)}")
    print(f"steady_segments={len(segments)} transitions={len(transitions)}")
    print(f"pool_operating_ranges={len(operating_ranges)}")
    print(
        "control_response_events="
        f"{int(response_events['tr_onset_min'].notna().sum())}/{len(response_events)}"
    )
    print(f"control_response_output={response_output.resolve()}")
    print(f"output_dir={output_dir.resolve()}")


if __name__ == "__main__":
    main()

