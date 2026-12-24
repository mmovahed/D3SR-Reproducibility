import ast
import io
import json
import math
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = APP_DIR / "Fokker_Plank"
TARGET_LABELS = {
    "PaperAccuracy",
    "PaperSeeds",
    "PaperScale_Case3",
    "PaperScale_Case6",
    "PaperCacheOn",
    "PaperCacheOff",
    "PaperNoveltyOn",
    "PaperNoveltyOff",
    "PaperHashRoutingOn",
    "PaperHashRoutingOff",
}
STANDARD_FILES = [
    "run_config.csv",
    "run_manifest.csv",
    "summary.csv",
    "seed_log.csv",
    "episode_log.csv",
    "expression_log.csv",
    "solver_log.csv",
    "root_log_rank0.csv",
]
PLOT_TEMPLATE = "plotly_white"
SUCCESS_THRESHOLD_DEFAULT = 0.1
TARGET_LOSS_DEFAULT = 1e-2
TARGET_LOSS_PRESETS = [1e-1, 1e-2, 1e-3, 1e-4]
PAPER_SCALE_MPI_ORDER = ["1", "3", "5", "8", "12"]


st.set_page_config(
    page_title="Paper Results Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.22);
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
        background: rgba(128,128,128,0.055);
    }
    .small-caption {font-size: 0.86rem; opacity: 0.72;}
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_dashboard_theme(theme_name):
    if theme_name == "Dark":
        colors = {
            "app_bg": "#0e1117",
            "sidebar_bg": "#151922",
            "panel_bg": "rgba(255,255,255,0.045)",
            "text": "#f2f4f8",
            "muted": "rgba(242,244,248,0.74)",
            "border": "rgba(255,255,255,0.16)",
        }
    else:
        colors = {
            "app_bg": "#ffffff",
            "sidebar_bg": "#f7f8fb",
            "panel_bg": "rgba(31,41,55,0.035)",
            "text": "#111827",
            "muted": "rgba(17,24,39,0.68)",
            "border": "rgba(17,24,39,0.14)",
        }

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {colors["app_bg"]};
            color: {colors["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background: {colors["sidebar_bg"]};
        }}
        h1, h2, h3, h4, h5, h6, p, label, span {{
            color: {colors["text"]};
        }}
        div[data-testid="stMetric"] {{
            border: 1px solid {colors["border"]};
            background: {colors["panel_bg"]};
        }}
        .small-caption {{
            color: {colors["muted"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def safe_float(value, default=math.nan):
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value, default=0):
    try:
        if value in ("", None):
            return default
        return int(float(value))
    except Exception:
        return default


def is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def parse_counter(value):
    if isinstance(value, dict):
        return {str(k): int(v) for k, v in value.items()}
    if value in ("", None) or pd.isna(value):
        return {}
    try:
        parsed = ast.literal_eval(str(value))
        return {str(k): int(v) for k, v in dict(parsed).items()}
    except Exception:
        return {}


def parse_env(value):
    if value in ("", None) or pd.isna(value):
        return {}
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
        return dict(parsed)
    except Exception:
        try:
            return json.loads(text)
        except Exception:
            return {}


def human_number(value, decimals=2):
    if value is None or pd.isna(value):
        return "-"
    try:
        value = float(value)
    except Exception:
        return str(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.{decimals}f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.{decimals}f}K"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:.{decimals}f}"


def infer_from_run_name(name):
    pattern = re.compile(
        r"(?P<case>Case\d+)_label-(?P<label>.*?)_seed-(?P<seed>.*?)_"
        r"mpi-(?P<mpi>\d+)_solvers-(?P<solvers>\d+)_islands-(?P<islands>\d+)_"
        r"(?P<timestamp>\d{8}_\d{6}_\d+)"
    )
    match = pattern.match(name)
    return match.groupdict() if match else {}


@st.cache_data(show_spinner=False)
def read_csv_cached(path_string):
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_run_csv(run_dir, filename):
    run_dir = Path(run_dir)
    merged = run_dir / filename
    if merged.exists():
        return read_csv_cached(str(merged))
    if filename in {"seed_log.csv", "episode_log.csv", "expression_log.csv", "solver_log.csv"}:
        prefix = filename.replace(".csv", "")
        shards = sorted(run_dir.glob(f"{prefix}_rank*.csv"))
        frames = [read_csv_cached(str(path)) for path in shards]
        frames = [frame for frame in frames if not frame.empty]
        if frames:
            return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


@st.cache_data(show_spinner=True)
def discover_runs(results_root_string):
    root = Path(results_root_string)
    records = []
    if not root.exists():
        return pd.DataFrame()

    for summary_path in root.glob("Case*/**/summary.csv"):
        run_dir = summary_path.parent
        config_path = run_dir / "run_config.csv"
        summary = read_csv_cached(str(summary_path))
        config = read_csv_cached(str(config_path))
        if summary.empty:
            continue
        summary_row = summary.iloc[-1].to_dict()
        config_row = config.iloc[-1].to_dict() if not config.empty else {}
        inferred = infer_from_run_name(run_dir.name)

        case = str(config_row.get("case") or inferred.get("case") or run_dir.parents[1].name)
        label = str(config_row.get("environment_variables", ""))
        env = parse_env(config_row.get("environment_variables", ""))
        label = env.get("FP_RUN_LABEL") or inferred.get("label") or run_dir.parent.name
        seed = config_row.get("seed") or inferred.get("seed")
        mpi_size = config_row.get("mpi_size") or inferred.get("mpi")

        record = {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "case": case,
            "label": str(label),
            "seed": str(seed),
            "mpi_size": safe_int(mpi_size),
            "num_solvers": safe_int(config_row.get("num_solvers") or inferred.get("solvers")),
            "num_workers": safe_int(config_row.get("num_workers")),
            "num_islands": safe_int(config_row.get("num_islands") or inferred.get("islands")),
            "episodes": safe_int(config_row.get("episodes")),
            "max_steps": safe_int(config_row.get("max_steps")),
            "start_time": config_row.get("start_time", ""),
            "end_time": config_row.get("end_time", ""),
            "wall_time_seconds": safe_float(config_row.get("wall_time_seconds")),
            "disable_novelty": is_true(config_row.get("disable_novelty")),
            "disable_cache": is_true(config_row.get("disable_cache")),
            "disable_migration": is_true(config_row.get("disable_migration")),
            "disable_hash_routing": is_true(config_row.get("disable_hash_routing")),
            "command_line": config_row.get("command_line", ""),
            "run_config_path": str(config_path),
            "summary_path": str(summary_path),
            "target_label": str(label) in TARGET_LABELS,
        }
        for key, value in summary_row.items():
            if key in {
                "best_expression",
                "best_solution",
                "solver_assignment_counts",
                "solver_actual_solve_counts",
                "solver_cache_hit_counts",
            }:
                record[key] = value
            else:
                record[key] = safe_float(value)
        records.append(record)

    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["case_num"] = df["case"].str.extract(r"(\d+)").astype(float)
    return df.sort_values(["case_num", "label", "seed", "mpi_size", "run_id"]).reset_index(drop=True)


def apply_filters(df, labels, cases, mpis, seeds):
    if df.empty:
        return df
    out = df.copy()
    if labels:
        out = out[out["label"].isin(labels)]
    if cases:
        out = out[out["case"].isin(cases)]
    if mpis:
        out = out[out["mpi_size"].isin(mpis)]
    if seeds:
        out = out[out["seed"].isin(seeds)]
    return out


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def to_latex_bytes(df, caption=None, label=None):
    return df.to_latex(index=False, escape=True, caption=caption, label=label).encode("utf-8")


def to_excel_bytes(tables):
    buffer = io.BytesIO()
    try:
        writer = pd.ExcelWriter(buffer, engine="xlsxwriter")
    except ModuleNotFoundError:
        writer = pd.ExcelWriter(buffer)
    with writer:
        for name, df in tables.items():
            sheet = re.sub(r"[^A-Za-z0-9_]+", "_", name)[:31] or "Sheet1"
            df.to_excel(writer, sheet_name=sheet, index=False)
    return buffer.getvalue()


def drop_duplicate_columns(df):
    if df.empty:
        return df
    return df.loc[:, ~pd.Index(df.columns).duplicated()].copy()


def themed_export_figure(fig):
    out = go.Figure(fig)
    if PLOT_TEMPLATE == "plotly_white":
        out.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font_color="#111827",
        )
    else:
        out.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#f2f4f8",
        )
    return out


def fig_to_download(fig, fmt):
    fig = themed_export_figure(fig)
    if fmt == "html":
        return fig.to_html(include_plotlyjs="cdn").encode("utf-8"), "text/html"
    try:
        scale = 6 if fmt == "png" else 1
        data = fig.to_image(format=fmt, width=1200, height=760, scale=scale)
        mime = {
            "pdf": "application/pdf",
            "svg": "image/svg+xml",
            "png": "image/png",
        }[fmt]
        return data, mime
    except Exception as exc:
        st.warning(
            f"Figure export to {fmt.upper()} requires Plotly image export support. "
            f"Install kaleido if needed. Details: {exc}"
        )
        return None, None


def download_table_buttons(df, basename, include_excel=False):
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.download_button(
            "Export CSV",
            to_csv_bytes(df),
            file_name=f"{basename}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Export LaTeX",
            to_latex_bytes(df, caption=basename.replace("_", " ").title(), label=f"tab:{basename}"),
            file_name=f"{basename}.tex",
            mime="application/x-tex",
            use_container_width=True,
        )
    if include_excel:
        with c3:
            st.download_button(
                "Export Excel",
                to_excel_bytes({basename: df}),
                file_name=f"{basename}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )


def download_figure_buttons(fig, basename):
    safe_key = re.sub(r"[^A-Za-z0-9_]+", "_", basename)
    c1, c2 = st.columns([1, 2])
    with c1:
        fmt = st.selectbox(
            "Export format",
            ["png", "pdf", "svg", "html"],
            key=f"figure_export_format_{safe_key}",
            label_visibility="collapsed",
        )
    with c2:
        if st.button(f"Prepare {fmt.upper()}", key=f"prepare_figure_export_{safe_key}", use_container_width=True):
            data, mime = fig_to_download(fig, fmt)
            if data:
                st.session_state[f"figure_export_data_{safe_key}"] = data
                st.session_state[f"figure_export_mime_{safe_key}"] = mime
                st.session_state[f"figure_export_fmt_{safe_key}"] = fmt
    data_key = f"figure_export_data_{safe_key}"
    if data_key in st.session_state:
        prepared_fmt = st.session_state.get(f"figure_export_fmt_{safe_key}", fmt)
        st.download_button(
            f"Download {prepared_fmt.upper()}",
            st.session_state[data_key],
            file_name=f"{basename}.{prepared_fmt}",
            mime=st.session_state.get(f"figure_export_mime_{safe_key}", "application/octet-stream"),
            use_container_width=True,
            key=f"download_figure_export_{safe_key}",
        )


def format_mean_std(mean_value, std_value, decimals=3):
    if pd.isna(mean_value):
        return "N/A"
    if pd.isna(std_value):
        return f"{mean_value:.{decimals}g}"
    return f"{mean_value:.{decimals}g} +/- {std_value:.{decimals}g}"


def format_range_or_iqr(series, decimals=3):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if len(values) == 0:
        return "N/A"
    if len(values) == 1:
        return "N/A"
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    if len(values) >= 3:
        return f"IQR {q1:.{decimals}g}-{q3:.{decimals}g}"
    return f"Range {values.min():.{decimals}g}-{values.max():.{decimals}g}"


def iqr_bounds(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return math.nan, math.nan, math.nan
    return values.quantile(0.25), values.median(), values.quantile(0.75)


def min_max_bounds(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return math.nan, math.nan
    return values.min(), values.max()


def best_per_case(df, label_filter=None):
    data = df.copy()
    if label_filter:
        data = data[data["label"].isin(label_filter)]
    if data.empty:
        return data
    idx = data.groupby("case")["best_loss"].idxmin()
    cols = [
        "case",
        "label",
        "seed",
        "mpi_size",
        "best_loss",
        "best_expression",
        "best_solution",
        "time_to_best",
        "episode_to_best",
        "wall_time_seconds",
        "total_generated_expressions",
        "total_unique_expressions",
    ]
    table = data.loc[idx, cols].sort_values("case")
    table = table.rename(
        columns={
            "best_loss": "residual",
            "best_expression": "best_expression",
            "best_solution": "best_symbolic_solution",
        }
    )
    table.insert(2, "best_loss", table["residual"])
    return table


def robustness_table(df, threshold):
    seeds = df[df["label"].eq("PaperSeeds")].copy()
    if seeds.empty:
        return seeds
    grouped = seeds.groupby("case", as_index=False).agg(
        runs=("run_id", "count"),
        mean_best_loss=("best_loss", "mean"),
        std_best_loss=("best_loss", "std"),
        min_best_loss=("best_loss", "min"),
        max_best_loss=("best_loss", "max"),
        mean_time_to_best=("time_to_best", "mean"),
    )
    success = seeds.assign(success=seeds["best_loss"] <= threshold).groupby("case")["success"].mean()
    grouped["success_rate"] = grouped["case"].map(success).fillna(0.0)
    return grouped.sort_values("case")


def first_available(row, names):
    for name in names:
        if name in row and row.get(name) not in ("", None) and not pd.isna(row.get(name)):
            return row.get(name)
    return math.nan


def truthy_series(series):
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "on"})


def parse_wall_timestamp(value):
    if value in ("", None) or pd.isna(value):
        return pd.NaT
    timestamp = pd.to_datetime(str(value).strip(), errors="coerce")
    if pd.isna(timestamp):
        return pd.NaT
    if getattr(timestamp, "tzinfo", None) is not None:
        try:
            timestamp = timestamp.tz_localize(None)
        except TypeError:
            timestamp = timestamp.tz_convert(None)
    return timestamp


def manifest_value(run_dir, key):
    manifest = read_run_csv(run_dir, "run_manifest.csv")
    if manifest.empty or not {"key", "value"}.issubset(manifest.columns):
        return ""
    matches = manifest[manifest["key"].astype(str).eq(key)]
    if matches.empty:
        return ""
    return matches["value"].iloc[0]


@st.cache_data(show_spinner=False)
def legacy_start_timestamp(run_dir):
    paths = sorted(Path(run_dir).glob("DDQN_Results_*.txt"))
    paths = sorted(paths, key=lambda path: (0 if path.name == "DDQN_Results_0.txt" else 1, path.name))
    pattern = re.compile(r"Start time:\s*(.+)")
    for path in paths:
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    match = pattern.search(line)
                    if match:
                        timestamp = parse_wall_timestamp(match.group(1))
                        if pd.notna(timestamp):
                            return timestamp
        except OSError:
            continue
    return pd.NaT


def run_start_timestamp(run):
    timestamp = parse_wall_timestamp(run.get("start_time", ""))
    if pd.notna(timestamp):
        return timestamp, "run_config.csv:start_time"
    timestamp = parse_wall_timestamp(manifest_value(run.get("run_dir", ""), "start_time"))
    if pd.notna(timestamp):
        return timestamp, "run_manifest.csv:start_time"
    timestamp = legacy_start_timestamp(run.get("run_dir", ""))
    if pd.notna(timestamp):
        return timestamp, "DDQN_Results_rank0_start"
    return pd.NaT, "unavailable"


@st.cache_data(show_spinner=False)
def parse_ddqn_discoveries(run_dir):
    paths = sorted(Path(run_dir).glob("DDQN_Results_*.txt"))
    rows = []
    header_pattern = re.compile(
        r"\[Rank\s+(?P<rank>\d+)\]\s+Episode:\s+(?P<episode>\d+)\s+\|\s+"
        r"Step:\s+(?P<step>\d+)\s+\|\s+Time:\s+(?P<timestamp>.+)"
    )
    loss_pattern = re.compile(r"MAE\(loss\):\s*(?P<loss>[-+0-9.eE]+)")

    for path in paths:
        current = None
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    header = header_pattern.match(line)
                    if header:
                        current = {
                            "rank": safe_int(header.group("rank"), math.nan),
                            "episode": safe_int(header.group("episode"), math.nan),
                            "step": safe_int(header.group("step"), math.nan),
                            "first_target_time": parse_wall_timestamp(header.group("timestamp")),
                            "timestamp": parse_wall_timestamp(header.group("timestamp")),
                            "expression": "",
                            "solution": "",
                            "loss": math.nan,
                            "ddqn_file": path.name,
                        }
                        continue
                    if current is None:
                        continue
                    if line.startswith("Expression:"):
                        current["expression"] = line.split("Expression:", 1)[1].strip()
                        continue
                    if line.startswith("Solution:"):
                        current["solution"] = line.split("Solution:", 1)[1].strip()
                        continue
                    loss_match = loss_pattern.search(line)
                    if loss_match:
                        current["loss"] = safe_float(loss_match.group("loss"))
                        rows.append(current)
                        current = None
        except OSError:
            continue

    if not rows:
        return pd.DataFrame(), bool(paths)
    out = pd.DataFrame(rows)
    out["loss"] = pd.to_numeric(out["loss"], errors="coerce")
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["first_target_time"] = pd.to_datetime(out["first_target_time"], errors="coerce")
    return out, bool(paths)


def timestamp_column(df):
    candidates = [
        "expression_timestamp",
        "evaluation_timestamp",
        "timestamp",
        "wall_clock_timestamp",
        "start_timestamp",
        "time",
        "datetime",
    ]
    for column in candidates:
        if column in df.columns:
            parsed = pd.to_datetime(df[column], errors="coerce")
            if parsed.notna().any():
                return column, parsed
    return None, None


def elapsed_column(df):
    candidates = [
        "elapsed_since_run_start_seconds",
        "elapsed_time_seconds",
        "time_since_start_seconds",
        "run_elapsed_seconds",
        "timestamp_seconds",
    ]
    for column in candidates:
        if column in df.columns:
            numeric = pd.to_numeric(df[column], errors="coerce")
            if numeric.notna().any():
                return column, numeric
    return None, None


def prepare_expression_timeline(expr, run):
    report = {
        "selected_timestamp_source": "unavailable",
        "expression_rows": len(expr),
        "finite_loss_rows": 0,
        "rows_reaching_target": 0,
        "earliest_target_timestamp": math.nan,
        "earliest_target_loss": math.nan,
        "earliest_target_expression": "",
        "ttt_exact": False,
        "ttt_invalid": False,
        "row_order_warning": False,
    }
    if expr.empty or "loss" not in expr.columns:
        return expr, report

    out = expr.copy().reset_index().rename(columns={"index": "_original_order"})
    out["_loss_numeric"] = pd.to_numeric(out["loss"], errors="coerce")
    report["finite_loss_rows"] = int(out["_loss_numeric"].notna().sum())

    start, _ = run_start_timestamp(run)
    column, timestamps = timestamp_column(out)
    if column and pd.notna(start):
        timestamps = timestamps.map(parse_wall_timestamp)
        elapsed = (timestamps - start).dt.total_seconds()
        if elapsed.notna().any():
            out["elapsed_since_run_start_seconds"] = elapsed
            out["_absolute_timestamp"] = timestamps
            report["selected_timestamp_source"] = "expression_log_absolute_timestamp_exact"
            report["ttt_exact"] = True
            return out, report

    column, elapsed = elapsed_column(out)
    if column:
        out["elapsed_since_run_start_seconds"] = elapsed
        report["selected_timestamp_source"] = "expression_log_elapsed_seconds_exact"
        report["ttt_exact"] = True
        return out, report

    return out, report


def time_to_target_for_run(run, target_loss):
    result = {
        "run_dir": run.get("run_dir", ""),
        "reached_target": False,
        "time_to_target_seconds": math.nan,
        "episode_to_target": math.nan,
        "step_to_target": math.nan,
        "rank_to_target": math.nan,
        "expression_to_target": math.nan,
        "target_expression": "",
        "target_solution": "",
        "loss_at_target": math.nan,
        "time_to_target_source": "unavailable",
        "selected_timestamp_source": "unavailable",
        "time_to_target_exact": False,
        "ttt_invalid": False,
        "row_order_ttt_warning": False,
        "expression_rows": 0,
        "finite_loss_rows": 0,
        "rows_reaching_target": 0,
        "earliest_target_timestamp": math.nan,
        "earliest_target_loss": math.nan,
        "earliest_target_expression": "",
        "run_start_time": "",
        "run_start_source": "unavailable",
        "first_target_time": "",
        "ttt_status": "",
    }
    run_start, run_start_source = run_start_timestamp(run)
    result["run_start_source"] = run_start_source
    if pd.notna(run_start):
        result["run_start_time"] = str(run_start)

    ddqn, ddqn_logs_exist = parse_ddqn_discoveries(run["run_dir"])
    if ddqn_logs_exist:
        result["selected_timestamp_source"] = "ddqn_legacy_timestamp_exact"
        result["expression_rows"] = int(len(ddqn))
        result["finite_loss_rows"] = int(ddqn["loss"].notna().sum()) if "loss" in ddqn.columns else 0
        if ddqn.empty or "loss" not in ddqn.columns:
            result["time_to_target_source"] = "target_not_reached"
            result["ttt_status"] = "target_not_reached"
            return result
        finite_mask = ddqn["loss"].notna() & ddqn["loss"].map(math.isfinite)
        target_mask = finite_mask & (ddqn["loss"] <= target_loss) & ddqn["timestamp"].notna()
        result["rows_reaching_target"] = int(target_mask.sum())
        if not target_mask.any():
            result["time_to_target_source"] = "target_not_reached"
            result["ttt_status"] = "target_not_reached"
            return result
        candidates = ddqn[target_mask].sort_values(["timestamp", "rank", "episode", "step"], kind="mergesort")
        target_row = candidates.iloc[0]
        first_target_time = target_row["timestamp"]
        elapsed = math.nan
        if pd.notna(run_start):
            elapsed = (first_target_time - run_start).total_seconds()
        invalid = (
            not pd.isna(elapsed)
            and safe_float(run.get("wall_time_seconds")) > 0
            and elapsed > safe_float(run.get("wall_time_seconds"))
        )
        result.update(
            {
                "reached_target": not pd.isna(elapsed),
                "time_to_target_seconds": elapsed,
                "episode_to_target": safe_float(target_row.get("episode")),
                "step_to_target": safe_float(target_row.get("step")),
                "rank_to_target": safe_float(target_row.get("rank")),
                "expression_to_target": math.nan,
                "target_expression": target_row.get("expression", ""),
                "target_solution": target_row.get("solution", ""),
                "loss_at_target": safe_float(target_row.get("loss")),
                "time_to_target_source": "ddqn_legacy_timestamp_exact" if not pd.isna(elapsed) else "unavailable",
                "time_to_target_exact": not pd.isna(elapsed),
                "earliest_target_timestamp": str(first_target_time),
                "earliest_target_loss": safe_float(target_row.get("loss")),
                "earliest_target_expression": target_row.get("expression", ""),
                "first_target_time": str(first_target_time),
                "ttt_invalid": bool(invalid or (not pd.isna(elapsed) and elapsed < 0)),
                "ttt_status": "reached" if not pd.isna(elapsed) else "missing_run_start_time",
            }
        )
        return result

    expr = read_run_csv(run["run_dir"], "expression_log.csv")
    expr, report = prepare_expression_timeline(expr, run)
    result.update(
        {
            "expression_rows": report["expression_rows"],
            "finite_loss_rows": report["finite_loss_rows"],
            "selected_timestamp_source": report["selected_timestamp_source"],
            "time_to_target_exact": report["ttt_exact"],
        }
    )

    if not expr.empty and "_loss_numeric" in expr.columns:
        valid_mask = pd.Series(True, index=expr.index)
        if "valid_expression" in expr.columns:
            valid_mask = truthy_series(expr["valid_expression"])
        finite_mask = expr["_loss_numeric"].notna() & expr["_loss_numeric"].map(math.isfinite)
        target_mask = valid_mask & finite_mask & (expr["_loss_numeric"] <= target_loss)
        result["rows_reaching_target"] = int(target_mask.sum())
        if target_mask.any() and "elapsed_since_run_start_seconds" in expr.columns:
            candidates = expr[target_mask].copy()
            candidates["elapsed_since_run_start_seconds"] = pd.to_numeric(
                candidates["elapsed_since_run_start_seconds"], errors="coerce"
            )
            candidates = candidates[candidates["elapsed_since_run_start_seconds"].notna()]
            if not candidates.empty:
                candidates = candidates.sort_values(
                    ["elapsed_since_run_start_seconds", "_original_order"],
                    kind="mergesort",
                )
                target_row = candidates.iloc[0]
                row_order_target = expr[target_mask].sort_values("_original_order", kind="mergesort").iloc[0]
                row_order_differs = row_order_target.get("_original_order") != target_row.get("_original_order")
                result["row_order_ttt_warning"] = bool(row_order_differs)
                elapsed = safe_float(target_row.get("elapsed_since_run_start_seconds"))
                invalid = safe_float(run.get("wall_time_seconds")) and elapsed > safe_float(run.get("wall_time_seconds"))
                result.update(
                    {
                        "reached_target": True,
                        "time_to_target_seconds": elapsed,
                        "episode_to_target": safe_float(target_row.get("episode")),
                        "step_to_target": safe_float(target_row.get("step")),
                        "rank_to_target": safe_float(target_row.get("rank")),
                        "expression_to_target": safe_int(target_row.get("_original_order"), 0) + 1,
                        "target_expression": target_row.get("expression", ""),
                        "loss_at_target": safe_float(target_row.get("_loss_numeric")),
                        "time_to_target_source": report["selected_timestamp_source"],
                        "earliest_target_timestamp": str(target_row.get("_absolute_timestamp", elapsed)),
                        "earliest_target_loss": safe_float(target_row.get("_loss_numeric")),
                        "earliest_target_expression": target_row.get("expression", ""),
                        "first_target_time": str(target_row.get("_absolute_timestamp", "")),
                        "ttt_invalid": bool(invalid),
                        "ttt_status": "reached",
                    }
                )
                return result

    if safe_float(run.get("best_loss")) <= target_loss:
        elapsed = safe_float(run.get("time_to_best"))
        if not pd.isna(elapsed):
            invalid = safe_float(run.get("wall_time_seconds")) and elapsed > safe_float(run.get("wall_time_seconds"))
            result.update(
                {
                    "reached_target": True,
                    "time_to_target_seconds": elapsed,
                    "episode_to_target": safe_float(run.get("episode_to_best")),
                    "target_expression": run.get("best_expression", ""),
                    "target_solution": run.get("best_solution", ""),
                    "loss_at_target": safe_float(run.get("best_loss")),
                    "time_to_target_source": "summary_time_to_best_approx",
                    "time_to_target_exact": False,
                    "earliest_target_timestamp": elapsed,
                    "earliest_target_loss": safe_float(run.get("best_loss")),
                    "earliest_target_expression": run.get("best_expression", ""),
                    "ttt_status": "summary_fallback",
                    "ttt_invalid": bool(invalid),
                }
            )
    return result


def ttt_reference_mpi(case, group):
    valid = group[group["reached_target"] & group["time_to_target_exact"] & ~group["ttt_invalid"]]
    if valid.empty:
        return None
    available = set(valid["mpi_size"])
    if case == "Case3" and 1 in available:
        return 1
    if case == "Case6" and 3 in available:
        return 3
    return int(valid["mpi_size"].min())


@st.cache_data(show_spinner=True)
def time_to_target_table(df, target_loss):
    perf = df[df["label"].str.startswith("PaperScale", na=False)].copy()
    if perf.empty:
        return perf
    perf = perf.sort_values(["case", "mpi_size"]).copy()
    perf["workers"] = perf["num_workers"].where(perf["num_workers"] > 0, perf["mpi_size"] - perf["num_solvers"] - 1)
    perf["workers"] = perf["workers"].clip(lower=1)
    perf["solvers"] = perf["num_solvers"]
    perf["generated_expr_per_sec"] = perf["total_generated_expressions"] / perf["wall_time_seconds"]
    perf["actual_solves_per_sec"] = perf["total_actual_solves"] / perf["wall_time_seconds"]
    solvers_nonzero = perf["solvers"].mask(perf["solvers"].eq(0))
    actual_solves_nonzero = perf["total_actual_solves"].mask(perf["total_actual_solves"].eq(0))
    perf["worker_solver_ratio"] = perf["workers"] / solvers_nonzero
    perf["queue_pressure_index"] = perf["total_generated_expressions"] / actual_solves_nonzero
    perf["avg_solver_load"] = perf["total_generated_expressions"] / solvers_nonzero
    perf["assignments_per_solver"] = perf["total_generated_expressions"] / solvers_nonzero
    perf["avg_actual_solves_per_solver"] = perf["total_actual_solves"] / solvers_nonzero
    perf["average_cache_hit_ratio"] = perf["cache_hit_ratio"]
    ttt_rows = []
    for _, run in perf.iterrows():
        item = time_to_target_for_run(run, target_loss)
        ttt_rows.append(item)
    ttt = pd.DataFrame(ttt_rows)
    perf = drop_duplicate_columns(pd.concat([perf.reset_index(drop=True), ttt.reset_index(drop=True)], axis=1))
    perf["target_loss"] = target_loss
    perf["final_wall_time_seconds"] = perf["wall_time_seconds"]
    perf["generated_expressions"] = perf["total_generated_expressions"]
    perf["actual_solves"] = perf["total_actual_solves"]
    perf["generated_expr_per_sec"] = perf["generated_expressions"] / perf["final_wall_time_seconds"]
    perf["actual_solves_per_sec"] = perf["actual_solves"] / perf["final_wall_time_seconds"]
    perf["Discovery Speedup"] = pd.NA
    perf["Discovery Efficiency"] = pd.NA
    perf["Reference MPI Size"] = pd.NA

    for case, group in perf.groupby("case"):
        ref_mpi = ttt_reference_mpi(case, group)
        if ref_mpi is None:
            continue
        ref = group[
            (group["mpi_size"] == ref_mpi)
            & (group["reached_target"])
            & (group["time_to_target_exact"])
            & (~group["ttt_invalid"])
        ]
        ref_ttt = safe_float(ref["time_to_target_seconds"].iloc[0]) if not ref.empty else math.nan
        case_mask = perf["case"].eq(case)
        perf.loc[case_mask, "Reference MPI Size"] = ref_mpi
        if pd.isna(ref_ttt) or ref_ttt <= 0:
            continue
        reached_mask = (
            case_mask
            & perf["reached_target"]
            & perf["time_to_target_exact"]
            & (~perf["ttt_invalid"])
            & perf["time_to_target_seconds"].notna()
        )
        perf.loc[reached_mask, "Discovery Speedup"] = ref_ttt / perf.loc[reached_mask, "time_to_target_seconds"]
        perf.loc[reached_mask, "Discovery Efficiency"] = (
            perf.loc[reached_mask, "Discovery Speedup"] / (perf.loc[reached_mask, "mpi_size"] / ref_mpi)
        )

    return perf[
        [
            "case",
            "run_dir",
            "run_id",
            "label",
            "seed",
            "mpi_size",
            "workers",
            "solvers",
            "target_loss",
            "reached_target",
            "time_to_target_seconds",
            "time_to_target_source",
            "selected_timestamp_source",
            "time_to_target_exact",
            "ttt_invalid",
            "row_order_ttt_warning",
            "episode_to_target",
            "step_to_target",
            "rank_to_target",
            "expression_to_target",
            "target_expression",
            "target_solution",
            "loss_at_target",
            "expression_rows",
            "finite_loss_rows",
            "rows_reaching_target",
            "run_start_time",
            "run_start_source",
            "first_target_time",
            "earliest_target_timestamp",
            "earliest_target_loss",
            "earliest_target_expression",
            "final_wall_time_seconds",
            "generated_expressions",
            "generated_expr_per_sec",
            "actual_solves",
            "actual_solves_per_sec",
            "best_loss",
            "Discovery Speedup",
            "Discovery Efficiency",
            "Reference MPI Size",
            "worker_solver_ratio",
            "queue_pressure_index",
            "avg_solver_load",
            "assignments_per_solver",
            "avg_actual_solves_per_solver",
            "average_cache_hit_ratio",
        ]
    ].rename(
        columns={
            "mpi_size": "MPI Size",
            "workers": "Workers",
            "solvers": "Solvers",
            "target_loss": "Target Loss",
            "reached_target": "Reached Target",
            "time_to_target_seconds": "Time-to-Target (s)",
            "time_to_target_source": "Time-to-Target Source",
            "selected_timestamp_source": "Selected Timestamp Source",
            "time_to_target_exact": "TTT Exact?",
            "ttt_invalid": "TTT Invalid?",
            "row_order_ttt_warning": "Row Order TTT Warning",
            "episode_to_target": "Episode-to-Target",
            "step_to_target": "Step-to-Target",
            "rank_to_target": "Rank-to-Target",
            "expression_to_target": "Expression-to-Target",
            "target_expression": "Target Expression",
            "target_solution": "Target Solution",
            "loss_at_target": "Loss at Target",
            "expression_rows": "Expression Rows",
            "finite_loss_rows": "Finite-Loss Rows",
            "rows_reaching_target": "Rows Reaching Target",
            "run_start_time": "Run Start Time",
            "run_start_source": "Run Start Source",
            "first_target_time": "First Target Time",
            "earliest_target_timestamp": "Earliest Target Timestamp",
            "earliest_target_loss": "Earliest Target Loss",
            "earliest_target_expression": "Earliest Target Expression",
            "final_wall_time_seconds": "Final Wall Time (s)",
            "generated_expressions": "Generated Expressions",
            "generated_expr_per_sec": "Generated Expressions / sec",
            "actual_solves": "Actual Solves",
            "actual_solves_per_sec": "Actual Solves / sec",
            "best_loss": "Best Loss",
            "worker_solver_ratio": "Worker/Solver Ratio",
            "queue_pressure_index": "Queue Pressure Index",
            "avg_solver_load": "Average Solver Load",
            "assignments_per_solver": "Assignments per Solver",
            "avg_actual_solves_per_solver": "Average Actual Solves per Solver",
            "average_cache_hit_ratio": "Average Cache Hit Ratio",
        }
    )


def time_to_target_seed_summary_table(df, target_loss):
    table = time_to_target_table(df, target_loss)
    if table.empty:
        return table

    raw = table.copy()
    numeric_cols = [
        "MPI Size",
        "Workers",
        "Solvers",
        "Time-to-Target (s)",
        "Final Wall Time (s)",
        "Best Loss",
        "Generated Expressions",
        "Generated Expressions / sec",
        "Actual Solves",
        "Actual Solves / sec",
        "Average Cache Hit Ratio",
        "Episode-to-Target",
    ]
    for col in numeric_cols:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw["Reached Target"] = raw["Reached Target"].apply(is_true)
    raw["TTT Exact?"] = raw["TTT Exact?"].apply(is_true)
    raw["TTT Invalid?"] = raw["TTT Invalid?"].apply(is_true)
    exact_reached = raw["Reached Target"] & raw["TTT Exact?"] & (~raw["TTT Invalid?"]) & raw["Time-to-Target (s)"].notna()
    raw["Valid TTT for Summary"] = exact_reached

    rows = []
    for (case, mpi_size), group in raw.groupby(["case", "MPI Size"], dropna=False):
        valid = group[group["Valid TTT for Summary"]]
        seeds = group["seed"].dropna().astype(str).nunique()
        if seeds == 0:
            seeds = len(group)
        reached_seeds = valid["seed"].dropna().astype(str).nunique()
        if reached_seeds == 0 and not valid.empty:
            reached_seeds = len(valid)
        ttt_q1, ttt_median, ttt_q3 = iqr_bounds(valid["Time-to-Target (s)"])
        ep_q1, ep_median, ep_q3 = iqr_bounds(valid["Episode-to-Target"])
        gen_q1, gen_median, gen_q3 = iqr_bounds(group["Generated Expressions / sec"])
        solve_q1, solve_median, solve_q3 = iqr_bounds(group["Actual Solves / sec"])
        cache_q1, cache_median, cache_q3 = iqr_bounds(group["Average Cache Hit Ratio"])
        wall_mean = group["Final Wall Time (s)"].mean()
        wall_std = group["Final Wall Time (s)"].std(ddof=1)
        loss_mean = group["Best Loss"].mean()
        loss_std = group["Best Loss"].std(ddof=1)
        row = {
            "case": case,
            "MPI Size": mpi_size,
            "Workers": int(round(group["Workers"].median())) if group["Workers"].notna().any() else pd.NA,
            "Solvers": int(round(group["Solvers"].median())) if group["Solvers"].notna().any() else pd.NA,
            "Seeds": seeds,
            "Reached Seeds": reached_seeds,
            "Success": f"{reached_seeds}/{seeds}" if seeds else "0/0",
            "Reached Rate": reached_seeds / seeds if seeds else math.nan,
            "All Seeds Reached": bool(seeds and reached_seeds == seeds),
            "Workers Mean": group["Workers"].mean(),
            "Solvers Mean": group["Solvers"].mean(),
            "Target Loss": group["Target Loss"].iloc[0],
            "TTT Mean (s)": valid["Time-to-Target (s)"].mean(),
            "TTT Std (s)": valid["Time-to-Target (s)"].std(ddof=1),
            "TTT Median (s)": ttt_median,
            "TTT Q1 (s)": ttt_q1,
            "TTT Q3 (s)": ttt_q3,
            "TTT Range or IQR": format_range_or_iqr(valid["Time-to-Target (s)"]),
            "Median Target Episode": ep_median,
            "Target Episode Q1": ep_q1,
            "Target Episode Q3": ep_q3,
            "Target Episode Range or IQR": format_range_or_iqr(valid["Episode-to-Target"]),
            "Final Wall Mean (s)": wall_mean,
            "Final Wall Std (s)": wall_std,
            "Final Wall Time Mean +/- Std": format_mean_std(wall_mean, wall_std),
            "Best Loss Mean": loss_mean,
            "Best Loss Std": loss_std,
            "Final Best Loss Mean +/- Std": format_mean_std(loss_mean, loss_std),
            "Generated Expressions Mean": group["Generated Expressions"].mean(),
            "Generated Expr/sec Mean": group["Generated Expressions / sec"].mean(),
            "Generated Expr/sec Median": gen_median,
            "Generated Expr/sec Q1": gen_q1,
            "Generated Expr/sec Q3": gen_q3,
            "Actual Solves Mean": group["Actual Solves"].mean(),
            "Actual Solves/sec Mean": group["Actual Solves / sec"].mean(),
            "Actual Solves/sec Median": solve_median,
            "Actual Solves/sec Q1": solve_q1,
            "Actual Solves/sec Q3": solve_q3,
            "Average Cache Hit Ratio Mean": group["Average Cache Hit Ratio"].mean(),
            "Cache Hit Ratio Median": cache_median,
            "Cache Hit Ratio Q1": cache_q1,
            "Cache Hit Ratio Q3": cache_q3,
            "Run IDs": ";".join(group["run_id"].astype(str).tolist()),
        }
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    summary["Reference MPI Size"] = pd.NA
    summary["Discovery Speedup Mean"] = pd.NA
    summary["Discovery Efficiency Mean"] = pd.NA
    for case, group in summary.groupby("case"):
        valid = group[group["TTT Mean (s)"].notna()].sort_values("MPI Size")
        if valid.empty:
            continue
        preferred = 1 if case == "Case3" and (valid["MPI Size"] == 1).any() else None
        if preferred is None and case == "Case6" and (valid["MPI Size"] == 3).any():
            preferred = 3
        ref_mpi = preferred if preferred is not None else valid["MPI Size"].iloc[0]
        ref_ttt = safe_float(valid[valid["MPI Size"].eq(ref_mpi)]["TTT Mean (s)"].iloc[0])
        case_mask = summary["case"].eq(case)
        summary.loc[case_mask, "Reference MPI Size"] = ref_mpi
        if pd.isna(ref_ttt) or ref_ttt <= 0:
            continue
        valid_mask = case_mask & summary["TTT Mean (s)"].notna()
        summary.loc[valid_mask, "Discovery Speedup Mean"] = ref_ttt / summary.loc[valid_mask, "TTT Mean (s)"]
        summary.loc[valid_mask, "Discovery Efficiency Mean"] = (
            summary.loc[valid_mask, "Discovery Speedup Mean"] / (summary.loc[valid_mask, "MPI Size"] / ref_mpi)
        )

    return summary.sort_values(["case", "MPI Size"]).reset_index(drop=True)


def time_to_target_paper_table(df, target_loss):
    table = time_to_target_seed_summary_table(df, target_loss)
    if table.empty:
        return table
    return time_to_target_public_summary_table(table).rename(columns={"case": "Case"})


def time_to_target_public_summary_table(summary):
    if summary.empty:
        return summary
    public = summary[
        [
            "case",
            "MPI Size",
            "Workers",
            "Solvers",
            "Seeds",
            "Success",
            "TTT Median (s)",
            "TTT Range or IQR",
            "Median Target Episode",
            "Generated Expr/sec Median",
            "Actual Solves/sec Median",
            "Cache Hit Ratio Median",
            "Final Best Loss Mean +/- Std",
            "Final Wall Time Mean +/- Std",
        ]
    ].copy()
    return public.rename(
        columns={
            "case": "Case",
            "TTT Median (s)": "Median TTT",
            "Generated Expr/sec Median": "Generated Expr/s",
            "Actual Solves/sec Median": "Actual Solves/s",
            "Cache Hit Ratio Median": "Cache Hit Ratio",
            "Final Best Loss Mean +/- Std": "Final Best Loss Mean +/- Std",
            "Final Wall Time Mean +/- Std": "Final Wall Time Mean +/- Std",
        }
    )


def time_to_target_validation_table(table):
    if table.empty:
        return table
    validation = table[
        [
            "run_dir",
            "case",
            "MPI Size",
            "Target Loss",
            "Time-to-Target Source",
            "Run Start Time",
            "First Target Time",
            "Time-to-Target (s)",
            "Rank-to-Target",
            "Episode-to-Target",
            "Step-to-Target",
            "Loss at Target",
            "Target Expression",
            "Target Solution",
            "TTT Exact?",
            "TTT Invalid?",
        ]
    ].rename(
        columns={
            "run_dir": "run_dir",
            "case": "case",
            "MPI Size": "mpi_size",
            "Target Loss": "target_loss",
            "Time-to-Target Source": "source_used",
            "Run Start Time": "run_start_time",
            "First Target Time": "first_target_time",
            "Time-to-Target (s)": "time_to_target_seconds",
            "Rank-to-Target": "rank",
            "Episode-to-Target": "episode",
            "Step-to-Target": "step",
            "Loss at Target": "loss",
            "Target Expression": "expression",
            "Target Solution": "solution",
            "TTT Exact?": "exact",
            "TTT Invalid?": "invalid",
        }
    )
    validation["ttt_nonnegative"] = validation["time_to_target_seconds"].apply(
        lambda value: pd.isna(value) or safe_float(value) >= 0
    )
    validation["ttt_le_final_wall_time"] = table.apply(
        lambda row: pd.isna(row["Time-to-Target (s)"])
        or pd.isna(row["Final Wall Time (s)"])
        or safe_float(row["Time-to-Target (s)"]) <= safe_float(row["Final Wall Time (s)"]),
        axis=1,
    ).values
    validation["loss_le_target"] = validation.apply(
        lambda row: pd.isna(row["loss"]) or safe_float(row["loss"]) <= safe_float(row["target_loss"]),
        axis=1,
    )
    validation["earliest_target_verified"] = validation["source_used"].eq("ddqn_legacy_timestamp_exact") | validation[
        "source_used"
    ].isin(["target_not_reached", "summary_time_to_best_approx", "unavailable"])
    return validation


def table_for_display(table):
    if table.empty:
        return table
    out = drop_duplicate_columns(table)
    for col in [
        "Time-to-Target (s)",
        "TTT Mean (s)",
        "TTT Std (s)",
        "TTT Median (s)",
        "Discovery Speedup",
        "Discovery Efficiency",
        "Discovery Speedup Mean",
        "Discovery Efficiency Mean",
        "Reached Rate",
        "Episode-to-Target",
        "time_to_target_seconds",
        "episode",
    ]:
        if col in out.columns:
            def format_target_value(row):
                value = row[col]
                reached = bool(row.get("Reached Target", True))
                if "source_used" in row and row.get("source_used") == "target_not_reached":
                    reached = False
                if not reached:
                    return "not reached"
                if pd.isna(value):
                    return "unavailable"
                try:
                    return f"{float(value):.6g}"
                except Exception:
                    return str(value)

            out[col] = out.apply(
                format_target_value,
                axis=1,
            )
    return out


def time_to_target_interpretation(table):
    messages = []
    if table.empty:
        return messages
    constant_solvers = table.groupby("case")["Solvers"].nunique().le(1).all()
    varying_mpi = table.groupby("case")["MPI Size"].nunique().gt(1).any()
    if constant_solvers and varying_mpi:
        messages.append(
            "The solver pool is fixed; therefore, this experiment evaluates discovery-time behavior under increasing worker pressure rather than classical strong scaling."
        )
    for case, group in table.groupby("case"):
        group = group.sort_values("MPI Size")
        reached = group[group["Reached Target"] & group["Time-to-Target (s)"].notna()]
        if len(reached) < 2:
            continue
        if reached["Time-to-Target (s)"].iloc[-1] < reached["Time-to-Target (s)"].iloc[0]:
            messages.append("Increasing parallelism reduces the discovery time to the target threshold.")
            break
    for case, group in table.groupby("case"):
        group = group.sort_values("MPI Size")
        reached = group[group["Reached Target"] & group["Time-to-Target (s)"].notna()]
        if len(reached) < 2:
            continue
        wall_increases = reached["Final Wall Time (s)"].iloc[-1] > reached["Final Wall Time (s)"].iloc[0]
        ttt_decreases = reached["Time-to-Target (s)"].iloc[-1] < reached["Time-to-Target (s)"].iloc[0]
        if wall_increases and ttt_decreases:
            messages.append(
                "Although the fixed-budget execution becomes longer, the first acceptable solution is discovered earlier, which is the relevant metric for symbolic discovery."
            )
            break
    for case, group in table.groupby("case"):
        group = group.sort_values("MPI Size")
        reached = group[group["Reached Target"] & group["Time-to-Target (s)"].notna()]
        if len(reached) < 2:
            messages.append("The fixed solver pool may be limiting discovery-time scalability.")
            break
        improvement = reached["Time-to-Target (s)"].iloc[-1] < reached["Time-to-Target (s)"].iloc[0]
        if not improvement:
            messages.append("The fixed solver pool may be limiting discovery-time scalability.")
            break
    return list(dict.fromkeys(messages))


def time_to_target_interpretation_markdown(table, target_loss):
    if table.empty:
        return "# Time-to-Target Scalability Interpretation\n\nNo PaperScale runs matched the current filters.\n"
    refs = table.groupby("case")["Reference MPI Size"].first().to_dict()
    seed_counts = table.groupby(["case", "MPI Size"])["seed"].nunique().reset_index(name="seeds")
    seed_count_text = ", ".join(
        f"{row['case']} mpi={row['MPI Size']}: n={row['seeds']}" for _, row in seed_counts.iterrows()
    )
    not_reached = table[~table["Reached Target"]][["case", "MPI Size"]]
    not_reached_text = "None"
    if not not_reached.empty:
        not_reached_text = ", ".join(
            f"{row['case']} mpi={row['MPI Size']}" for _, row in not_reached.iterrows()
        )
    messages = time_to_target_interpretation(table)
    lines = [
        "# Time-to-Target Scalability Interpretation",
        "",
        f"- Target threshold used: `best/loss <= {target_loss:g}`.",
        f"- Reference MPI size by case: `{refs}`.",
        f"- Scalability is aggregated across seeds by `(case, MPI size)`: {seed_count_text}.",
        "- Discovery speedup is computed as `TTT(reference) / TTT(p)`.",
        "- Discovery efficiency is computed as `Discovery speedup / (p / p_ref)`.",
        "- Runs that do not reach the target are marked as `not reached`; discovery speedup and efficiency are not computed for them.",
        "- Exact TTT is computed first from timestamped `DDQN_Results_<rank>.txt` discovery logs.",
        "- If DDQN discovery timestamps are unavailable, the dashboard uses exact `expression_log.csv` timestamps when present, then `summary.csv:time_to_best` only as a last-resort approximation.",
        "- TTT is more appropriate than final wall time because this RL symbolic discovery system is useful when it first discovers an acceptable symbolic solution, while final wall time reflects completion of a fixed episode budget.",
        f"- Non-reaching runs: {not_reached_text}.",
        "",
        "## Automatic Interpretation",
    ]
    lines.extend([f"- {message}" for message in messages] or ["- No automatic interpretation was triggered."])
    return "\n".join(lines) + "\n"


def ttt_latex_caption(target_loss, table):
    approximate_used = bool((table["Reached Target"] & ~table["TTT Exact?"]).any()) if not table.empty else False
    caption = (
        f"Multi-seed discovery-time scalability for target loss {target_loss:g}. "
        "Rows aggregate repeated seeds by case and MPI size; time-to-target and target episode statistics are computed only over successful seeds, "
        "while the success column reports all seeds including non-reaching runs. Final wall time is reported only as a diagnostic fixed-budget metric."
    )
    if approximate_used:
        caption += (
            " Time-to-target values marked with * are approximated from summary-level time-to-best information because exact DDQN or expression-level timestamps were not available."
        )
    return caption


def scale_summary_case_label(summary):
    out = summary.copy()
    out["case_label"] = out["case"].astype(str)
    return out


def scale_raw_case_label(table):
    out = table.copy()
    out["case_label"] = out["case"].astype(str)
    return out


def target_success_rate_figure(raw):
    data = add_mpi_label(scale_raw_case_label(raw))
    if data.empty:
        return go.Figure()
    success_mask = (
        data["Reached Target"].apply(is_true)
        & data["Time-to-Target (s)"].notna()
        & ~data.get("TTT Invalid?", pd.Series(False, index=data.index)).apply(is_true)
    )
    rows = []
    for (case, mpi_size), group in data.groupby(["case_label", "MPI Size"], dropna=False):
        if "seed" in group and group["seed"].notna().any():
            total = group["seed"].astype(str).nunique()
            reached = group[success_mask.loc[group.index]]["seed"].astype(str).nunique()
        else:
            total = len(group)
            reached = int(success_mask.loc[group.index].sum())
        not_reached = total - reached
        assert reached + not_reached == total
        rows.append(
            {
                "case_label": case,
                "MPI Size": mpi_size,
                "MPI Label": str(int(mpi_size)) if not pd.isna(mpi_size) else "",
                "Reached Rate": reached / total if total else math.nan,
                "Success": f"{reached}/{total}" if total else "0/0",
            }
        )
    data = pd.DataFrame(rows)
    fig = px.bar(
        data,
        x="MPI Label",
        y="Reached Rate",
        color="case_label",
        text="Success",
        barmode="group",
        title="Target Success Rate vs MPI Size",
        category_orders={"MPI Label": PAPER_SCALE_MPI_ORDER},
        labels={"Reached Rate": "Target Success Rate", "MPI Label": "MPI Size", "case_label": "Case"},
        template=PLOT_TEMPLATE,
    )
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    fig.update_xaxes(categoryorder="array", categoryarray=PAPER_SCALE_MPI_ORDER)
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=should_show_case_legend(data))
    return fig


def add_mpi_label(df):
    out = df.copy()
    out["MPI Label"] = pd.to_numeric(out["MPI Size"], errors="coerce").astype("Int64").astype(str)
    return out[out["MPI Label"].isin(PAPER_SCALE_MPI_ORDER)]


def should_show_case_legend(data):
    return data["case"].dropna().astype(str).nunique() > 1 if "case" in data else True


def seed_ttt_figure(raw, summary, target_loss):
    raw_all = add_mpi_label(scale_raw_case_label(raw))
    success_mask = (
        raw_all["Reached Target"].apply(is_true)
        & raw_all["Time-to-Target (s)"].notna()
        & ~raw_all.get("TTT Invalid?", pd.Series(False, index=raw_all.index)).apply(is_true)
    )
    raw_data = raw_all[success_mask].copy()
    show_legend = should_show_case_legend(raw_all)
    ttt_stats = []
    for (case, mpi_size), group in raw_all.groupby(["case_label", "MPI Size"], dropna=False):
        if "seed" in group and group["seed"].notna().any():
            total_seed_count = group["seed"].astype(str).nunique()
            successful_count = group[success_mask.loc[group.index]]["seed"].astype(str).nunique()
        else:
            total_seed_count = len(group)
            successful_count = int(success_mask.loc[group.index].sum())
        not_reached_count = total_seed_count - successful_count
        assert successful_count + not_reached_count == total_seed_count
        successful_values = pd.to_numeric(group.loc[success_mask.loc[group.index], "Time-to-Target (s)"], errors="coerce").dropna()
        q1, median, q3 = iqr_bounds(successful_values)
        ttt_stats.append(
            {
                "case_label": case,
                "MPI Size": mpi_size,
                "MPI Label": str(int(mpi_size)) if not pd.isna(mpi_size) else "",
                "successful": successful_count,
                "not_reached": not_reached_count,
                "total": total_seed_count,
                "median": median,
                "q1": q1,
                "q3": q3,
            }
        )
    stats = pd.DataFrame(ttt_stats)
    fig = px.strip(
        raw_data,
        x="MPI Label",
        y="Time-to-Target (s)",
        color="case_label",
        hover_data={
            "run_id": True,
            "seed": True,
            "Final Wall Time (s)": ":.3f",
            "Time-to-Target (s)": ":.3f",
            "case_label": False,
        },
        category_orders={"MPI Label": PAPER_SCALE_MPI_ORDER},
        title="Seed-Level Time to Target",
        labels={"Time-to-Target (s)": "Time to target (s)", "MPI Label": "MPI Size", "case_label": "Case"},
        template=PLOT_TEMPLATE,
    )
    fig.update_traces(
        jitter=0.38,
        marker=dict(size=7, opacity=0.68, line=dict(width=0.6, color="rgba(31,41,55,0.35)")),
        selector=dict(type="box"),
    )
    for case, group in stats.groupby("case_label"):
        visible = group[group["median"].notna()].sort_values("MPI Size")
        if visible.empty:
            continue
        upper = (visible["q3"] - visible["median"]).where(visible["successful"] >= 3)
        lower = (visible["median"] - visible["q1"]).where(visible["successful"] >= 3)
        fig.add_trace(
            go.Scatter(
                x=visible["MPI Label"],
                y=visible["median"],
                mode="markers",
                name=f"{case} median",
                marker=dict(size=13, symbol="diamond", line=dict(width=1.6, color="#111827")),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=upper,
                    arrayminus=lower,
                    visible=True,
                    thickness=1.4,
                    width=5,
                ),
                showlegend=show_legend,
            )
        )
    fig.update_xaxes(categoryorder="array", categoryarray=PAPER_SCALE_MPI_ORDER)
    fig.update_layout(showlegend=show_legend, boxmode="group")
    return fig


def throughput_figure(raw, summary, spread_mode="IQR"):
    raw_data = add_mpi_label(scale_raw_case_label(raw))
    raw_data = raw_data[raw_data["Generated Expressions / sec"].notna()].copy()
    show_legend = should_show_case_legend(raw_data)
    stats_rows = []
    for (case, mpi_size), group in raw_data.groupby(["case_label", "MPI Size"], dropna=False):
        values = pd.to_numeric(group["Generated Expressions / sec"], errors="coerce").dropna()
        if values.empty:
            continue
        q1, median, q3 = iqr_bounds(values)
        low, high = min_max_bounds(values)
        stats_rows.append(
            {
                "case_label": case,
                "MPI Size": mpi_size,
                "MPI Label": str(int(mpi_size)) if not pd.isna(mpi_size) else "",
                "median": median,
                "q1": q1,
                "q3": q3,
                "min": low,
                "max": high,
            }
        )
    stats = pd.DataFrame(stats_rows)
    fig = px.strip(
        raw_data,
        x="MPI Label",
        y="Generated Expressions / sec",
        color="case_label",
        hover_data={
            "run_id": True,
            "seed": True,
            "Final Wall Time (s)": ":.3f",
            "Generated Expressions": ":.0f",
            "Generated Expressions / sec": ":.3f",
            "case_label": False,
        },
        category_orders={"MPI Label": PAPER_SCALE_MPI_ORDER},
        title="Symbolic-Generation Throughput",
        labels={
            "Generated Expressions / sec": "Generated expressions/s",
            "MPI Label": "MPI Size",
            "case_label": "Case",
        },
        template=PLOT_TEMPLATE,
    )
    fig.update_traces(
        jitter=0.38,
        marker=dict(size=7, opacity=0.68, line=dict(width=0.6, color="rgba(31,41,55,0.35)")),
        selector=dict(type="box"),
    )
    for case, group in stats.groupby("case_label"):
        visible = group[group["median"].notna()].sort_values("MPI Size")
        if visible.empty:
            continue
        if spread_mode == "Min-Max":
            upper = visible["max"] - visible["median"]
            lower = visible["median"] - visible["min"]
        else:
            upper = visible["q3"] - visible["median"]
            lower = visible["median"] - visible["q1"]
        fig.add_trace(
            go.Scatter(
                x=visible["MPI Label"],
                y=visible["median"],
                mode="lines+markers",
                name=f"{case} median",
                line=dict(width=1.1, color="rgba(75,85,99,0.45)"),
                marker=dict(size=12, symbol="diamond", line=dict(width=1.5, color="#111827")),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=upper.clip(lower=0),
                    arrayminus=lower.clip(lower=0),
                    visible=True,
                    thickness=1.3,
                    width=5,
                ),
                showlegend=show_legend,
            )
        )
    fig.update_xaxes(categoryorder="array", categoryarray=PAPER_SCALE_MPI_ORDER)
    fig.update_layout(showlegend=show_legend, boxmode="group")
    return fig


def seed_metric_figure(
    raw,
    summary,
    raw_metric,
    median_metric,
    q1_metric,
    q3_metric,
    title,
    y_title,
    success_only=False,
    log_y=False,
    annotate_not_reached=False,
):
    raw_data = scale_raw_case_label(raw)
    if success_only:
        success_mask = raw_data["Reached Target"].apply(is_true) & raw_data[raw_metric].notna()
        raw_data = raw_data[success_mask]
    else:
        raw_data = raw_data[raw_data[raw_metric].notna()]
    raw_data = add_mpi_label(raw_data)
    show_legend = should_show_case_legend(raw_data)
    stats_rows = []
    for (case, mpi_size), group in raw_data.groupby(["case_label", "MPI Size"], dropna=False):
        values = pd.to_numeric(group[raw_metric], errors="coerce").dropna()
        if values.empty:
            continue
        q1, median, q3 = iqr_bounds(values)
        stats_rows.append(
            {
                "case_label": case,
                "MPI Size": mpi_size,
                "MPI Label": str(int(mpi_size)) if not pd.isna(mpi_size) else "",
                "median": median,
                "q1": q1,
                "q3": q3,
                "count": len(values),
            }
        )
    stats = pd.DataFrame(stats_rows)
    fig = px.strip(
        raw_data,
        x="MPI Label",
        y=raw_metric,
        color="case_label",
        hover_data=["run_id", "seed", "Reached Target"],
        category_orders={"MPI Label": PAPER_SCALE_MPI_ORDER},
        title=title,
        labels={raw_metric: y_title, "MPI Label": "MPI Size", "case_label": "Case"},
        template=PLOT_TEMPLATE,
    )
    fig.update_traces(
        jitter=0.38,
        marker=dict(size=7, opacity=0.68, line=dict(width=0.6, color="rgba(31,41,55,0.35)")),
        selector=dict(type="box"),
    )
    for case, group in stats.groupby("case_label"):
        visible = group[group["median"].notna()].sort_values("MPI Size")
        if visible.empty:
            continue
        lower = visible["median"] - visible["q1"]
        upper = visible["q3"] - visible["median"]
        error_y = None
        if visible["count"].fillna(0).max() >= 3:
            error_y = dict(
                type="data",
                symmetric=False,
                array=upper.clip(lower=0),
                arrayminus=lower.clip(lower=0),
                visible=True,
            )
        fig.add_trace(
            go.Scatter(
                x=visible["MPI Label"],
                y=visible["median"],
                mode="lines+markers",
                name=f"{case} median",
                line=dict(width=1.1, color="rgba(75,85,99,0.45)"),
                marker=dict(size=12, symbol="diamond", line=dict(width=1.5, color="#111827")),
                error_y=error_y,
                showlegend=show_legend,
            )
        )
    if log_y:
        fig.update_yaxes(type="log")
    fig.update_xaxes(categoryorder="array", categoryarray=PAPER_SCALE_MPI_ORDER)
    fig.update_layout(showlegend=show_legend, boxmode="group")
    return fig


def raw_mean_metric_figure(raw, summary, raw_metric, mean_metric, title, y_title, log_y=False):
    raw_data = scale_raw_case_label(raw)
    raw_data = raw_data[raw_data[raw_metric].notna()]
    raw_data = add_mpi_label(raw_data)
    show_legend = should_show_case_legend(raw_data)
    stats_rows = []
    for (case, mpi_size), group in raw_data.groupby(["case_label", "MPI Size"], dropna=False):
        values = pd.to_numeric(group[raw_metric], errors="coerce").dropna()
        if values.empty:
            continue
        stats_rows.append(
            {
                "case_label": case,
                "MPI Size": mpi_size,
                "MPI Label": str(int(mpi_size)) if not pd.isna(mpi_size) else "",
                "mean": values.mean(),
                "std": values.std(ddof=1),
            }
        )
    stats = pd.DataFrame(stats_rows)
    fig = px.strip(
        raw_data,
        x="MPI Label",
        y=raw_metric,
        color="case_label",
        hover_data=["run_id", "seed"],
        category_orders={"MPI Label": PAPER_SCALE_MPI_ORDER},
        title=title,
        labels={raw_metric: y_title, "MPI Label": "MPI Size", "case_label": "Case"},
        template=PLOT_TEMPLATE,
    )
    fig.update_traces(
        jitter=0.38,
        marker=dict(size=7, opacity=0.68, line=dict(width=0.6, color="rgba(31,41,55,0.35)")),
        selector=dict(type="box"),
    )
    for case, group in stats.groupby("case_label"):
        group = group.sort_values("MPI Size")
        if group["mean"].dropna().empty:
            continue
        error_y = None
        if group["std"].notna().any():
            error_y = dict(type="data", array=group["std"], visible=True)
        fig.add_trace(
            go.Scatter(
                x=group["MPI Label"],
                y=group["mean"],
                mode="lines+markers",
                name=f"{case} mean",
                line=dict(width=1.1, color="rgba(75,85,99,0.45)"),
                marker=dict(size=12, symbol="diamond", line=dict(width=1.5, color="#111827")),
                error_y=error_y,
                showlegend=show_legend,
            )
        )
    if log_y:
        fig.update_yaxes(type="log")
    fig.update_xaxes(categoryorder="array", categoryarray=PAPER_SCALE_MPI_ORDER)
    fig.update_layout(showlegend=show_legend, boxmode="group")
    return fig


def write_paper_results_outputs(table, target_loss, df):
    output_dir = APP_DIR / "paper_results"
    output_dir.mkdir(exist_ok=True)
    old_scalability = output_dir / "table_3_scalability.tex"
    diagnostic_walltime = output_dir / "diagnostic_walltime_table.tex"
    if old_scalability.exists() and not diagnostic_walltime.exists():
        old_scalability.rename(diagnostic_walltime)
    validation = time_to_target_validation_table(table)
    summary = time_to_target_seed_summary_table(df, target_loss)
    public_summary = time_to_target_public_summary_table(summary) if not summary.empty else summary
    paper = table_for_display(time_to_target_paper_table(df, target_loss))
    validation.to_csv(output_dir / "time_to_target_validation.csv", index=False)
    public_summary.to_csv(output_dir / "time_to_target_scalability_summary.csv", index=False)
    summary.to_csv(output_dir / "time_to_target_scalability_summary_detailed.csv", index=False)
    (output_dir / "table_3_time_to_target_scalability.tex").write_bytes(
        to_latex_bytes(
            paper,
            caption=ttt_latex_caption(target_loss, table),
            label="tab:time_to_target_scalability",
        )
    )
    note = time_to_target_interpretation_markdown(table, target_loss)
    (output_dir / "time_to_target_interpretation.md").write_text(note, encoding="utf-8")
    (output_dir / "scalability_interpretation.md").write_text(note, encoding="utf-8")


def paired_comparison(df, on_label, off_label, metric_columns):
    on = df[df["label"].eq(on_label)].copy()
    off = df[df["label"].eq(off_label)].copy()
    if on.empty and off.empty:
        return pd.DataFrame()
    keep = ["case", "seed", "mpi_size"] + metric_columns
    on = on[keep].rename(columns={col: f"{col}_on" for col in metric_columns})
    off = off[keep].rename(columns={col: f"{col}_off" for col in metric_columns})
    merged = pd.merge(on, off, on=["case", "seed", "mpi_size"], how="outer")
    for col in metric_columns:
        if f"{col}_on" in merged and f"{col}_off" in merged:
            merged[f"{col}_delta"] = merged[f"{col}_on"] - merged[f"{col}_off"]
    return merged.sort_values(["case", "seed", "mpi_size"])


def expand_solver_counts(df):
    rows = []
    for _, row in df.iterrows():
        assignments = parse_counter(row.get("solver_assignment_counts"))
        solves = parse_counter(row.get("solver_actual_solve_counts"))
        hits = parse_counter(row.get("solver_cache_hit_counts"))
        solvers = sorted(set(assignments) | set(solves) | set(hits), key=lambda x: int(x) if x.isdigit() else x)
        for solver in solvers:
            actual_solves = solves.get(solver, 0)
            cache_hits = hits.get(solver, 0)
            assignments_count = assignments.get(solver, 0)
            misses = actual_solves
            total_responses = actual_solves + cache_hits
            rows.append(
                {
                    "case": row["case"],
                    "label": row["label"],
                    "seed": row["seed"],
                    "mpi_size": row["mpi_size"],
                    "solver_rank": solver,
                    "assignments": assignments_count,
                    "actual_solves": actual_solves,
                    "cache_hits": cache_hits,
                    "cache_misses": misses,
                    "cache_hit_ratio": cache_hits / total_responses if total_responses else 0,
                    "run_dir": row["run_dir"],
                }
            )
    return pd.DataFrame(rows)


def solver_detail_table(filtered_runs):
    rows = []
    for _, run in filtered_runs.iterrows():
        solver = read_run_csv(run["run_dir"], "solver_log.csv")
        if solver.empty:
            continue
        solver["solver_rank"] = solver["solver_rank"].astype(str)
        solver["from_cache_bool"] = solver["from_cache"].map(is_true)
        solver["solver_solve_time_seconds"] = pd.to_numeric(
            solver.get("solver_solve_time_seconds"), errors="coerce"
        )
        grouped = solver.groupby("solver_rank").agg(
            actual_solves=("from_cache_bool", lambda s: int((~s).sum())),
            cache_hits=("from_cache_bool", lambda s: int(s.sum())),
            avg_solve_time=("solver_solve_time_seconds", "mean"),
            median_solve_time=("solver_solve_time_seconds", "median"),
            responses=("solver_rank", "count"),
        )
        for _, item in grouped.reset_index().iterrows():
            total = item["actual_solves"] + item["cache_hits"]
            rows.append(
                {
                    "case": run["case"],
                    "label": run["label"],
                    "seed": run["seed"],
                    "mpi_size": run["mpi_size"],
                    "solver_rank": item["solver_rank"],
                    "actual_solves": item["actual_solves"],
                    "cache_hits": item["cache_hits"],
                    "cache_misses": item["actual_solves"],
                    "avg_solve_time": item["avg_solve_time"],
                    "median_solve_time": item["median_solve_time"],
                    "cache_hit_ratio": item["cache_hits"] / total if total else 0,
                    "responses": item["responses"],
                }
            )
    return pd.DataFrame(rows)


def root_event_over_time(run):
    root = read_run_csv(run["run_dir"], "root_log_rank0.csv")
    if root.empty:
        return root
    root = root.reset_index().rename(columns={"index": "event_index"})
    root["case"] = run["case"]
    root["label"] = run["label"]
    return root


def expression_progress(run):
    expr = read_run_csv(run["run_dir"], "expression_log.csv")
    if expr.empty:
        return expr
    expr = expr.copy()
    expr["loss"] = pd.to_numeric(expr["loss"], errors="coerce")
    expr["novelty"] = pd.to_numeric(expr["novelty"], errors="coerce").fillna(0)
    expr["global_step"] = range(1, len(expr) + 1)
    expr["unique_so_far"] = (~expr["expression_hash"].duplicated()).cumsum()
    expr["best_loss_so_far"] = expr["loss"].cummin()
    expr["case"] = run["case"]
    expr["label"] = run["label"]
    return expr


def overview_cards(df):
    if df.empty:
        st.info("No runs match the current filters.")
        return
    best_idx = df["best_loss"].idxmin()
    best = df.loc[best_idx]
    values = [
        ("Total experiments", df["label"].nunique()),
        ("Total runs", len(df)),
        ("Total cases", df["case"].nunique()),
        ("Total wall time", f"{df['wall_time_seconds'].sum() / 3600:.2f} h"),
        ("Generated expressions", human_number(df["total_generated_expressions"].sum())),
        ("Unique expressions", human_number(df["total_unique_expressions"].sum())),
        ("Actual solves", human_number(df["total_actual_solves"].sum())),
        ("Avg cache hit ratio", f"{df['cache_hit_ratio'].mean():.3f}"),
        ("Avg novelty ratio", f"{df['novelty_ratio'].mean():.3f}"),
        ("Best loss ever", f"{best['best_loss']:.4g}"),
        ("Best case", best["case"]),
        ("Best expression", str(best["best_expression"])[:80]),
    ]
    cols = st.columns(4)
    for idx, (label, value) in enumerate(values):
        cols[idx % 4].metric(label, value)


def figure_line(df, x, y, color, title, labels=None):
    if df.empty:
        return go.Figure()
    fig = px.line(df, x=x, y=y, color=color, markers=True, title=title, labels=labels, template=PLOT_TEMPLATE)
    fig.update_layout(legend_title_text=color, margin=dict(l=30, r=20, t=55, b=35))
    return fig


def figure_bar(df, x, y, color, title, barmode="group"):
    if df.empty:
        return go.Figure()
    fig = px.bar(df, x=x, y=y, color=color, barmode=barmode, title=title, template=PLOT_TEMPLATE)
    fig.update_layout(margin=dict(l=30, r=20, t=55, b=35))
    return fig


def add_not_reached_markers(fig, table):
    missed = table[~table["Reached Target"]]
    if missed.empty:
        return fig
    fig.add_trace(
        go.Scatter(
            x=missed["MPI Size"],
            y=[0] * len(missed),
            mode="markers",
            marker=dict(symbol="x", size=12, color="crimson"),
            name="not reached",
        )
    )
    return fig


def selected_run_from_table(df, label):
    if df.empty:
        return None
    options = df["run_id"].tolist()
    selected = st.selectbox(label, options, format_func=lambda x: x, key=label)
    return df[df["run_id"].eq(selected)].iloc[0]


runs = discover_runs(str(RESULTS_ROOT))

st.sidebar.title("Paper Results")
st.sidebar.caption("Read-only dashboard generated directly from experiment CSV files.")
dashboard_theme = st.sidebar.radio(
    "Theme",
    ["Light", "Dark"],
    index=0,
    horizontal=True,
    help="Light is recommended for paper-ready figure exports; Dark is useful for screen work.",
)
PLOT_TEMPLATE = "plotly_white" if dashboard_theme == "Light" else "plotly_dark"
apply_dashboard_theme(dashboard_theme)
st.sidebar.caption(f"Figure export theme: `{dashboard_theme}`")

if runs.empty:
    st.error(f"No experiment runs found under {RESULTS_ROOT}")
    st.stop()

all_labels = sorted(runs["label"].dropna().unique())
default_labels = [label for label in all_labels if label in TARGET_LABELS] or all_labels
selected_labels = st.sidebar.multiselect("Experiments", all_labels, default=default_labels)
case_options = sorted(runs["case"].dropna().unique(), key=lambda x: safe_int(str(x).replace("Case", "")))
selected_cases = st.sidebar.multiselect("Cases", case_options, default=case_options)
mpi_options = sorted(runs["mpi_size"].dropna().astype(int).unique())
selected_mpis = st.sidebar.multiselect("MPI sizes", mpi_options, default=mpi_options)
seed_options = sorted(runs["seed"].dropna().astype(str).unique())
selected_seeds = st.sidebar.multiselect("Seeds", seed_options, default=seed_options)
success_threshold = st.sidebar.number_input(
    "Success threshold",
    min_value=0.0,
    value=SUCCESS_THRESHOLD_DEFAULT,
    step=0.01,
    format="%.4f",
)
if "target_loss" not in st.session_state:
    st.session_state["target_loss"] = TARGET_LOSS_DEFAULT
st.sidebar.markdown("Target loss presets")
preset_cols = st.sidebar.columns(4)
for col, preset in zip(preset_cols, TARGET_LOSS_PRESETS):
    if col.button(f"{preset:g}", use_container_width=True):
        st.session_state["target_loss"] = float(preset)
target_loss = st.sidebar.number_input(
    "TARGET_LOSS",
    min_value=0.0,
    value=float(st.session_state["target_loss"]),
    step=0.001,
    format="%.5g",
    help="Loss threshold used to compute Time-to-Target.",
)
st.session_state["target_loss"] = float(target_loss)
filtered = apply_filters(runs, selected_labels, selected_cases, selected_mpis, selected_seeds)

st.sidebar.divider()
st.sidebar.download_button(
    "Export filtered run index",
    to_csv_bytes(filtered),
    file_name="filtered_run_index.csv",
    mime="text/csv",
    use_container_width=True,
)
st.sidebar.download_button(
    "Export all run index",
    to_csv_bytes(runs),
    file_name="all_run_index.csv",
    mime="text/csv",
    use_container_width=True,
)
st.sidebar.caption(f"Discovered {len(runs)} runs across {runs['label'].nunique()} labels.")

st.title("Paper Results Dashboard")
st.markdown(
    "<div class='small-caption'>Publication-oriented analysis for D3SR Fokker-Planck experiments. "
    "All metrics are computed from CSV files without modifying experiment outputs.</div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "1 Results Overview",
        "2 Accuracy",
        "3 Robustness",
        "4 Discovery-Time Scalability",
        "5 Cache Analysis",
        "6 Novelty Analysis",
        "7 Hash Routing",
        "8 Solver Analysis",
        "9 Paper Tables",
        "10 Paper Figures",
        "11 Raw Data Explorer",
    ]
)

with tabs[0]:
    st.subheader("Results Overview")
    overview_cards(filtered)
    st.divider()
    st.dataframe(
        filtered[
            [
                "label",
                "case",
                "seed",
                "mpi_size",
                "best_loss",
                "wall_time_seconds",
                "total_generated_expressions",
                "total_unique_expressions",
                "total_actual_solves",
                "cache_hit_ratio",
                "novelty_ratio",
                "run_dir",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with tabs[1]:
    st.subheader("Accuracy")
    table = best_per_case(filtered, label_filter=["PaperAccuracy"] if "PaperAccuracy" in filtered["label"].values else None)
    if table.empty:
        st.info("No accuracy runs found with the current filters.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        download_table_buttons(table, "accuracy_table")
        fig = px.bar(table, x="case", y="best_loss", text="best_loss", title="Best Loss by Case", template=PLOT_TEMPLATE)
        fig.update_traces(texttemplate="%{text:.2e}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True, key="accuracy_best_loss_chart", theme=None)

with tabs[2]:
    st.subheader("Robustness")
    table = robustness_table(filtered, success_threshold)
    if table.empty:
        st.info("No PaperSeeds runs found with the current filters.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        download_table_buttons(table, "robustness_table")
        seeds = filtered[filtered["label"].eq("PaperSeeds")]
        c1, c2 = st.columns(2)
        with c1:
            fig = px.box(seeds, x="case", y="best_loss", points="all", title="Loss Distribution", template=PLOT_TEMPLATE)
            st.plotly_chart(fig, use_container_width=True, key="robustness_loss_distribution_chart", theme=None)
        with c2:
            fig = px.line(seeds, x="seed", y="best_loss", color="case", markers=True, title="Seed Comparison", template=PLOT_TEMPLATE)
            st.plotly_chart(fig, use_container_width=True, key="robustness_seed_comparison_chart", theme=None)

with tabs[3]:
    st.subheader("Discovery-Time Scalability")
    st.markdown(
        "Because this is an RL-based symbolic discovery system, the primary scaling metric is the time "
        "required to first reach an acceptable solution quality threshold. Workers scale with MPI size, "
        "while the solver pool remains fixed in these experiments. Final wall-clock time is reported as "
        "a secondary diagnostic because all runs use a fixed episode budget."
    )
    table = time_to_target_table(filtered, target_loss)
    summary_table = time_to_target_seed_summary_table(filtered, target_loss)
    public_summary_table = time_to_target_public_summary_table(summary_table) if not summary_table.empty else summary_table
    if table.empty:
        st.info("No PaperScale runs found with the current filters.")
    else:
        write_paper_results_outputs(table, target_loss, filtered)
        validation_issues = table[(table["Best Loss"] <= target_loss) & (table["Time-to-Target (s)"].isna())]
        if validation_issues.empty:
            st.success("Validation passed: every run with best_loss <= TARGET_LOSS has a Time-to-Target value.")
        else:
            st.warning("Validation warning: at least one run reaches TARGET_LOSS by best_loss but has empty Time-to-Target.")
            st.dataframe(validation_issues[["case", "MPI Size", "run_id", "Best Loss", "Time-to-Target Source"]], hide_index=True)
        approximate = table[table["Reached Target"] & ~table["TTT Exact?"]]
        summary_approx = table[table["Time-to-Target Source"].eq("summary_time_to_best_approx")]
        invalid_ttt = table[table["TTT Invalid?"]]
        row_order_warnings = table[table["Row Order TTT Warning"]]
        exact_ddqn_hits = table[table["Time-to-Target Source"].eq("ddqn_legacy_timestamp_exact")]
        if not approximate.empty:
            st.warning("Some runs use approximate Time-to-Target values because exact timestamp sources were unavailable.")
        elif not exact_ddqn_hits.empty:
            st.success("Time-to-target was computed exactly from timestamped DDQN discovery logs.")
        else:
            st.info("No approximate Time-to-Target fallback was used for the current filter.")
        if not summary_approx.empty:
            st.warning("Some runs use summary.csv time_to_best as a last-resort Time-to-Target approximation.")
        if not invalid_ttt.empty:
            st.error("Some runs have Time-to-Target greater than final wall time and are marked invalid.")
        if not row_order_warnings.empty:
            st.warning("For at least one run, row-order-based TTT differs from timestamp-based TTT; timestamp order is used.")
        exact_hits = exact_ddqn_hits
        if not exact_hits.empty:
            st.markdown("#### Exact First-Hit Discoveries")
            st.dataframe(
                table_for_display(
                    exact_hits[
                        [
                            "run_id",
                            "case",
                            "MPI Size",
                            "Rank-to-Target",
                            "Episode-to-Target",
                            "Step-to-Target",
                            "First Target Time",
                            "Loss at Target",
                            "Target Expression",
                        ]
                    ].rename(
                        columns={
                            "run_id": "Run",
                            "case": "Case",
                            "Rank-to-Target": "rank",
                            "Episode-to-Target": "episode",
                            "Step-to-Target": "step",
                            "First Target Time": "timestamp",
                            "Loss at Target": "loss",
                            "Target Expression": "expression",
                        }
                    )
                ),
                use_container_width=True,
                hide_index=True,
            )
        st.markdown("#### Time-to-Target Validation Report")
        st.dataframe(table_for_display(time_to_target_validation_table(table)), use_container_width=True, hide_index=True)
        st.markdown("#### Multi-Seed Time-to-Target Scalability Summary")
        st.dataframe(table_for_display(public_summary_table), use_container_width=True, hide_index=True)
        with st.expander("Per-run scalability details", expanded=False):
            st.dataframe(table_for_display(table), use_container_width=True, hide_index=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                "Export summary CSV",
                to_csv_bytes(public_summary_table),
                file_name="time_to_target_scalability_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "Export summary Excel",
                to_excel_bytes({"time_to_target_scalability_summary": public_summary_table}),
                file_name="time_to_target_scalability_summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with c3:
            st.download_button(
                "Export LaTeX",
                to_latex_bytes(
                    table_for_display(time_to_target_paper_table(filtered, target_loss)),
                    caption=ttt_latex_caption(target_loss, table),
                    label="tab:time_to_target_scalability",
                ),
                file_name="table_3_time_to_target_scalability.tex",
                mime="application/x-tex",
                use_container_width=True,
            )
        st.download_button(
            "Export Interpretation Markdown",
            time_to_target_interpretation_markdown(table, target_loss).encode("utf-8"),
            file_name="time_to_target_interpretation.md",
            mime="text/markdown",
            use_container_width=True,
        )

        st.markdown("#### Seed-Level Scalability Figures")
        throughput_spread_mode = st.selectbox(
            "Throughput spread",
            ["IQR", "Min-Max"],
            index=0,
            help="IQR is the default paper view; Min-Max is useful when exactly three seeds are available.",
        )
        figure_specs = [
            (
                "target_success_rate",
                target_success_rate_figure(table),
            ),
            (
                "time_to_target_seed_level",
                seed_ttt_figure(table, summary_table, target_loss),
            ),
            (
                "target_episode_seed_level",
                seed_metric_figure(
                    table,
                    summary_table,
                    "Episode-to-Target",
                    "Median Target Episode",
                    "Target Episode Q1",
                    "Target Episode Q3",
                    "Target Episode vs MPI Size",
                    "Target Episode",
                    success_only=True,
                    annotate_not_reached=True,
                ),
            ),
            (
                "generated_expr_per_sec_seed_level",
                throughput_figure(table, summary_table, throughput_spread_mode),
            ),
            (
                "actual_solves_per_sec_seed_level",
                seed_metric_figure(
                    table,
                    summary_table,
                    "Actual Solves / sec",
                    "Actual Solves/sec Median",
                    "Actual Solves/sec Q1",
                    "Actual Solves/sec Q3",
                    "Actual Solver Evaluations per Second vs MPI Size",
                    "Actual Solver Evaluations / sec",
                ),
            ),
            (
                "final_best_physics_informed_loss",
                raw_mean_metric_figure(
                    table,
                    summary_table,
                    "Best Loss",
                    "Best Loss Mean",
                    "Final Best Physics-Informed Loss vs MPI Size",
                    "Final Best Physics-Informed Loss",
                    log_y=True,
                ),
            ),
            (
                "cache_hit_ratio_seed_level",
                seed_metric_figure(
                    table,
                    summary_table,
                    "Average Cache Hit Ratio",
                    "Cache Hit Ratio Median",
                    "Cache Hit Ratio Q1",
                    "Cache Hit Ratio Q3",
                    "Cache Hit Ratio vs MPI Size",
                    "Cache Hit Ratio",
                ),
            ),
            (
                "final_wall_time_seed_level",
                raw_mean_metric_figure(
                    table,
                    summary_table,
                    "Final Wall Time (s)",
                    "Final Wall Mean (s)",
                    "Final Wall Time vs MPI Size",
                    "Final Wall Time (s)",
                ),
            ),
        ]
        for idx in range(0, len(figure_specs), 2):
            cols = st.columns(2)
            for col, (name, fig) in zip(cols, figure_specs[idx : idx + 2]):
                with col:
                    st.plotly_chart(fig, use_container_width=True, key=f"scale_seed_fig_{name}", theme=None)
                    download_figure_buttons(fig, name)

        with st.expander("Scalability figure source data", expanded=False):
            source_cols = [
                "case",
                "label",
                "seed",
                "MPI Size",
                "Reached Target",
                "Time-to-Target (s)",
                "Episode-to-Target",
                "Generated Expressions",
                "Generated Expressions / sec",
                "Actual Solves",
                "Actual Solves / sec",
                "Average Cache Hit Ratio",
                "Best Loss",
                "Final Wall Time (s)",
                "run_id",
            ]
            st.dataframe(
                table_for_display(table[[col for col in source_cols if col in table.columns]].sort_values(["case", "MPI Size", "seed"])),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Legacy speedup/efficiency diagnostics", expanded=False):
            st.caption("These diagnostics are kept for comparison only. They are not used as the primary three-seed scalability analysis.")
            legacy_cols = st.columns(2)
            for idx, (metric, title) in enumerate(
                [
                    ("Discovery Speedup Mean", "Mean Discovery Speedup vs MPI Size"),
                    ("Discovery Efficiency Mean", "Mean Discovery Efficiency vs MPI Size"),
                ]
            ):
                fig = figure_line(summary_table, "MPI Size", metric, "case", title)
                legacy_cols[idx % 2].plotly_chart(fig, use_container_width=True, key=f"legacy_ttt_metric_chart_{metric}", theme=None)
        status = table.copy()
        status["Reached"] = status["Reached Target"].map({True: "reached", False: "not reached"})
        fig = px.scatter(
            status,
            x="MPI Size",
            y="case",
            color="Reached",
            symbol="Reached",
            size="Best Loss",
            title="Reached Target Status by MPI Size",
            template=PLOT_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True, key="ttt_reached_status_chart", theme=None)
        solver_counts = expand_solver_counts(filtered[filtered["label"].str.startswith("PaperScale", na=False)])
        if not solver_counts.empty:
            c1, c2 = st.columns(2)
            with c1:
                fig = px.bar(
                    solver_counts,
                    x="solver_rank",
                    y="actual_solves",
                    color="case",
                    facet_col="mpi_size",
                    title="Solver Utilization",
                    template=PLOT_TEMPLATE,
                )
                st.plotly_chart(fig, use_container_width=True, key="ttt_solver_utilization_chart", theme=None)
            with c2:
                fig = px.bar(
                    solver_counts,
                    x="solver_rank",
                    y="assignments",
                    color="case",
                    facet_col="mpi_size",
                    title="Solver Assignment Distribution",
                    template=PLOT_TEMPLATE,
                )
                st.plotly_chart(fig, use_container_width=True, key="ttt_solver_assignment_chart", theme=None)
        messages = time_to_target_interpretation(table)
        if messages:
            st.markdown("### Interpretation")
            for message in messages:
                st.info(message)

with tabs[4]:
    st.subheader("Cache Analysis")
    metrics = [
        "cache_hit_ratio",
        "total_cache_hits",
        "total_cache_misses",
        "total_actual_solves",
        "wall_time_seconds",
        "best_loss",
    ]
    table = paired_comparison(filtered, "PaperCacheOn", "PaperCacheOff", metrics)
    if table.empty:
        st.info("No PaperCacheOn/PaperCacheOff pair found with the current filters.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        download_table_buttons(table, "cache_table")
        melted = filtered[filtered["label"].isin(["PaperCacheOn", "PaperCacheOff"])]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                figure_bar(melted, "case", "cache_hit_ratio", "label", "Cache Hit Ratio"),
                use_container_width=True,
                key="cache_hit_ratio_chart",
                theme=None,
            )
        with c2:
            st.plotly_chart(
                figure_bar(melted, "case", "total_actual_solves", "label", "Actual Solves"),
                use_container_width=True,
                key="cache_actual_solves_chart",
                theme=None,
            )
        run = selected_run_from_table(melted, "Cache evolution run")
        if run is not None:
            solver = read_run_csv(run["run_dir"], "solver_log.csv")
            if not solver.empty:
                solver = solver.reset_index().rename(columns={"index": "event"})
                solver["from_cache_bool"] = solver["from_cache"].map(is_true)
                solver["cum_hits"] = solver["from_cache_bool"].cumsum()
                solver["cum_misses"] = (~solver["from_cache_bool"]).cumsum()
                fig = px.line(solver, x="event", y=["cum_hits", "cum_misses"], title="Cache Hit Evolution", template=PLOT_TEMPLATE)
                st.plotly_chart(fig, use_container_width=True, key="cache_hit_evolution_chart", theme=None)

with tabs[5]:
    st.subheader("Novelty Analysis")
    metrics = [
        "novelty_ratio",
        "total_generated_expressions",
        "total_unique_expressions",
        "best_loss",
        "wall_time_seconds",
    ]
    table = paired_comparison(filtered, "PaperNoveltyOn", "PaperNoveltyOff", metrics)
    if not table.empty:
        table["unique_generated_ratio_on"] = table["total_unique_expressions_on"] / table["total_generated_expressions_on"]
        table["unique_generated_ratio_off"] = table["total_unique_expressions_off"] / table["total_generated_expressions_off"]
    if table.empty:
        st.info("No PaperNoveltyOn/PaperNoveltyOff pair found with the current filters.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        download_table_buttons(table, "novelty_table")
        novelty = filtered[filtered["label"].isin(["PaperNoveltyOn", "PaperNoveltyOff"])]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                figure_bar(novelty, "case", "novelty_ratio", "label", "Novelty Ratio"),
                use_container_width=True,
                key="novelty_ratio_chart",
                theme=None,
            )
        with c2:
            st.plotly_chart(
                figure_bar(novelty, "case", "total_unique_expressions", "label", "Unique Expressions"),
                use_container_width=True,
                key="novelty_unique_expressions_chart",
                theme=None,
            )
        run = selected_run_from_table(novelty, "Novelty progress run")
        if run is not None:
            progress = expression_progress(run)
            if not progress.empty:
                fig = px.line(progress, x="global_step", y="unique_so_far", title="Unique Expressions Over Time", template=PLOT_TEMPLATE)
                st.plotly_chart(fig, use_container_width=True, key="novelty_unique_over_time_chart", theme=None)

with tabs[6]:
    st.subheader("Hash Routing Analysis")
    metrics = [
        "cache_hit_ratio",
        "total_actual_solves",
        "wall_time_seconds",
        "best_loss",
    ]
    table = paired_comparison(filtered, "PaperHashRoutingOn", "PaperHashRoutingOff", metrics)
    if table.empty:
        st.info("No PaperHashRoutingOn/PaperHashRoutingOff pair found with the current filters.")
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)
        download_table_buttons(table, "hash_routing_table")
    routing = filtered[filtered["label"].isin(["PaperHashRoutingOn", "PaperHashRoutingOff"])]
    expanded = expand_solver_counts(routing)
    if not expanded.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(expanded, x="solver_rank", y="assignments", color="label", facet_col="case", title="Solver Assignment Distribution", template=PLOT_TEMPLATE)
            st.plotly_chart(fig, use_container_width=True, key="hash_routing_assignment_chart", theme=None)
        with c2:
            fig = px.bar(expanded, x="solver_rank", y="cache_hits", color="label", facet_col="case", title="Cache Locality by Solver", template=PLOT_TEMPLATE)
            st.plotly_chart(fig, use_container_width=True, key="hash_routing_cache_locality_chart", theme=None)

with tabs[7]:
    st.subheader("Solver Analysis")
    summary_solver = expand_solver_counts(filtered)
    detail_solver = solver_detail_table(filtered)
    if summary_solver.empty:
        st.info("No solver counter data found with the current filters.")
    else:
        st.markdown("Summary counters from `summary.csv`")
        st.dataframe(summary_solver, use_container_width=True, hide_index=True)
        download_table_buttons(summary_solver, "solver_summary_table")
        fig = px.bar(
            summary_solver,
            x="solver_rank",
            y="assignments",
            color="case",
            facet_col="label",
            title="Solver Utilization",
            template=PLOT_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True, key="solver_summary_utilization_chart", theme=None)
    if not detail_solver.empty:
        st.markdown("Detailed diagnostics from `solver_log.csv`")
        st.dataframe(detail_solver, use_container_width=True, hide_index=True)
        fig = px.box(detail_solver, x="solver_rank", y="avg_solve_time", color="case", title="Average Solve Time Distribution", template=PLOT_TEMPLATE)
        st.plotly_chart(fig, use_container_width=True, key="solver_detail_solve_time_chart", theme=None)

with tabs[8]:
    st.subheader("Paper Tables")
    tables = {
        "Table_1_Accuracy": best_per_case(filtered, ["PaperAccuracy"] if "PaperAccuracy" in filtered["label"].values else None),
        "Table_2_Robustness": robustness_table(filtered, success_threshold),
        "Table_3_Time_to_Target_Scalability": table_for_display(time_to_target_paper_table(filtered, target_loss)),
        "Table_4_Cache": paired_comparison(
            filtered,
            "PaperCacheOn",
            "PaperCacheOff",
            ["cache_hit_ratio", "total_cache_hits", "total_cache_misses", "total_actual_solves", "wall_time_seconds", "best_loss"],
        ),
        "Table_5_Novelty": paired_comparison(
            filtered,
            "PaperNoveltyOn",
            "PaperNoveltyOff",
            ["novelty_ratio", "total_generated_expressions", "total_unique_expressions", "best_loss", "wall_time_seconds"],
        ),
        "Table_6_Hash_Routing": paired_comparison(
            filtered,
            "PaperHashRoutingOn",
            "PaperHashRoutingOff",
            ["cache_hit_ratio", "total_actual_solves", "wall_time_seconds", "best_loss"],
        ),
    }
    tables = {name: table for name, table in tables.items() if table is not None and not table.empty}
    if not tables:
        st.info("No paper tables can be generated with the current filters.")
    else:
        st.download_button(
            "Export all tables as Excel",
            to_excel_bytes(tables),
            file_name="paper_tables.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        ttt_table_for_note = time_to_target_table(filtered, target_loss)
        if not ttt_table_for_note.empty:
            st.download_button(
                "Export time_to_target_interpretation.md",
                time_to_target_interpretation_markdown(ttt_table_for_note, target_loss).encode("utf-8"),
                file_name="time_to_target_interpretation.md",
                mime="text/markdown",
                use_container_width=True,
            )
        for name, table in tables.items():
            with st.expander(name.replace("_", " "), expanded=True):
                st.dataframe(table, use_container_width=True, hide_index=True)
                c1, c2 = st.columns(2)
                with c1:
                    st.download_button(
                        "CSV",
                        to_csv_bytes(table),
                        file_name=f"{name.lower()}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with c2:
                    caption = name.replace("_", " ")
                    file_name = f"{name.lower()}.tex"
                    table_label = f"tab:{name.lower()}"
                    if name == "Table_3_Time_to_Target_Scalability":
                        caption = ttt_latex_caption(target_loss, ttt_table_for_note)
                        file_name = "table_3_time_to_target_scalability.tex"
                        table_label = "tab:time_to_target_scalability"
                    st.download_button(
                        "LaTeX",
                        to_latex_bytes(table, caption=caption, label=table_label),
                        file_name=file_name,
                        mime="application/x-tex",
                        use_container_width=True,
                    )

with tabs[9]:
    st.subheader("Paper Figures")
    figures = {}
    accuracy = best_per_case(filtered, ["PaperAccuracy"] if "PaperAccuracy" in filtered["label"].values else None)
    if not accuracy.empty:
        figures["accuracy"] = px.bar(accuracy, x="case", y="best_loss", title="Accuracy: Best Loss by Case", template=PLOT_TEMPLATE)
    seeds = filtered[filtered["label"].eq("PaperSeeds")]
    if not seeds.empty:
        figures["loss_distribution"] = px.box(seeds, x="case", y="best_loss", points="all", title="Loss Distribution Across Seeds", template=PLOT_TEMPLATE)
    perf = time_to_target_table(filtered, target_loss)
    perf_summary = time_to_target_seed_summary_table(filtered, target_loss)
    if not perf_summary.empty:
        figures["target_success_rate"] = target_success_rate_figure(perf)
        figures["time_to_target"] = seed_ttt_figure(perf, perf_summary, target_loss)
        figures["target_episode"] = seed_metric_figure(
            perf,
            perf_summary,
            "Episode-to-Target",
            "Median Target Episode",
            "Target Episode Q1",
            "Target Episode Q3",
            "Target Episode vs MPI Size",
            "Target Episode",
            success_only=True,
            annotate_not_reached=True,
        )
        figures["generated_expr_per_sec"] = throughput_figure(perf, perf_summary, "IQR")
        figures["actual_solves_per_sec"] = seed_metric_figure(
            perf,
            perf_summary,
            "Actual Solves / sec",
            "Actual Solves/sec Median",
            "Actual Solves/sec Q1",
            "Actual Solves/sec Q3",
            "Actual Solver Evaluations per Second vs MPI Size",
            "Actual Solver Evaluations / sec",
        )
        figures["final_best_physics_informed_loss"] = raw_mean_metric_figure(
            perf,
            perf_summary,
            "Best Loss",
            "Best Loss Mean",
            "Final Best Physics-Informed Loss vs MPI Size",
            "Final Best Physics-Informed Loss",
            log_y=True,
        )
        figures["cache_hit_ratio_by_mpi"] = seed_metric_figure(
            perf,
            perf_summary,
            "Average Cache Hit Ratio",
            "Cache Hit Ratio Median",
            "Cache Hit Ratio Q1",
            "Cache Hit Ratio Q3",
            "Cache Hit Ratio vs MPI Size",
            "Cache Hit Ratio",
        )
        figures["diagnostic_final_wall_time"] = raw_mean_metric_figure(
            perf,
            perf_summary,
            "Final Wall Time (s)",
            "Final Wall Mean (s)",
            "Final Wall Time vs MPI Size",
            "Final Wall Time (s)",
        )
    if not perf.empty:
        status = perf.copy()
        status["Reached"] = status["Reached Target"].map({True: "reached", False: "not reached"})
        figures["target_reached_status"] = px.scatter(
            status,
            x="MPI Size",
            y="case",
            color="Reached",
            symbol="Reached",
            size="Best Loss",
            title="Reached Target Status by MPI Size",
            template=PLOT_TEMPLATE,
        )
        scale_solver = expand_solver_counts(filtered[filtered["label"].str.startswith("PaperScale", na=False)])
        if not scale_solver.empty:
            figures["distributed_solver_utilization"] = px.bar(
                scale_solver,
                x="solver_rank",
                y="actual_solves",
                color="case",
                facet_col="mpi_size",
                title="Solver Utilization",
                template=PLOT_TEMPLATE,
            )
            figures["distributed_solver_assignment"] = px.bar(
                scale_solver,
                x="solver_rank",
                y="assignments",
                color="case",
                facet_col="mpi_size",
                title="Solver Assignment Distribution",
                template=PLOT_TEMPLATE,
            )
    cache = filtered[filtered["label"].isin(["PaperCacheOn", "PaperCacheOff"])]
    if not cache.empty:
        figures["cache"] = figure_bar(cache, "case", "cache_hit_ratio", "label", "Cache Hit Ratio")
    novelty = filtered[filtered["label"].isin(["PaperNoveltyOn", "PaperNoveltyOff"])]
    if not novelty.empty:
        figures["novelty"] = figure_bar(novelty, "case", "novelty_ratio", "label", "Novelty Ratio")
    solver_counts = expand_solver_counts(filtered)
    if not solver_counts.empty:
        figures["solver_utilization"] = px.bar(solver_counts, x="solver_rank", y="assignments", color="case", title="Solver Utilization", template=PLOT_TEMPLATE)
    routing = expand_solver_counts(filtered[filtered["label"].isin(["PaperHashRoutingOn", "PaperHashRoutingOff"])])
    if not routing.empty:
        figures["hash_routing"] = px.bar(routing, x="solver_rank", y="cache_hits", color="label", facet_col="case", title="Hash Routing Cache Locality", template=PLOT_TEMPLATE)

    if not figures:
        st.info("No figures can be generated with the current filters.")
    else:
        selected_figure = st.selectbox("Figure", list(figures))
        fig = figures[selected_figure]
        st.plotly_chart(fig, use_container_width=True, key=f"paper_figure_{selected_figure}", theme=None)
        download_figure_buttons(fig, selected_figure)

with tabs[10]:
    st.subheader("Raw Data Explorer")
    run = selected_run_from_table(filtered, "Run")
    if run is None:
        st.info("No run selected.")
    else:
        st.code(run["run_dir"])
        available = []
        run_path = Path(run["run_dir"])
        for name in STANDARD_FILES:
            if (run_path / name).exists():
                available.append(name)
        available.extend(sorted(path.name for path in run_path.glob("*_rank*.csv")))
        file_name = st.selectbox("CSV file", available)
        data = read_run_csv(run["run_dir"], file_name)
        query = st.text_input("Search")
        if query and not data.empty:
            mask = data.astype(str).apply(lambda col: col.str.contains(query, case=False, na=False)).any(axis=1)
            data = data[mask]
        st.caption(f"{len(data)} rows, {len(data.columns) if not data.empty else 0} columns")
        st.dataframe(data, use_container_width=True, hide_index=True)
        st.download_button(
            "Export visible raw data",
            to_csv_bytes(data),
            file_name=f"{run['case']}_{run['label']}_{file_name}",
            mime="text/csv",
            use_container_width=True,
        )
