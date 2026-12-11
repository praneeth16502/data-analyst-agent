"""The agent's tools: run Python against the data, and a generic data profile."""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from agent.data import load, prepare
from agent.schemas import ToolResult

MAX_OUTPUT_CHARS = 6000
PROFILE_VERSION = 2  # bump when profile() output changes, so cached profiles are rebuilt
DEFAULT_TIMEOUT_S = 60
# The model-written code gets only these environment variables, so secrets are not in ITS environment.
# That is not enough on its own: code running as the same user can read its parent's environment
# (e.g. /proc/<ppid>/environ on Linux). So secret values are also removed from everything it prints (below).
# Neither is a sandbox: real isolation needs a container or a separate user.
SAFE_ENV_VARS = ("PATH", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)
REDACTED = "[REDACTED]"


def _secret_values() -> list[str]:
    """Values of this process's secret-looking environment variables, longest first."""
    values = {v for k, v in os.environ.items() if _SECRET_NAME.search(k) and len(v) >= 8}
    return sorted(values, key=len, reverse=True)


def redact(text: str) -> str:
    """Remove the exact value of every secret from text the model (and the trace) will see."""
    for value in _secret_values():
        text = text.replace(value, REDACTED)
    return text

# Runs in a fresh Python process for every call: no state leaks between calls,
# and every snippet in a trace can be re-run on its own.
_HARNESS = """
import sys, pandas as pd, numpy as np
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 60)
df = pd.read_parquet(sys.argv[1])
del sys.argv[1:]  # not in sys.argv (still visible to determined code, e.g. via /proc/self/cmdline)
code = sys.stdin.read()
exec(compile(code, "<agent_code>", "exec"), {"df": df, "pd": pd, "np": np, "__name__": "__main__"})
"""


def _truncate(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text, False
    head, tail = text[: MAX_OUTPUT_CHARS * 2 // 3], text[-MAX_OUTPUT_CHARS // 3 :]
    return f"{head}\n... [output truncated: {len(text)} chars total; print less] ...\n{tail}", True


def run_python(code: str, data_path: str | Path, timeout_s: int = DEFAULT_TIMEOUT_S) -> ToolResult:
    """Execute `code` with the dataset preloaded as `df`. Only printed output is returned."""
    parquet = prepare(data_path)
    start = time.monotonic()
    try:
        # Run in an empty temporary folder: relative paths like "data/..." lead nowhere, and any file the
        # code writes there is thrown away. With the read-only cache, this protects the data from accidents,
        # not from deliberate attempts: absolute paths still work. Real isolation needs a container.
        with tempfile.TemporaryDirectory() as workdir:
            proc = subprocess.run(
                [sys.executable, "-c", _HARNESS, str(parquet.resolve())],
                input=code, capture_output=True, text=True, timeout=timeout_s, cwd=workdir,
                env={k: os.environ[k] for k in SAFE_ENV_VARS if k in os.environ},
            )
    except subprocess.TimeoutExpired:
        return ToolResult(ok=False, stdout="", stderr=f"Timed out after {timeout_s}s. Simplify or vectorise the code.",
                          duration_s=round(time.monotonic() - start, 2), timed_out=True)
    stdout, truncated = _truncate(redact(proc.stdout))  # redact before truncating: no half-secrets survive
    stderr = redact(proc.stderr)[-3000:]  # the end of a traceback holds the actual error
    if proc.returncode == 0 and not stdout.strip():
        stderr = (stderr + "\nCode ran but printed nothing. Use print() to see results.").strip()
    return ToolResult(ok=proc.returncode == 0, stdout=stdout, stderr=stderr,
                      duration_s=round(time.monotonic() - start, 2), truncated=truncated)


def _shape(value: str) -> str:
    """'C489449' -> 'A999999': exposes ID formats without knowing what they mean."""
    return re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "A", value))


def profile(df: pd.DataFrame) -> str:
    """Compact, dataset-agnostic summary for the model's context."""
    lines = [f"Rows: {len(df):,}  Columns: {len(df.columns)}"]
    # Columns we add ourselves (e.g. which sheet a row came from) start with "_". They make copies of the
    # same record look different, so count duplicates on the original columns only.
    added = [c for c in df.columns if str(c).startswith("_")]
    original = [c for c in df.columns if c not in added]
    if added:
        lines.append(f"Columns added by the loader (not in the source data): {added}")
        lines.append(f"Duplicated rows, comparing original columns only (ignoring {added}): "
                     f"{int(df.duplicated(original).sum()):,}")
        lines.append(f"Duplicated rows, comparing all columns: {int(df.duplicated().sum()):,}")
        # Show each source's date coverage so overlapping sources are visible.
        for src in added:
            if df[src].nunique() <= 25:
                for dcol in [c for c in original if pd.api.types.is_datetime64_any_dtype(df[c])]:
                    ranges = df.groupby(src)[dcol].agg(["min", "max", "size"])
                    for name, r in ranges.iterrows():
                        lines.append(f"  {src}={name!r}: {dcol} {r['min']} .. {r['max']} ({r['size']:,} rows)")
    else:
        lines.append(f"Fully duplicated rows: {int(df.duplicated().sum()):,}")
    lines.append("")
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        head = f"- {col!r} [{s.dtype}] nulls={nulls:,} ({nulls / len(df):.1%}) unique={s.nunique():,}"
        if pd.api.types.is_datetime64_any_dtype(s):
            head += f" range={s.min()} .. {s.max()}"
        elif pd.api.types.is_numeric_dtype(s):
            head += (f" min={s.min():g} max={s.max():g} median={s.median():g}"
                     f" negatives={int((s < 0).sum()):,} zeros={int((s == 0).sum()):,}")
        lines.append(head)
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            vals = s.dropna().astype(str)
            if s.nunique() <= 25:
                lines.append(f"    values: {vals.value_counts().to_dict()}")
            else:
                lines.append(f"    top values: {vals.value_counts().head(5).to_dict()}")
                shapes = vals.map(_shape)
                counts = shapes.value_counts()
                # Only useful for code-like columns, where a few formats cover almost every row.
                if counts.head(6).sum() >= 0.8 * len(vals):
                    examples = vals.groupby(shapes).first()
                    fmt = ", ".join(f"{p} x{n:,} (e.g. {examples[p]!r})" for p, n in counts.head(6).items())
                    lines.append(f"    value formats (A=letter, 9=digit): {fmt}")
    return "\n".join(lines)


def profile_text(data_path: str | Path) -> str:
    """Profile cached next to the Parquet file: computed once per dataset, then reused."""
    parquet = prepare(data_path)
    cache = parquet.with_suffix(f".profile.v{PROFILE_VERSION}.txt")  # new profiler version -> new cache
    if not cache.exists() or cache.stat().st_mtime < parquet.stat().st_mtime:
        cache.write_text(profile(pd.read_parquet(parquet)))
    return cache.read_text()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run code against the data, or print its profile.")
    parser.add_argument("code", nargs="?", help="Python code; the data is available as `df`")
    parser.add_argument("--data", default="data/online_retail_II.xlsx")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.profile:
        print(profile(load(args.data)))
    else:
        print(run_python(args.code, args.data).model_dump_json(indent=2))
