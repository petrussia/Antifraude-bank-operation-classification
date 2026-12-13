"""Стресс-тест CatBoost all_400: короткая история клиента и дополнительные пропуски.

Модель не переобучается. Для половины клиентов (чётные порции из 240) признаки мая
строятся заново кодом второго раунда в нескольких сценариях:
  hist90, hist30, hist7 — клиенту доступна история только за последние N дней до 1 мая;
  fields25, fields50    — у майских операций с вероятностью p пропадают сумма и MCC
                          (до расчёта признаков, поэтому меняются и признаки истории);
  cells10/30/50         — в готовой матрице признаков случайная доля p ячеек становится пропуском.

Запуск из корня проекта в том же окружении, что и score_may.py:

    python stage_03/final_testing/stress_test.py

Результат: data/final_testing/stress/partX_YY.parquet с логитами всех сценариев.
"""
import os
import sys

THREADS = int(os.environ.get("THREADS", "8"))
os.environ["POLARS_MAX_THREADS"] = str(THREADS)
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier

SOURCE = Path("stage_02/research_round2/guardian_round2.ipynb")
ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / SOURCE).is_file()), None)
if ROOT is None:
    sys.exit("Запустите скрипт из корня проекта.")
DATA = ROOT / "data"
RESULTS = ROOT / SOURCE.parent / "results"
TARGET = DATA / "final_testing" / "stress"

TRAIN_START = datetime(2024, 10, 1)
VAL_START = datetime(2025, 5, 1)
HOLDOUT_START = datetime(2025, 5, 22)
MAY_END = date(2025, 6, 1)
HISTORY_DAYS = (90, 30, 7)
FIELD_RATES = (0.25, 0.50)
CELL_RATES = (0.10, 0.30, 0.50)
SEED = 7

manifest = json.loads((RESULTS / "manifest.json").read_text())
spec = manifest["components"]["all_400"]
features = spec["features"]
categorical = set(spec["categorical"])
model = CatBoostClassifier().load_model(str(RESULTS / spec["file"]))
assert model.feature_names_ == features and model.tree_count_ == 400

cells = json.loads((ROOT / SOURCE).read_text())["cells"]
markers = {3: "db = duckdb.connect()", 4: "SOURCE_COLS =", 5: "def history_features(",
           6: "def add_risk(", 8: "def feedback_features(", 10: "def sequence_features(",
           12: "def select_rows(", 13: "def load_chunk("}
started = time.time()
with TemporaryDirectory(prefix="guardian-stress-") as profiles:
    OUT = Path(profiles)
    for index, marker in markers.items():
        source = "".join(cells[index]["source"])
        if index == 3:
            source = source.replace("SET threads=2", f"SET threads={THREADS}").replace("memory_limit='2GB'", "memory_limit='6GB'")
        if index == 13:
            source = source.partition("# Полная история каждого клиента")[0]
        assert cells[index]["cell_type"] == "code" and marker in source, index
        exec(compile(source, f"{SOURCE}:cell_{index}", "exec"))
assert BASE76 + CONTEXT + RISK + ACC + REC + SEQ + TAIL == features
print(f"Профили готовы за {time.time() - started:.0f} с", flush=True)
TARGET.mkdir(parents=True, exist_ok=True)

in_may = pl.col("date").is_between(VAL_START.date(), MAY_END, closed="left")


def may_rows(chunk):
    return select_rows(chunk).filter(in_may)


def score(rows):
    raw = model.predict(rows.select(features).to_pandas(), prediction_type="RawFormulaVal", thread_count=THREADS)
    assert np.isfinite(raw).all()
    return raw


def uniform(seed):
    """Детерминированное равномерное число из (0, 1) по event_id и номеру сценария."""
    return (pl.col("event_id").hash(seed=seed) % 1_000_000).cast(pl.Float64) / 1_000_000


for part in (1, 2, 3):
    customers = (pl.scan_parquet(DATA / f"train_part_{part}.parquet").select(C)
                 .unique().sort(C).collect()[C].to_numpy())
    for i, ids in enumerate(np.array_split(customers, 80)):
        if i % 2:
            continue
        path = TARGET / f"part{part}_{i:02}.parquet"
        if path.exists():
            continue
        tic = time.time()
        chunk = load_chunk(part, int(ids[0]), int(ids[-1]))
        base = may_rows(chunk)
        out = base.select(C, "event_id", "date", "label", "n_before", "days_since_first", "user_red_all",
                          "user_yellow_all", "amount", "mcc_code").with_columns(pl.Series("base", score(base)))
        order = base.select("event_id")

        def attach(name, rows):
            # Строки сценария выравниваются по event_id базового расчёта.
            aligned = order.join(rows.select("event_id", pl.Series(name, score(rows))), on="event_id", how="left")
            assert aligned.height == order.height and aligned[name].null_count() == 0, name
            return aligned[name]

        for days in HISTORY_DAYS:
            cut = VAL_START - timedelta(days=days)
            out = out.with_columns(attach(f"hist{days}", may_rows(chunk.filter(pl.col(TS) >= cut))))
        for k, rate in enumerate(FIELD_RATES):
            hit = (pl.col(TS) >= VAL_START) & (uniform(SEED + k) < rate)
            damaged = chunk.with_columns(
                pl.when(hit).then(None).otherwise(pl.col("operaton_amt")).alias("operaton_amt"),
                pl.when(hit).then(None).otherwise(pl.col("mcc_code")).alias("mcc_code"),
            )
            out = out.with_columns(attach(f"fields{int(rate * 100)}", may_rows(damaged)))
        del chunk
        rng = np.random.default_rng(SEED * 1000 + part * 100 + i)
        frame = base.select(features).to_pandas()
        for rate in CELL_RATES:
            noisy = frame.copy()
            for col in features:
                mask = rng.random(len(noisy)) < rate
                noisy.loc[mask, col] = "missing" if col in categorical else np.nan
            raw = model.predict(noisy, prediction_type="RawFormulaVal", thread_count=THREADS)
            out = out.with_columns(pl.Series(f"cells{int(rate * 100)}", raw))
        out.write_parquet(path, compression="zstd")
        print(f"Часть {part}, порция {i + 1}/80: {out.height:,} строк мая, {time.time() - tic:.0f} с", flush=True)
        del base, out, frame
print(f"Готово за {(time.time() - started) / 60:.1f} мин", flush=True)
