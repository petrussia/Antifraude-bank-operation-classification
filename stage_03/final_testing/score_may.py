"""Скоры CatBoost all_400 за май и выборки признаков для анализа сдвига.

Признаки строятся кодом второго раунда (stage_02/research_round2/guardian_round2.ipynb),
как в SHAP-ноутбуке недели 3. Запуск из корня проекта в окружении с polars==1.35.2,
duckdb==1.4.4, catboost==1.2.10:

    python stage_03/final_testing/score_may.py

Результаты пишутся порциями в data/final_testing/ и при повторном запуске не пересчитываются:
  may_scores/   все операции 1–31 мая: ключи, метка, логит модели и поля для срезов;
  may_sample/   1% операций мая по хешу event_id со всеми 119 признаками;
  train_sample/ фоновая 1%-выборка обучающего периода (1 октября – 30 апреля) со всеми признаками.
"""
import os
import sys

THREADS = int(os.environ.get("THREADS", "8"))
os.environ["POLARS_MAX_THREADS"] = str(THREADS)
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from datetime import date, datetime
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
TARGET = DATA / "final_testing"

TRAIN_START = datetime(2024, 10, 1)
VAL_START = datetime(2025, 5, 1)
HOLDOUT_START = datetime(2025, 5, 22)
MAY_END = date(2025, 6, 1)
SAMPLE_SEED = 42

manifest = json.loads((RESULTS / "manifest.json").read_text())
spec = manifest["components"]["all_400"]
features = spec["features"]
model = CatBoostClassifier().load_model(str(RESULTS / spec["file"]))
assert model.feature_names_ == features and model.tree_count_ == 400

# Те же ячейки исходного ноутбука, что и в SHAP-анализе: профили и функции признаков.
cells = json.loads((ROOT / SOURCE).read_text())["cells"]
markers = {3: "db = duckdb.connect()", 4: "SOURCE_COLS =", 5: "def history_features(",
           6: "def add_risk(", 8: "def feedback_features(", 10: "def sequence_features(",
           12: "def select_rows(", 13: "def load_chunk("}
started = time.time()
with TemporaryDirectory(prefix="guardian-final-") as profiles:
    OUT = Path(profiles)
    for index, marker in markers.items():
        source = "".join(cells[index]["source"])
        if index == 3:
            # Число потоков DuckDB не влияет на профили, только на скорость.
            source = source.replace("SET threads=2", f"SET threads={THREADS}").replace("memory_limit='2GB'", "memory_limit='6GB'")
        if index == 13:
            source = source.partition("# Полная история каждого клиента")[0]
        assert cells[index]["cell_type"] == "code" and marker in source, index
        exec(compile(source, f"{SOURCE}:cell_{index}", "exec"))
assert BASE76 + CONTEXT + RISK + ACC + REC + SEQ + TAIL == features
print(f"Профили готовы за {time.time() - started:.0f} с", flush=True)

for name in ("may_scores", "may_sample", "train_sample"):
    (TARGET / name).mkdir(parents=True, exist_ok=True)

segment = (pl.when(pl.col("user_red_all") > 0).then(pl.lit("prior_RED"))
           .when(pl.col("user_yellow_all") > 0).then(pl.lit("prior_YELLOW_only"))
           .otherwise(pl.lit("no_prior_alert")))
in_may_sample = (pl.col("event_id").hash(seed=SAMPLE_SEED) % 100) == 0

for part in (1, 2, 3):
    customers = (pl.scan_parquet(DATA / f"train_part_{part}.parquet").select(C)
                 .unique().sort(C).collect()[C].to_numpy())
    for i, ids in enumerate(np.array_split(customers, 80)):
        name = f"part{part}_{i:02}.parquet"
        if all((TARGET / folder / name).exists() for folder in ("may_scores", "may_sample", "train_sample")):
            continue
        tic = time.time()
        chunk = load_chunk(part, int(ids[0]), int(ids[-1]))
        rows = select_rows(chunk)
        del chunk
        rows = rows.filter((pl.col("date") >= VAL_START.date()) | pl.col("background"))
        raw = model.predict(rows.select(features).to_pandas(), prediction_type="RawFormulaVal",
                            thread_count=THREADS)
        assert np.isfinite(raw).all()
        rows = rows.with_columns(pl.Series("logit", raw, dtype=pl.Float64))
        may = rows.filter(pl.col("date").is_between(VAL_START.date(), MAY_END, closed="left"))
        may.select(C, "event_id", "date", "label", "logit", "amount", "hour", "event_type_nm",
                   "channel_indicator_type", "mcc_code", "user_red_age", "user_yellow_age",
                   segment.alias("segment")).write_parquet(TARGET / "may_scores" / name, compression="zstd")
        may.filter(in_may_sample).select(C, "event_id", "date", "label", "logit", *features) \
           .write_parquet(TARGET / "may_sample" / name, compression="zstd")
        rows.filter(pl.col("background") & (pl.col("date") < VAL_START.date())) \
            .select(C, "event_id", "date", "label", "logit", *features) \
            .write_parquet(TARGET / "train_sample" / name, compression="zstd")
        print(f"Часть {part}, порция {i + 1}/80: {may.height:,} строк мая, {time.time() - tic:.0f} с", flush=True)
        del rows, may
print(f"Готово за {(time.time() - started) / 60:.1f} мин", flush=True)
