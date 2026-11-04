"""DataStore: one place that holds every table the agents and models use.

Tables live as Parquet files (data/processed, data/simulated) and are loaded
into memory once; agents read them through tools. A DuckDB file mirrors them
so the data can also be queried with SQL (notebooks and the assistant).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src import config
from src.utils import get_logger, read_table, write_table

log = get_logger("data.store")

PROCESSED_TABLES = ["weekly_demand", "product_list", "cleaning_report"]
SIMULATED_TABLES = ["products", "suppliers", "stock", "staff", "expenses", "assumptions", "params"]


def _table_path(name: str) -> Path:
    folder = "processed_dir" if name in PROCESSED_TABLES or name == "transactions_clean" else "simulated_dir"
    return config.path(folder) / f"{name}.parquet"


@dataclass
class DataStore:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    # ------------------------------------------------------------ construction
    @classmethod
    def load(cls) -> "DataStore":
        """Load all saved tables (run 01_data.ipynb or `prepare` first)."""
        tables = {}
        for name in PROCESSED_TABLES + SIMULATED_TABLES:
            path = _table_path(name)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing - run 01_data.ipynb (or `python -m src.pipeline prepare`).")
            tables[name] = read_table(path)
        return cls(tables)

    def save(self) -> None:
        for name, df in self.tables.items():
            write_table(df, _table_path(name))

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name]

    # ----------------------------------------------------------------- helpers
    @property
    def panel(self) -> pd.DataFrame:
        return self.tables["weekly_demand"]

    @property
    def planning_week(self) -> pd.Timestamp:
        return self.panel["week"].max() + pd.Timedelta(days=7)

    def param(self, key: str) -> float:
        params = self.tables["params"]
        return float(params.loc[params["key"] == key, "value"].iat[0])

    def summary(self) -> pd.DataFrame:
        """Row counts per table, for the admin view and the report."""
        return pd.DataFrame([{"table": n, "rows": len(df), "columns": len(df.columns)}
                             for n, df in self.tables.items()])

    # --------------------------------------------------------------------- SQL
    def build_duckdb(self) -> Path:
        """Write every table into data/processed/retail.duckdb (overwrites)."""
        import duckdb

        db_path = config.path("duckdb_file")
        with duckdb.connect(str(db_path)) as con:
            for name, df in self.tables.items():
                con.register("tmp_df", df)
                con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM tmp_df')
                con.unregister("tmp_df")
            clean = _table_path("transactions_clean")
            if clean.exists():  # large table: a view over Parquet instead of a copy
                con.execute(f"CREATE OR REPLACE VIEW transactions AS SELECT * FROM read_parquet('{clean}')")
        log.info("DuckDB database written: %s", db_path)
        return db_path

    def sql(self, query: str, limit: int | None = 200) -> pd.DataFrame:
        """Run a read-only SQL query against the DuckDB file."""
        import duckdb

        text = query.strip().rstrip(";")
        if not text.lower().startswith(("select", "with")):
            raise ValueError("Only SELECT queries are allowed.")
        if limit and " limit " not in text.lower():
            text = f"SELECT * FROM ({text}) LIMIT {limit}"
        with duckdb.connect(str(config.path("duckdb_file")), read_only=True) as con:
            return con.execute(text).df()
