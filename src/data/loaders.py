"""Load the UCI Online Retail II dataset (download once, then read Parquet)."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src import config
from src.utils import get_logger, read_table, write_table

log = get_logger("data.loaders")

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
               "Price", "Customer ID", "Country"]


def raw_parquet_path() -> Path:
    return config.path("raw_dir") / config.settings()["data"]["raw_parquet"]


def download_raw(force: bool = False) -> Path:
    """Download and unzip the dataset into data/raw/ (skipped if already there)."""
    raw_dir = config.path("raw_dir")
    zip_path = raw_dir / "online_retail_ii.zip"
    if force or not zip_path.exists():
        url = config.settings()["data"]["uci_url"]
        log.info("Downloading %s", url)
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    return raw_dir


def _excel_to_parquet() -> Path:
    """Combine both Excel sheets (2009-10 and 2010-11) into one Parquet file."""
    files = sorted(config.path("raw_dir").glob("**/*.xlsx"))
    if not files:
        download_raw()
        files = sorted(config.path("raw_dir").glob("**/*.xlsx"))
    log.info("Reading %s (takes a few minutes the first time)", files[0].name)
    sheets = pd.read_excel(files[0], sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    return write_table(_fix_types(df), raw_parquet_path())


def _fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Codes mix numbers and text, so store them as text; parse dates."""
    df = df[RAW_COLUMNS].copy()
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].astype("string")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def load_raw() -> pd.DataFrame:
    """Raw transactions, from Parquet if present, else from Excel or the web."""
    path = raw_parquet_path()
    if not path.exists():
        _excel_to_parquet()
    return _fix_types(read_table(path))
