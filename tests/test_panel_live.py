"""Unit tests Tahap 10 pipa live dengan mock respons API (tanpa jaringan)."""

from __future__ import annotations

import urllib.parse

import pandas as pd
import pytest

from src.panel_data import COMMODITY_SLUGS, JAVA_PROVINCES
from src.panel_live import (
    COMMODITY_API_MAP,
    build_live_panel,
    fetch_live_panel,
    historis_url,
    parse_historis_response,
)

BASE_PRICE = {c: 10_000.0 + 1_000 * i for i, c in enumerate(COMMODITY_SLUGS)}


def mock_payload(commodity: str, province: str, n_days: int = 70) -> dict:
    api_id, api_name = COMMODITY_API_MAP[commodity]
    dates = pd.bdate_range("2026-09-01", periods=n_days)  # hari kerja saja
    return {
        "sumber": "PIHPS Bank Indonesia",
        "tanggal_update": "2026-12-28T07:30:15Z",
        "disclaimer": "Agregator tidak resmi",
        "data": [
            {
                "komoditas": {"id": api_id, "nama": api_name, "satuan": "kg"},
                "wilayah": {"level": "provinsi", "nama": province, "provinsi": None},
                "riwayat": [
                    {"tanggal": str(d.date()), "harga": BASE_PRICE[commodity] + i}
                    for i, d in enumerate(dates)
                ],
            }
        ],
    }


def test_mapping_covers_all_panel_commodities():
    assert set(COMMODITY_API_MAP) == set(COMMODITY_SLUGS)
    assert COMMODITY_API_MAP["cabai_rawit"][0] == "com_16"
    assert len({v[0] for v in COMMODITY_API_MAP.values()}) == 10


def test_historis_url_encodes_params():
    url = historis_url("https://harga-pangan.fly.dev/", "com_16", "Jawa Timur", 90)
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    assert parsed.path == "/harga/historis"
    assert qs == {"komoditas": ["com_16"], "provinsi": ["Jawa Timur"], "hari": ["90"]}


def test_parse_historis_response_ok():
    df = parse_historis_response(mock_payload("beras", "Banten"), "beras", "Banten")
    assert len(df) == 70
    assert df["harga"].iloc[0] == BASE_PRICE["beras"]


def test_parse_rejects_wrong_series_and_short_history():
    with pytest.raises(ValueError):
        parse_historis_response(mock_payload("beras", "Banten"), "beras", "Jawa Barat")
    with pytest.raises(ValueError):
        parse_historis_response(mock_payload("beras", "Banten", n_days=10), "beras", "Banten")
    bad = mock_payload("beras", "Banten")
    bad["data"][0]["riwayat"][0]["harga"] = 0
    with pytest.raises(ValueError):
        parse_historis_response(bad, "beras", "Banten")


def test_build_live_panel_forward_fills_weekends_only_from_past():
    observed = {
        (c, p): parse_historis_response(mock_payload(c, p), c, p)
        for c in COMMODITY_SLUGS for p in JAVA_PROVINCES
    }
    panel = build_live_panel(observed)
    assert panel.groupby(["commodity", "province"]).ngroups == 60
    assert panel["date"].max() == max(df["tanggal"].max() for df in observed.values())
    weekend = panel.loc[panel["date"].dt.weekday >= 5]
    assert len(weekend) > 0
    assert not weekend["is_observed"].any()
    # Harga akhir pekan = harga hari kerja terakhir sebelumnya (ffill masa lalu).
    one = panel.loc[(panel["commodity"] == "beras") & (panel["province"] == "Banten")]
    fri = one.loc[one["date"].dt.weekday == 4].iloc[0]
    sat = one.loc[one["date"] == fri["date"] + pd.Timedelta(days=1)].iloc[0]
    assert sat["price"] == fri["price"] and not sat["is_observed"]


def test_build_live_panel_rejects_missing_series():
    observed = {
        (c, p): parse_historis_response(mock_payload(c, p), c, p)
        for c in COMMODITY_SLUGS for p in JAVA_PROVINCES
    }
    del observed[("beras", "Banten")]
    with pytest.raises(ValueError):
        build_live_panel(observed)


def test_fetch_live_panel_with_mock_getter():
    id_to_slug = {v[0]: k for k, v in COMMODITY_API_MAP.items()}

    def getter(url: str) -> dict:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        return mock_payload(id_to_slug[qs["komoditas"][0]], qs["provinsi"][0])

    panel, meta = fetch_live_panel(getter=getter, cache_dir=None, delay_sec=0)
    assert len(panel) == 60 * panel["date"].nunique()
    assert meta["n_series"] == 60
    assert meta["tanggal_update_api"] == "2026-12-28T07:30:15Z"
    assert 0 < meta["observed_share"] < 1
