"""Stage 10: live data pipeline from hanzu's PIHPS aggregator API.

Fetches the last 90 days of traditional-market prices for the 60 panel
series from https://harga-pangan.fly.dev (unofficial aggregator of PIHPS
Bank Indonesia data, no auth, 120 req/min/IP), builds the long panel that
``src.panel_predict`` consumes, and keeps source attribution intact.

Commodity mapping assumption (documented, not verified against the Kaggle
dataset's variant definitions): the Kaggle panel uses 10 generic
commodities while PIHPS publishes 21 variants. ``cabai_rawit`` =
Cabai Rawit Merah (com_16) is confirmed by the original UAS README; the
other nine mappings below are standard-variant assumptions chosen by Yaya
and approved by hanzu on 2026-12-28. ``cabai_merah`` was switched from
Cabai Merah Keriting (com_14) to Cabai Merah Besar (com_13) by hanzu's
decision on 2026-12-28 because its price level sits closer to the Kaggle
training data (com_14 showed a +98.64% median level gap); this remains an
unconfirmed assumption, not a verified variant match. A variant mismatch would shift price
levels relative to the training data; see reports/panel_stage10_summary.md
for the level comparison.

Missing calendar days (weekends/holidays, no PIHPS survey) are filled by
forward-fill from the past only, mirroring Stage 1; ``is_observed`` marks
days the API actually reported. Raw API responses are cached locally under
``data/processed/live_cache/`` (gitignored) and never committed.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.panel_data import COMMODITY_SLUGS, JAVA_PROVINCES
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH
from src.panel_predict import MIN_HISTORY_DAYS, validate_panel_input

API_BASE_URL = "https://harga-pangan.fly.dev"
SOURCE_ATTRIBUTION = "PIHPS Bank Indonesia (via agregator tidak resmi harga-pangan.fly.dev)"
DISCLAIMER_SHORT = (
    "Agregator tidak resmi; bukan produk resmi Bank Indonesia/Bapanas. "
    "Prediksi prototipe riset, bukan rekomendasi jual/beli."
)
HISTORY_DAYS = 90
REQUEST_DELAY_SEC = 0.6  # 60 requests -> ~36 s, well under 120 req/min
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 3
DEFAULT_CACHE_DIR = DEFAULT_FEATURES_OUTPUT_PATH.parent / "live_cache"

# Panel commodity slug -> (API commodity id, API display name).
# cabai_rawit confirmed (UAS README: cabai rawit merah); rest are documented
# standard-variant assumptions (see module docstring).
COMMODITY_API_MAP: dict[str, tuple[str, str]] = {
    "beras": ("com_3", "Beras Kualitas Medium I"),
    "gula_pasir": ("com_21", "Gula Pasir Lokal"),
    "minyak_goreng": ("com_17", "Minyak Goreng Curah"),
    "daging_sapi": ("com_8", "Daging Sapi Kualitas 1"),
    "daging_ayam": ("com_7", "Daging Ayam Ras Segar"),
    "telur_ayam": ("com_10", "Telur Ayam Ras Segar"),
    "bawang_merah": ("com_11", "Bawang Merah Ukuran Sedang"),
    "bawang_putih": ("com_12", "Bawang Putih Ukuran Sedang"),
    "cabai_merah": ("com_13", "Cabai Merah Besar"),
    "cabai_rawit": ("com_16", "Cabai Rawit Merah"),
}
assert tuple(COMMODITY_API_MAP) == tuple(COMMODITY_SLUGS) or set(COMMODITY_API_MAP) == set(
    COMMODITY_SLUGS
)

Getter = Callable[[str], dict]


def _http_get_json(url: str, timeout: float = REQUEST_TIMEOUT_SEC) -> dict:
    """GET JSON with bounded retries and exponential backoff on 429/5xx."""
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "panel-10x6-stage10/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            time.sleep(float(retry_after) if retry_after else 2.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Gagal mengambil {url}: {last_exc}")


def historis_url(base_url: str, api_id: str, province: str, days: int = HISTORY_DAYS) -> str:
    query = urllib.parse.urlencode(
        {"komoditas": api_id, "provinsi": province, "hari": days}
    )
    return f"{base_url.rstrip('/')}/harga/historis?{query}"


def parse_historis_response(
    payload: dict, commodity: str, province: str
) -> pd.DataFrame:
    """Parse one /harga/historis response into observed (date, price) rows."""
    if not isinstance(payload, dict) or "data" not in payload:
        raise ValueError(f"Respons API tidak valid untuk {commodity}-{province}: {str(payload)[:200]}")
    api_id, _ = COMMODITY_API_MAP[commodity]
    matches = [
        item for item in payload["data"]
        if item.get("komoditas", {}).get("id") == api_id
        and item.get("wilayah", {}).get("level") == "provinsi"
        and item.get("wilayah", {}).get("nama") == province
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Respons API {commodity}-{province}: diharapkan tepat 1 deret "
            f"{api_id}/{province}, ditemukan {len(matches)}."
        )
    riwayat = matches[0].get("riwayat") or []
    if len(riwayat) < MIN_HISTORY_DAYS:
        raise ValueError(
            f"Riwayat {commodity}-{province} hanya {len(riwayat)} hari teramati; "
            f"butuh minimal {MIN_HISTORY_DAYS}."
        )
    df = pd.DataFrame(riwayat)
    if not {"tanggal", "harga"}.issubset(df.columns):
        raise ValueError(f"Riwayat {commodity}-{province} tanpa kolom tanggal/harga.")
    df = df[["tanggal", "harga"]].copy()
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="raise").dt.normalize()
    df["harga"] = pd.to_numeric(df["harga"], errors="raise").astype(float)
    if df["tanggal"].duplicated().any():
        raise ValueError(f"Tanggal duplikat pada riwayat {commodity}-{province}.")
    if df.isna().any().any() or (df["harga"] <= 0).any():
        raise ValueError(f"Harga kosong/<=0 pada riwayat {commodity}-{province}.")
    return df.sort_values("tanggal").reset_index(drop=True)


def build_live_panel(
    observed: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    """Assemble 60 observed series into a validated continuous daily panel.

    Calendar spans the common window [max first date, min last date] so all
    series share one basis date; gaps inside a series are forward-filled
    from the past only and marked ``is_observed=False``.
    """
    expected = {(c, p) for c in COMMODITY_SLUGS for p in JAVA_PROVINCES}
    if set(observed) != expected:
        raise ValueError(
            f"Deret live harus tepat 60. Hilang: {sorted(expected - set(observed))}; "
            f"lebih: {sorted(set(observed) - expected)}."
        )
    start = max(df["tanggal"].min() for df in observed.values())
    end = min(df["tanggal"].max() for df in observed.values())
    if (end - start).days + 1 < MIN_HISTORY_DAYS:
        raise ValueError(
            f"Jendela bersama {start.date()}..{end.date()} kurang dari "
            f"{MIN_HISTORY_DAYS} hari kalender."
        )
    calendar = pd.date_range(start, end, freq="D")
    parts: list[pd.DataFrame] = []
    for (commodity, province), df in sorted(observed.items()):
        series = df.set_index("tanggal")["harga"].sort_index()
        # Seed forward-fill with the last observation at/before window start.
        prior = series.loc[series.index <= start]
        if prior.empty:
            raise ValueError(f"Tidak ada observasi awal untuk {commodity}-{province}.")
        window = series.reindex(calendar)
        is_observed = window.notna()
        filled = window.ffill()
        if pd.isna(filled.iloc[0]):
            filled.iloc[0] = prior.iloc[-1]
            filled = filled.ffill()
        if filled.isna().any():
            raise ValueError(f"NaN setelah forward-fill pada {commodity}-{province}.")
        parts.append(
            pd.DataFrame(
                {
                    "date": calendar,
                    "commodity": commodity,
                    "province": province,
                    "price": filled.to_numpy(dtype=float),
                    "is_observed": is_observed.to_numpy(dtype=bool),
                }
            )
        )
    return validate_panel_input(pd.concat(parts, ignore_index=True))


def fetch_live_panel(
    base_url: str = API_BASE_URL,
    days: int = HISTORY_DAYS,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    getter: Getter | None = None,
    delay_sec: float = REQUEST_DELAY_SEC,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fetch 90-day history for all 60 series; return (panel, fetch metadata)."""
    get = getter or _http_get_json
    observed: dict[tuple[str, str], pd.DataFrame] = {}
    meta: dict[str, object] = {
        "api_base_url": base_url,
        "history_days_requested": days,
        "sumber": SOURCE_ATTRIBUTION,
        "disclaimer": DISCLAIMER_SHORT,
        "commodity_mapping_assumption": {
            slug: {"api_id": api_id, "api_name": name}
            for slug, (api_id, name) in COMMODITY_API_MAP.items()
        },
        "tanggal_update_api": None,
    }
    cache_payloads: dict[str, dict] = {}
    first = True
    for commodity in COMMODITY_SLUGS:
        api_id, _ = COMMODITY_API_MAP[commodity]
        for province in JAVA_PROVINCES:
            if not first and delay_sec > 0:
                time.sleep(delay_sec)
            first = False
            payload = get(historis_url(base_url, api_id, province, days))
            if meta["tanggal_update_api"] is None:
                meta["tanggal_update_api"] = payload.get("tanggal_update")
            observed[(commodity, province)] = parse_historis_response(
                payload, commodity, province
            )
            cache_payloads[f"{commodity}__{province}"] = payload
    panel = build_live_panel(observed)
    meta["basis_date"] = str(panel["date"].max().date())
    meta["window_start"] = str(panel["date"].min().date())
    meta["n_series"] = 60
    meta["observed_share"] = float(panel["is_observed"].mean())
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        stamp = meta["basis_date"]
        with open(cache_dir / f"api_historis_{stamp}.json", "w", encoding="utf-8") as f:
            json.dump(
                {"metadata": meta, "responses": cache_payloads},
                f, ensure_ascii=False,
            )
        panel.to_csv(cache_dir / f"live_panel_{stamp}.csv", index=False)
    return panel, meta
