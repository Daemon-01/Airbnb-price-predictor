"""
Data preprocessing, feature engineering, currency normalization and pipeline construction module.
"""
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.stats import skew
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

# Default expected features
NUMERICAL_COLS: list[str] = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "beds",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "review_scores_cleanliness",
]

CATEGORICAL_COLS: list[str] = [
    "neighbourhood_group",
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
]

# 0/1 flags derived from the free-text `amenities` list (see ListingFeatureEngineer).
AMENITY_FLAG_COLS: list[str] = [
    "has_pool",
    "has_hot_tub",
    "has_air_conditioning",
    "has_free_parking",
    "has_dedicated_workspace",
]

# Raw source columns the engineer reads at inference time (amenities -> flags/count,
# bathrooms_text -> bathrooms, group fallbacks). They must travel with X into the pipeline.
RAW_EXTRA_COLS: list[str] = ["amenities", "bathrooms_text", "neighbourhood_group_cleansed"]

FEATURE_COLS: list[str] = CATEGORICAL_COLS + NUMERICAL_COLS + RAW_EXTRA_COLS


# =============================================================================
# Currency normalization
# =============================================================================
# NOTE: this operates on the TARGET (price), so it must run on the raw dataframe
# BEFORE train_test_split. It is deliberately NOT a step inside the sklearn
# Pipeline: transformers never see y, so a target transform placed there would
# silently do nothing at fit time and break at predict time.

BASE_CURRENCY = "USD"

# Static fallback table: USD value of 1 unit of each currency.
# !! APPROXIMATE PLACEHOLDERS, not live data. Use FxConverter.from_live() or pass
# !! your own rates for anything you intend to report.
STATIC_USD_PER_UNIT: Dict[str, float] = {
    "USD": 1.0, "EUR": 1.16, "CHF": 1.25, "GBP": 1.33, "INR": 0.0113, "RUB": 0.0125,
    "JPY": 0.0066, "CAD": 0.72, "AUD": 0.65, "NZD": 0.59, "CNY": 0.14, "HKD": 0.128,
    "SGD": 0.78, "SEK": 0.105, "NOK": 0.099, "DKK": 0.155, "PLN": 0.275, "CZK": 0.048,
    "HUF": 0.0030, "RON": 0.23, "BGN": 0.59, "TRY": 0.023, "BRL": 0.18, "MXN": 0.054,
    "ARS": 0.0007, "CLP": 0.00105, "COP": 0.00025, "ZAR": 0.056, "AED": 0.272,
    "ILS": 0.31, "THB": 0.031, "KRW": 0.00072, "TWD": 0.032, "IDR": 0.00006,
    "MYR": 0.24, "PHP": 0.017, "VND": 0.00004, "EGP": 0.02, "MAD": 0.108,
    "ISK": 0.0082, "UAH": 0.024,
}

# Ordered most-specific first, matched against price strings such as "Fr. 372.00", "€1,124.06".
_SYMBOL_TO_ISO = [
    ("US$", "USD"), ("CA$", "CAD"), ("C$", "CAD"), ("AU$", "AUD"), ("A$", "AUD"),
    ("NZ$", "NZD"), ("HK$", "HKD"), ("NT$", "TWD"), ("R$", "BRL"), ("MX$", "MXN"),
    ("S$", "SGD"), ("CHF", "CHF"), ("SFr", "CHF"), ("Fr.", "CHF"), ("€", "EUR"),
    ("£", "GBP"), ("₹", "INR"), ("Rs", "INR"), ("₽", "RUB"), ("руб", "RUB"),
    ("zł", "PLN"), ("Kč", "CZK"), ("Ft", "HUF"), ("lei", "RON"), ("₺", "TRY"),
    ("₩", "KRW"), ("₫", "VND"), ("฿", "THB"), ("₪", "ILS"), ("₱", "PHP"),
    # Ambiguous symbols last; resolved with a country hint when possible.
    ("kr", "SEK"), ("¥", "JPY"), ("$", "USD"),
]
_AMBIGUOUS_SYMBOLS = {
    "kr": {"SEK", "NOK", "DKK", "ISK"},
    "¥": {"JPY", "CNY"},
    "$": {"USD", "CAD", "AUD", "NZD", "MXN", "ARS", "CLP", "COP", "HKD", "SGD", "TWD"},
}

COUNTRY_TO_ISO: Dict[str, str] = {
    "united states": "USD", "canada": "CAD", "australia": "AUD", "new zealand": "NZD",
    "united kingdom": "GBP", "ireland": "EUR", "germany": "EUR", "france": "EUR",
    "spain": "EUR", "italy": "EUR", "portugal": "EUR", "netherlands": "EUR",
    "belgium": "EUR", "austria": "EUR", "greece": "EUR", "finland": "EUR",
    "switzerland": "CHF", "sweden": "SEK", "norway": "NOK", "denmark": "DKK",
    "iceland": "ISK", "poland": "PLN", "czech republic": "CZK", "czechia": "CZK",
    "hungary": "HUF", "romania": "RON", "bulgaria": "BGN", "turkey": "TRY",
    "russia": "RUB", "ukraine": "UAH", "india": "INR", "japan": "JPY", "china": "CNY",
    "hong kong": "HKD", "singapore": "SGD", "taiwan": "TWD", "south korea": "KRW",
    "thailand": "THB", "vietnam": "VND", "indonesia": "IDR", "malaysia": "MYR",
    "philippines": "PHP", "brazil": "BRL", "mexico": "MXN", "argentina": "ARS",
    "chile": "CLP", "colombia": "COP", "south africa": "ZAR",
    "united arab emirates": "AED", "israel": "ILS", "egypt": "EGP", "morocco": "MAD",
}


class FxConverter:
    """Converts amounts from any supported currency into one base currency."""

    def __init__(self, usd_per_unit: Optional[Dict[str, float]] = None, base: str = BASE_CURRENCY):
        self.usd_per_unit = dict(usd_per_unit or STATIC_USD_PER_UNIT)
        self.base = base.upper()
        if self.base not in self.usd_per_unit:
            raise ValueError(f"Base currency {self.base!r} has no rate; supply it in usd_per_unit.")

    @classmethod
    def from_live(cls, base: str = BASE_CURRENCY, timeout: float = 5.0) -> "FxConverter":
        """Fetch ECB-backed rates from frankfurter.dev; fall back to the static table on any failure.
        Currencies the feed lacks (e.g. RUB) keep their static value."""
        import urllib.request
        rates = dict(STATIC_USD_PER_UNIT)
        try:
            url = "https://api.frankfurter.dev/v1/latest?base=USD"
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for ccy, units_per_usd in payload["rates"].items():
                if units_per_usd:
                    rates[ccy] = 1.0 / float(units_per_usd)
            logger.info("FX: loaded live rates dated %s", payload.get("date"))
        except Exception as exc:  # network blocked, API down, schema change...
            logger.warning("FX: live fetch failed (%s); using approximate static rates.", exc)
        return cls(rates, base=base)

    def rate(self, currency: Optional[str]) -> float:
        """Base-currency value of 1 unit of `currency` (NaN if unknown)."""
        if not isinstance(currency, str):
            return np.nan
        usd = self.usd_per_unit.get(currency.upper())
        if usd is None:
            return np.nan
        return usd / self.usd_per_unit[self.base]


def _parse_amount(text) -> float:
    """Parse '€1,124.06', 'Fr. 2,649.40', '1.124,06', '372' ... into a float (NaN on failure)."""
    if text is None:
        return np.nan
    # take the first digit-run so prefixes like "Fr." or "Rs." can't leak a stray '.'
    m = re.search(r"\d[\d.,]*", str(text))
    if not m:
        return np.nan
    s = m.group(0).rstrip(".,")
    if not s:
        return np.nan
    if "," in s and "." in s:
        # whichever separator comes last is the decimal mark
        dec, thou = ("," , ".") if s.rfind(",") > s.rfind(".") else (".", ",")
        s = s.replace(thou, "").replace(dec, ".")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        parts = s.split(sep)
        # a single separator followed by exactly 3 digits is a thousands separator ("1,124")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            s = "".join(parts)
        else:
            s = ".".join(parts)
    try:
        return float(s)
    except ValueError:
        return np.nan


def _country_hint(host_location) -> Optional[str]:
    """'Geneva, Switzerland' -> 'switzerland' (only if we know it)."""
    if not isinstance(host_location, str):
        return None
    tail = host_location.split(",")[-1].strip().lower()
    return tail if tail in COUNTRY_TO_ISO else None


def _detect_currency_from_strings(strings: List[str], country: Optional[str]) -> Optional[str]:
    for s in strings:
        if not isinstance(s, str):
            continue
        # explicit 3-letter ISO code wins (e.g. "CHF 120", "120 EUR")
        for code in re.findall(r"\b([A-Z]{3})\b", s):
            if code in STATIC_USD_PER_UNIT:
                return code
        for token, iso in _SYMBOL_TO_ISO:
            if token in s:
                if token in _AMBIGUOUS_SYMBOLS and country:
                    local = COUNTRY_TO_ISO.get(country)
                    if local in _AMBIGUOUS_SYMBOLS[token]:
                        return local
                return iso
    return None


def _nights_between(checkin, checkout) -> Optional[int]:
    try:
        n = (date.fromisoformat(str(checkin)) - date.fromisoformat(str(checkout))).days
        n = abs(n)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def _extract_nightly_quote(raw_quote, host_location=None):
    """
    From one `price_quote_raw` JSON blob return (nightly_local_price, currency_iso).

    The nightly rate is rebuilt from the 'nightly_subtotal' line item divided by the
    number of nights, which sidesteps two defects in the scraped numeric columns:
      * scaled-wrong prices (e.g. Fr. 124.00 stored as 0.12)
      * long-stay quotes where a monthly total gets divided into a fake nightly price.
    Quotes with no nightly line item (monthly stays) return NaN rather than an invented value.
    """
    if not isinstance(raw_quote, str) or not raw_quote.strip():
        return np.nan, None
    try:
        quote = json.loads(raw_quote).get("quote") or {}
    except (json.JSONDecodeError, AttributeError):
        return np.nan, None

    items = quote.get("raw_price_line_items") or []
    price_strings = [it.get("price_string") for it in items if isinstance(it, dict)]
    price_strings += [it.get("description") for it in items if isinstance(it, dict)]

    iso = quote.get("currency")
    iso = iso.upper() if isinstance(iso, str) and iso.upper() in STATIC_USD_PER_UNIT else None
    if iso is None:
        iso = _detect_currency_from_strings(price_strings, _country_hint(host_location))

    nights = _nights_between(quote.get("requested_checkin_date"), quote.get("requested_checkout_date"))
    for it in items:
        if isinstance(it, dict) and it.get("item_type") == "nightly_subtotal":
            amount = _parse_amount(it.get("amount")) if it.get("amount") else _parse_amount(it.get("price_string"))
            n = nights
            if n is None:  # language-independent date diff failed -> try "3 nights x ..."
                m = re.match(r"\s*(\d+)", str(it.get("description", "")))
                n = int(m.group(1)) if m else None
            if n and not np.isnan(amount):
                return amount / n, iso
    return np.nan, iso


def normalize_price_currency(
    df: pd.DataFrame,
    base_currency: str = BASE_CURRENCY,
    fx: Optional[FxConverter] = None,
    default_currency: Optional[str] = None,
    price_col: str = "price",
    quote_col: str = "price_quote_raw",
    host_location_col: str = "host_location",
) -> pd.DataFrame:
    """
    Return a copy of `df` where `price_col` is nightly price in `base_currency`.

    Adds: price_original (untouched input), currency (ISO per row),
          price_local (nightly, in `currency`), fx_rate (base per 1 local unit).

    Currency resolution order per row:
      1. ISO code inside the quote JSON            (most reliable)
      2. ISO code / symbol in the quote's price strings (country-aware for $, kr, ¥)
      3. country of host_location                  (weak fallback)
      4. `default_currency` argument               (explicit last resort)
    The '$' that Inside Airbnb puts in the `price` column is NEVER trusted as a currency signal
    when a quote column exists.

    If no quote column exists (e.g. the synthetic dataset), `price_col` is parsed as-is and the
    currency comes from a symbol in the string, else `default_currency`, else the base currency.
    """
    out = df.copy()
    fx = fx or FxConverter(base=base_currency)
    if fx.base != base_currency.upper():
        raise ValueError("fx.base and base_currency disagree.")
    if price_col in out.columns:
        out["price_original"] = out[price_col]

    if quote_col in out.columns:
        hosts = out[host_location_col] if host_location_col in out.columns else pd.Series(None, index=out.index)
        parsed = [_extract_nightly_quote(q, h) for q, h in zip(out[quote_col], hosts)]
        out["price_local"] = [p[0] for p in parsed]
        out["currency"] = [p[1] for p in parsed]
        # rows whose currency could not be read from the quote
        missing = out["currency"].isna() & out["price_local"].notna()
        if missing.any():
            by_country = hosts[missing].map(lambda h: COUNTRY_TO_ISO.get(_country_hint(h) or "", None))
            out.loc[missing, "currency"] = by_country
            still = out["currency"].isna() & out["price_local"].notna()
            if default_currency:
                out.loc[still, "currency"] = default_currency.upper()
    else:
        raw = out[price_col].astype(str) if price_col in out.columns else pd.Series("", index=out.index)
        out["price_local"] = raw.map(_parse_amount)
        detected = raw.map(lambda s: _detect_currency_from_strings([s], None))
        out["currency"] = detected.fillna((default_currency or base_currency).upper())

    out["fx_rate"] = out["currency"].map(fx.rate)
    unknown = sorted(set(out.loc[out["fx_rate"].isna() & out["price_local"].notna(), "currency"].dropna()))
    if unknown:
        logger.warning("No FX rate for %s; those rows get NaN price and are dropped downstream.", unknown)
    out[price_col] = out["price_local"] * out["fx_rate"]

    n_total, n_ok = len(out), int(out[price_col].notna().sum())
    logger.info("Currency normalization -> %s: %d/%d rows priced. Mix: %s",
                base_currency, n_ok, n_total, out["currency"].value_counts(dropna=False).to_dict())
    return out


# =============================================================================
# Feature engineering
# =============================================================================
def standardize_raw_listings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stateless, row-level cleanup that must behave identically at train and serve time.

    * `neighbourhood_group`: filled ROW BY ROW from the first non-null of
      neighbourhood_group -> neighbourhood_group_cleansed -> neighbourhood_cleansed ->
      neighbourhood -> "Unknown". Row-wise (not column-wise) so a city whose group column is
      empty (Geneva) is not wiped out just because another city (Berlin) has it populated.
    * `bathrooms`: filled from the number inside `bathrooms_text` ("1.5 baths") when missing.

    Idempotent (only fills gaps), so it is safe to call again inside the model.
    """
    out = df.copy()

    grp = pd.Series(np.nan, index=out.index, dtype=object)
    for col in ("neighbourhood_group", "neighbourhood_group_cleansed",
                "neighbourhood_cleansed", "neighbourhood"):
        if col in out.columns:
            grp = grp.fillna(out[col])
    out["neighbourhood_group"] = grp.fillna("Unknown")

    if "bathrooms_text" in out.columns:
        extracted = out["bathrooms_text"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0].astype(float)
        out["bathrooms"] = out["bathrooms"].fillna(extracted) if "bathrooms" in out.columns else extracted
    return out


# Matched per amenity item (lower-cased), so "Pool table" cannot trigger has_pool and
# "Paid parking off premises" cannot trigger has_free_parking.
_AMENITY_PATTERNS: Dict[str, "re.Pattern[str]"] = {
    # swimming pool, but not "pool table" / "pool toys" / "pool towels"
    "has_pool": re.compile(r"\b(pool|piscine|piscina|schwimmbad)\b(?!\s*(table|toy|towel))"),
    "has_hot_tub": re.compile(r"hot\s?tub|jacuzzi"),
    # "Air conditioning", "Central air conditioning", "Portable air conditioning",
    # "AC - split type ductless system", "Window AC unit", plus a few non-English labels
    "has_air_conditioning": re.compile(
        r"air[\s-]?conditioning|central air|\bac\b|\ba/c\b|aircon|klimaanlage|climatisation|aire acondicionado"
    ),
    # "Free parking on premises", "Free street parking", "Free driveway parking", ...
    "has_free_parking": re.compile(r"\bfree\b.*\b(parking|garage|carport|driveway)\b"),
    # "Dedicated workspace" (current label) and "Laptop-friendly workspace" (older label)
    "has_dedicated_workspace": re.compile(r"workspace|work space|laptop[\s-]?friendly"),
}


def _parse_amenities(raw) -> List[str]:
    """`'["Wifi", "Pool", ...]'` (or a real list) -> ['wifi', 'pool', ...]; [] when missing."""
    items = None
    if isinstance(raw, (list, tuple, set)):
        items = list(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            items = parsed if isinstance(parsed, list) else None
        except (json.JSONDecodeError, ValueError):
            items = None
        if items is None:  # not valid JSON -> crude split on commas
            items = raw.strip().strip("[]{}").split(",")
    if not items:
        return []
    return [str(a).strip().strip("\"'").lower() for a in items if a and str(a).strip()]


def add_amenity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds `amenities_count` and the AMENITY_FLAG_COLS 0/1 flags (0 when amenities are missing)."""
    out = df.copy()
    if "amenities" in out.columns:
        parsed = out["amenities"].map(_parse_amenities)
    else:
        parsed = pd.Series([[]] * len(out), index=out.index, dtype=object)
    out["amenities_count"] = parsed.map(len)
    for col, pattern in _AMENITY_PATTERNS.items():
        out[col] = parsed.map(lambda items, p=pattern: int(any(p.search(a) for a in items)))
    return out


class ListingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer to add domain-specific Airbnb features, with dynamic city-based imputation."""

    def __init__(self):
        self.city_stats_ = {}
        self.overall_medians_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        X = standardize_raw_listings(X)
        # Calculate city-specific centers and median availability
        self.city_stats_ = X.groupby("neighbourhood_group")[["latitude", "longitude"]].median().to_dict('index')
        # Calculate overall median as fallback
        self.overall_medians_ = X[["latitude", "longitude"]].median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = standardize_raw_listings(X)

        # 1. Fill missing lat/lon per city (neighbourhood_group)
        for ng, center in self.city_stats_.items():
            mask = (df["neighbourhood_group"] == ng)
            df.loc[mask & df["latitude"].isna(), "latitude"] = center["latitude"]
            df.loc[mask & df["longitude"].isna(), "longitude"] = center["longitude"]

        # Fallback for completely unknown/missing neighbourhood_group
        df["latitude"] = df["latitude"].fillna(self.overall_medians_["latitude"])
        df["longitude"] = df["longitude"].fillna(self.overall_medians_["longitude"])

        # 2. Compute dist_to_center per group (using city-specific median as center)
        df["dist_to_center"] = np.nan
        for ng, center in self.city_stats_.items():
            mask = (df["neighbourhood_group"] == ng)
            df.loc[mask, "dist_to_center"] = np.sqrt(
                (df.loc[mask, "latitude"] - center["latitude"]) ** 2 +
                (df.loc[mask, "longitude"] - center["longitude"]) ** 2
            )
        # Fallback dist_to_center
        df["dist_to_center"] = df["dist_to_center"].fillna(0.0)

        # Capacity metrics
        if "accommodates" in df.columns and "bedrooms" in df.columns:
            # Add small epsilon to prevent division by zero
            df["guests_per_bedroom"] = df["accommodates"] / (df["bedrooms"].clip(lower=1))
        else:
            df["guests_per_bedroom"] = 1.0

        # Availability ratio in a year (0 to 1)
        if "availability_365" in df.columns:
            df["availability_ratio"] = df["availability_365"] / 365.0
        else:
            df["availability_ratio"] = np.nan  # Will be imputed by pipeline imputer

        # Minimum booking commitment flag
        if "minimum_nights" in df.columns:
            df["is_long_term"] = (df["minimum_nights"] >= 30).astype(int)
        else:
            df["is_long_term"] = 0

        # Amenities: total count + has_pool / has_hot_tub / has_air_conditioning /
        # has_free_parking / has_dedicated_workspace flags
        df = add_amenity_features(df)

        return df


class SkewedFeatureLogTransformer(BaseEstimator, TransformerMixin):
    """
    Applies log1p to the right-skewed, non-negative columns it finds AT FIT TIME.

    The skew decision is learned from the training fold only, so there is no leakage and
    the same columns are transformed at predict time. Columns that go negative (lat/lon),
    are constant, or are not skewed past `skew_threshold` pass through untouched.
    Runs on a numpy array, i.e. after imputation, inside the ColumnTransformer.
    """

    def __init__(self, skew_threshold: float = 0.75):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        mask = np.zeros(X.shape[1], dtype=bool)
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[~np.isnan(col)]
            if col.size < 3 or col.min() < 0 or np.ptp(col) == 0:
                continue
            mask[j] = skew(col) > self.skew_threshold
        self.log_mask_ = mask
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        if self.log_mask_.any():
            # clip guards against a negative value showing up at inference time
            X[:, self.log_mask_] = np.log1p(np.clip(X[:, self.log_mask_], 0, None))
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(
            [f"log1p({n})" if m else n for n, m in zip(input_features, self.log_mask_)], dtype=object
        )


def build_preprocessor_pipeline() -> Pipeline:
    """Builds a scikit-learn preprocessing ColumnTransformer pipeline."""
    # Numerical transformation pipeline
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("log_skewed", SkewedFeatureLogTransformer(skew_threshold=0.75)),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical transformation pipeline
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # Combined preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                NUMERICAL_COLS + ["dist_to_center", "guests_per_bedroom", "availability_ratio", "is_long_term", "amenities_count"],
            ),
            # 0/1 flags: no imputing / log / scaling needed
            ("amenity_flags", "passthrough", AMENITY_FLAG_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    # Full preprocessing pipeline including custom feature engineering
    full_pipeline = Pipeline(
        steps=[
            ("engineer", ListingFeatureEngineer()),
            ("preprocessor", preprocessor),
        ]
    )

    return full_pipeline


def build_model_pipeline(regressor) -> TransformedTargetRegressor:
    """
    Preprocessing + `regressor`, trained on log1p(price) and predicting in ORIGINAL price units.

    TransformedTargetRegressor applies log1p to y inside fit() and expm1 to the output of
    predict(), so callers (train script, API) never touch the log scale and cannot forget
    to invert it. Fitting on log1p(price) means squared error penalises RELATIVE error,
    so a handful of 5,000/night listings no longer dominate the loss.
    """
    inner = Pipeline(
        steps=[
            ("preprocessing", build_preprocessor_pipeline()),
            ("model", regressor),
        ]
    )
    return TransformedTargetRegressor(
        regressor=inner, func=np.log1p, inverse_func=np.expm1, check_inverse=True
    )

# =============================================================================
# Data loading and row-level cleaning (runs BEFORE train_test_split, never at serve time)
# =============================================================================
def generate_synthetic_airbnb_data(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Generates realistic synthetic Airbnb listing data (fallback when no CSVs are present)."""
    np.random.seed(random_state)

    neighbourhood_groups = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    room_types = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]

    ng_probs = [0.45, 0.35, 0.12, 0.05, 0.03]
    rt_probs = [0.55, 0.40, 0.03, 0.02]

    ng_choice = np.random.choice(neighbourhood_groups, size=n_samples, p=ng_probs)
    rt_choice = np.random.choice(room_types, size=n_samples, p=rt_probs)

    lat_center = {"Manhattan": 40.7831, "Brooklyn": 40.6782, "Queens": 40.7282, "Bronx": 40.8448, "Staten Island": 40.5795}
    lon_center = {"Manhattan": -73.9712, "Brooklyn": -73.9442, "Queens": -73.7949, "Bronx": -73.8648, "Staten Island": -74.1502}

    lats = [lat_center[ng] + np.random.normal(0, 0.02) for ng in ng_choice]
    lons = [lon_center[ng] + np.random.normal(0, 0.02) for ng in ng_choice]

    accommodates = np.random.choice([1, 2, 3, 4, 5, 6, 8, 10], size=n_samples, p=[0.15, 0.35, 0.15, 0.20, 0.05, 0.05, 0.03, 0.02])
    bedrooms = np.maximum(1, np.round(accommodates / 2 + np.random.choice([-1, 0, 1], size=n_samples, p=[0.2, 0.7, 0.1]))).astype(int)
    bathrooms = np.maximum(1.0, np.round(bedrooms * 0.75 + np.random.choice([0, 0.5, 1.0], size=n_samples, p=[0.6, 0.3, 0.1]) * 2) / 2)

    minimum_nights = np.random.choice([1, 2, 3, 5, 7, 14, 30], size=n_samples, p=[0.30, 0.30, 0.20, 0.08, 0.05, 0.04, 0.03])
    number_of_reviews = np.random.exponential(scale=25, size=n_samples).astype(int)
    reviews_per_month = np.round(np.clip(number_of_reviews / 12 + np.random.normal(0, 0.5, size=n_samples), 0.05, 12.0), 2)
    calculated_host_listings_count = np.random.choice([1, 2, 3, 4, 8, 15, 30], size=n_samples, p=[0.60, 0.20, 0.08, 0.05, 0.04, 0.02, 0.01])
    availability_365 = np.random.randint(0, 366, size=n_samples)

    base_price = 50.0
    ng_multiplier = {"Manhattan": 1.7, "Brooklyn": 1.3, "Queens": 1.0, "Bronx": 0.8, "Staten Island": 0.75}
    rt_multiplier = {"Entire home/apt": 1.6, "Hotel room": 1.5, "Private room": 0.85, "Shared room": 0.45}

    price = []
    for i in range(n_samples):
        p = (
            base_price
            + accommodates[i] * 32.0
            + bedrooms[i] * 45.0
            + bathrooms[i] * 25.0
            + (availability_365[i] / 365.0) * 15.0
            - np.log1p(minimum_nights[i]) * 8.0
        )
        p *= ng_multiplier[ng_choice[i]]
        p *= rt_multiplier[rt_choice[i]]
        p += np.random.normal(0, p * 0.15)
        p = max(25.0, round(p, 2))
        price.append(p)

    return pd.DataFrame({
        "neighbourhood_group": ng_choice,
        "room_type": rt_choice,
        "latitude": lats,
        "longitude": lons,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count": calculated_host_listings_count,
        "availability_365": availability_365,
        "price": price,
    })


def _load_one_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    # City label: used for outlier segments, stratified splitting and per-city metrics,
    # NOT as a model feature.
    if "host_location" in df.columns and df["host_location"].notna().any():
        city = df["host_location"].dropna().astype(str).str.split(",").str[0].str.strip().mode()
        df["city"] = city.iloc[0] if len(city) else path.stem
    else:
        df["city"] = path.stem
    return df


def load_listings(raw_dir: Path, synthetic_samples: int = 3000) -> pd.DataFrame:
    """Concatenate every CSV in `raw_dir`; if there are none, generate and save a synthetic set."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(raw_dir.glob("*.csv"))
    if csv_files:
        logger.info("Loading %d files from %s", len(csv_files), raw_dir)
        return pd.concat([_load_one_csv(f) for f in csv_files], ignore_index=True)

    logger.info("No raw CSVs found; generating a synthetic Airbnb dataset.")
    df = generate_synthetic_airbnb_data(n_samples=synthetic_samples)
    df.to_csv(raw_dir / "listings.csv", index=False)
    df["city"] = "Synthetic"
    return df


# -----------------------------------------------------------------------------
# Low-price outlier detection
# -----------------------------------------------------------------------------
# Only the LOW tail is ever removed. A $4,000/night villa in Geneva or a penthouse in a
# cheap market is a real listing; a $0.40/night "entire home" is a scrape/entry error
# (placeholder prices, monthly rate typed as nightly, wrong decimal scale, ...).
#
# A price is "too low" only relative to COMPARABLE listings, so it is judged inside the
# narrowest segment that still has enough listings to estimate a typical price:
#   city x area x room_type x capacity  ->  city x area x room_type  ->  city x room_type  ->  city
# On log(price), a listing is flagged when it sits more than `low_z` robust standard
# deviations (median/MAD based, so the outliers themselves cannot inflate the yardstick)
# BELOW its segment median. There is also a currency-normalised absolute floor that
# catches the "price is basically zero" rows regardless of segment.
MIN_PRICE_USD = 5.0        # hard floor, in base currency per night
LOW_Z_THRESHOLD = 3.5      # robust z below which a price is "too low" for its segment
MAD_FLOOR = 0.20           # min spread (log units) so very uniform segments don't over-flag
MIN_SEGMENT_SIZE = 30      # listings needed in a segment to trust its median/MAD

_SEGMENT_LEVELS = [
    ["city", "area", "room", "cap"],
    ["city", "area", "room"],
    ["city", "room"],
    ["city"],
]


def flag_low_price_outliers(
    df: pd.DataFrame,
    price_col: str = "price",
    min_price: float = MIN_PRICE_USD,
    low_z: float = LOW_Z_THRESHOLD,
    mad_floor: float = MAD_FLOOR,
    min_segment_size: int = MIN_SEGMENT_SIZE,
) -> pd.DataFrame:
    """
    Audit table (same index as `df`) with columns:
      is_outlier, outlier_reason ('below_hard_floor' | 'low_for_segment' | ''),
      segment_level (0 = finest, -1 = no usable segment), segment_n,
      segment_median_price, robust_z.
    Expects `price_col` already in the base currency (run normalize_price_currency first).
    """
    price = pd.to_numeric(df[price_col], errors="coerce")
    n = len(df)

    def col_or(name: str, fill: str) -> pd.Series:
        return df[name].fillna(fill).astype(str) if name in df.columns else pd.Series(fill, index=df.index)

    capacity = pd.to_numeric(df["accommodates"], errors="coerce") if "accommodates" in df.columns \
        else pd.Series(np.nan, index=df.index)
    keys = pd.DataFrame({
        "city": col_or("city", "all"),
        "area": col_or("neighbourhood_group", "Unknown"),
        "room": col_or("room_type", "Unknown"),
        "cap": pd.cut(capacity, [0, 1, 2, 4, np.inf], labels=["1", "2", "3-4", "5+"]).astype(object).fillna("NA"),
    }, index=df.index)

    hard_floor = price < min_price
    usable = price.notna() & (price >= min_price)   # hard-floor rows never pollute segment stats
    logp = np.log(price.where(usable))

    seg_median = pd.Series(np.nan, index=df.index)
    seg_mad = pd.Series(np.nan, index=df.index)
    seg_n = pd.Series(0, index=df.index, dtype=int)
    seg_level = pd.Series(-1, index=df.index, dtype=int)

    sub = keys[usable].assign(lp=logp[usable])
    # coarse -> fine: a finer level overwrites the coarser one wherever it has enough listings
    for level in reversed(range(len(_SEGMENT_LEVELS))):
        cols = _SEGMENT_LEVELS[level]
        grouped = sub.groupby(cols)["lp"]
        med = grouped.transform("median")
        size = grouped.transform("size")
        mad = (sub["lp"] - med).abs().groupby([sub[c] for c in cols]).transform("median")
        ok = size >= min_segment_size
        idx = ok.index[ok]
        seg_median.loc[idx] = med[ok]
        seg_mad.loc[idx] = mad[ok]
        seg_n.loc[idx] = size[ok]
        seg_level.loc[idx] = level

    sigma = 1.4826 * seg_mad.clip(lower=mad_floor)
    robust_z = (logp - seg_median) / sigma
    low_for_segment = usable & (robust_z < -low_z)

    reason = pd.Series("", index=df.index, dtype=object)
    reason[low_for_segment] = "low_for_segment"
    reason[hard_floor] = "below_hard_floor"

    return pd.DataFrame({
        "is_outlier": hard_floor | low_for_segment,
        "outlier_reason": reason,
        "segment_level": seg_level,
        "segment_n": seg_n,
        "segment_median_price": np.exp(seg_median).round(2),
        "robust_z": robust_z.round(2),
    }, index=df.index)


def ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add any model input column the source data lacks (e.g. synthetic data has no `beds`) as NaN."""
    out = df.copy()
    for col in FEATURE_COLS:
        if col not in out.columns:
            out[col] = np.nan
    return out


def prepare_training_data(
    raw_dir: Path,
    base_currency: str = BASE_CURRENCY,
    use_live_fx: bool = True,
    remove_low_price_outliers: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Raw CSVs -> (clean_df, removed_df).

    Steps: load -> standardize_raw_listings -> currency normalisation -> drop missing/<=0
    prices -> remove LOW-price outliers. High prices are deliberately kept.
    `removed_df` carries the audit columns from flag_low_price_outliers for manual review.
    """
    df = load_listings(raw_dir)
    df = standardize_raw_listings(df)

    fx = FxConverter.from_live(base=base_currency) if use_live_fx else FxConverter(base=base_currency)
    df = normalize_price_currency(df, base_currency=base_currency, fx=fx, default_currency=base_currency)

    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0].copy()

    if not remove_low_price_outliers:
        return ensure_feature_columns(df), df.iloc[0:0].copy()

    audit = flag_low_price_outliers(df)
    removed = df[audit["is_outlier"]].join(audit.drop(columns="is_outlier"))
    clean = df[~audit["is_outlier"]].copy()
    logger.info("Low-price outliers removed: %d of %d (%s)", len(removed), len(df),
                removed["outlier_reason"].value_counts().to_dict())
    return ensure_feature_columns(clean), removed