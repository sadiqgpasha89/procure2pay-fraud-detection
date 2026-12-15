"""Currency normalisation: every amount that is compared with another amount or with an approval limit is first converted to ONE base currency, at an
approved rate that was effective on the transaction date. Nothing here ever assumes parity.

* ``FxRates``      the approved rate table (a file the treasury feed writes; ``FX_RATES_PATH``): rate = units of base currency per 1 unit of the quote
                   currency, one value per effective date, with the table's source and version. A rate is only valid on or after its effective date (no
                   look-ahead) and only for ``max_age_days`` after it (stale rates are refused, not extrapolated).
* ``Normaliser``   converts an amount; raises ``FxError`` (unsupported currency, missing rate, stale rate, invalid amount) instead of guessing.
* ``Money``        an amount in its ORIGINAL currency next to its base-currency equivalent and the exact rate, rate date, source and version used. This is what
                   is carried into the scoring result, the case dossier and the audit event.
* ``Normalisation`` the per-transaction view (invoice, PO, goods receipt, legal entity, approval limit, mismatch/error flags) that features and rules read, so
                   training and online scoring use exactly the same conversion.
* ``DoaPolicy``    the delegation-of-authority limits, per legal entity, explicitly denominated in the base currency.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from p2p.common.config import get_settings

UNSUPPORTED_CURRENCY, FX_MISSING, FX_STALE, INVALID_AMOUNT = "UNSUPPORTED_CURRENCY", "FX_MISSING", "FX_STALE", "INVALID_AMOUNT"


class FxError(Exception):
    """An amount cannot be normalised. The transaction must be held for manual review; it can never be auto-approved."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


class Money(BaseModel):
    """An amount in its original currency with the evidence of how it was converted to the base currency."""

    amount: float
    currency: str
    base_amount: float
    base_currency: str
    rate: float  # base units per 1 unit of `currency` (1.0 when the amount is already in the base currency)
    rate_date: date | None = None  # effective date of the rate used
    rate_source: str = ""
    rate_version: str = ""

    @property
    def converted(self) -> bool:
        return self.currency != self.base_currency

    def describe(self) -> str:
        if not self.converted:
            return f"{self.amount:,.2f} {self.currency}"
        return (f"{self.amount:,.2f} {self.currency} (≈ {self.base_amount:,.2f} {self.base_currency} at {self.rate:.6g}, "
                f"{self.rate_source} {self.rate_version} effective {self.rate_date})")


class Normalisation(BaseModel):
    """Everything the controls and features need to compare amounts safely, plus the provenance that is stored with the decision."""

    base_currency: str
    legal_entity: str = ""
    approval_limit: float = 0.0  # dual-approval limit for this legal entity, in `base_currency`
    invoice: Money | None = None
    purchase_order: Money | None = None
    goods_receipt: Money | None = None  # goods-receipt values are recorded in the purchase order's currency
    currency_mismatch: bool = False  # PO and invoice are in different currencies
    po_variance: float | None = None  # (invoice - PO) / PO, both in the base currency (economic variance, also shown for mismatched currencies)
    error_code: str | None = None
    error: str | None = None
    fx_source: str = ""
    fx_version: str = ""

    @property
    def ok(self) -> bool:
        return self.error_code is None and self.invoice is not None

    def audit_summary(self) -> dict[str, Any]:
        """Compact, stable form for the audit record."""
        m = self.invoice
        return {"base_currency": self.base_currency, "legal_entity": self.legal_entity, "approval_limit": self.approval_limit,
                "original_amount": m.amount if m else None, "original_currency": m.currency if m else None, "base_amount": m.base_amount if m else None,
                "rate": m.rate if m else None, "rate_date": str(m.rate_date) if m and m.rate_date else None,
                "fx_source": self.fx_source, "fx_version": self.fx_version, "po_currency": self.purchase_order.currency if self.purchase_order else None,
                "currency_mismatch": self.currency_mismatch, "error_code": self.error_code, "error": self.error}


@dataclass(frozen=True)
class DoaPolicy:
    """Delegation of authority: the dual-approval limit per legal entity, explicitly in `currency` (which must be the base currency)."""

    currency: str = "USD"
    limits: dict[str, float] = field(default_factory=lambda: {"*": 50_000.0})  # entity_code → limit; "*" applies to entities not listed

    def limit_for(self, entity_code: str | None) -> float:
        return float(self.limits.get(entity_code or "", self.limits["*"]))


class FxRates:
    def __init__(self, base: str, source: str, version: str, series: dict[str, list[tuple[date, float]]], max_age_days: int, fingerprint: str = ""):
        self.base, self.source, self.version, self.max_age_days, self.fingerprint = base, source, version, max_age_days, fingerprint
        self._series = {c.upper(): sorted(s) for c, s in series.items()}
        self._dates = {c: [d for d, _ in s] for c, s in self._series.items()}

    @classmethod
    def load(cls, path: Path | None, base: str, max_age_days: int) -> FxRates:
        if path is None or not Path(path).is_file():  # no table: only the base currency can be processed; everything else is refused
            return cls(base, "none", "none", {}, max_age_days)
        raw = Path(path).read_bytes()
        doc = json.loads(raw)
        if doc.get("base", base).upper() != base:
            raise ValueError(f"FX table is quoted in {doc.get('base')}, but BASE_CURRENCY is {base}")
        series = {c: [(date.fromisoformat(d), float(r)) for d, r in rows] for c, rows in doc.get("rates", {}).items()}
        for c, rows in series.items():
            if any(r <= 0 or not math.isfinite(r) for _, r in rows):
                raise ValueError(f"FX table has a non-positive rate for {c}")
        return cls(base, str(doc.get("source", "unknown")), str(doc.get("version", "unknown")), series, max_age_days, hashlib.sha256(raw).hexdigest()[:16])

    def rate(self, currency: str, as_of: datetime | date) -> tuple[float, date]:
        d = as_of.date() if isinstance(as_of, datetime) else as_of
        if currency == self.base:
            return 1.0, d
        dates = self._dates.get(currency)
        if not dates:
            raise FxError(FX_MISSING, f"no {currency}/{self.base} rate in the approved FX table ({self.source} {self.version})")
        i = bisect.bisect_right(dates, d) - 1
        if i < 0:
            raise FxError(FX_MISSING, f"no {currency}/{self.base} rate effective on or before {d}")
        age = (d - dates[i]).days
        if age > self.max_age_days:
            raise FxError(FX_STALE, f"the latest {currency}/{self.base} rate ({dates[i]}) is {age} days older than {d}; the limit is {self.max_age_days}")
        return self._series[currency][i][1], dates[i]

    def record(self, currency: str, rate_date: date) -> dict | None:
        """The rate row for an exact effective date, as evidence (re-resolvable and hashable)."""
        for d, r in self._series.get(currency, []):
            if d == rate_date:
                return {"base": self.base, "quote": currency, "rate": r, "effective": str(d), "source": self.source, "version": self.version}
        return None

    def latest(self) -> dict[str, str]:
        return {c: str(s[-1][0]) for c, s in self._series.items() if s}


class Normaliser:
    def __init__(self, rates: FxRates, supported: frozenset[str]):
        self.rates, self.base, self.supported = rates, rates.base, frozenset(c.upper() for c in supported) | {rates.base}

    def money(self, amount: float, currency: str | None, as_of: datetime | date) -> Money:
        ccy = (currency or "").strip().upper()
        if ccy not in self.supported:
            raise FxError(UNSUPPORTED_CURRENCY, f"currency {currency!r} is not supported (supported: {', '.join(sorted(self.supported))})")
        if amount is None or not isinstance(amount, (int, float)) or not math.isfinite(amount):
            raise FxError(INVALID_AMOUNT, f"amount {amount!r} is not a finite number")
        rate, rdate = self.rates.rate(ccy, as_of)
        return Money(amount=float(amount), currency=ccy, base_amount=round(float(amount) * rate, 6), base_currency=self.base, rate=rate,
                     rate_date=rdate if ccy != self.base else None, rate_source=self.rates.source if ccy != self.base else "", rate_version=self.rates.version if ccy != self.base else "")

    def normalise(self, inv, po, gr, doa: DoaPolicy) -> Normalisation:
        """Convert the invoice, its PO and goods receipt at the INVOICE date's rate: PO and invoice are compared at the same instant so the variance measures
        over-billing, not FX drift since the order. Each original amount and currency stays on the record. Any failure is recorded, never papered over."""
        n = Normalisation(base_currency=self.base, legal_entity=getattr(inv, "entity_code", "") or "", approval_limit=doa.limit_for(getattr(inv, "entity_code", None)),
                          fx_source=self.rates.source, fx_version=self.rates.version)
        as_of = inv.invoice_date
        try:
            n.invoice = self.money(inv.total_amount, inv.currency, as_of)
            if po is not None:
                n.purchase_order = self.money(po.amount, po.currency, as_of)
                n.currency_mismatch = n.purchase_order.currency != n.invoice.currency
                if n.purchase_order.base_amount > 0:
                    n.po_variance = round((n.invoice.base_amount - n.purchase_order.base_amount) / n.purchase_order.base_amount, 5)
                if gr is not None:
                    n.goods_receipt = self.money(gr.received_amount, po.currency, as_of)
        except FxError as exc:
            n.error_code, n.error = exc.code, exc.message
        return n

    def to_base(self, amount: float, currency: str | None, as_of: datetime | date) -> float:
        return self.money(amount, currency, as_of).base_amount


def _supported(csv: str) -> frozenset[str]:
    return frozenset(c.strip().upper() for c in csv.split(",") if c.strip())


@lru_cache(maxsize=4)
def _build(path: str, base: str, max_age: int, supported: str) -> Normaliser:
    return Normaliser(FxRates.load(Path(path) if path else None, base, max_age), _supported(supported))


def get_normaliser() -> Normaliser:
    s = get_settings()
    return _build(str(s.fx_rates_path), s.BASE_CURRENCY.upper(), s.FX_MAX_AGE_DAYS, s.SUPPORTED_CURRENCIES)


def get_doa() -> DoaPolicy:
    s = get_settings()
    return s.doa_policy


def clear_caches() -> None:
    _build.cache_clear()


# ── synthetic rate table (development / tests); production points FX_RATES_PATH at the treasury feed's file ────────────────
SYNTH_BASE_RATES = {"EUR": 1.08, "GBP": 1.27, "INR": 0.012, "JPY": 0.0067}


def write_reference_rates(path: Path, start: date = date(2023, 1, 1), end: date = date(2027, 6, 30), base: str = "USD", skip_weekends: bool = True) -> Path:
    """Deterministic daily reference rates (a slow sinusoidal drift around a fixed level, no randomness), written as the file `FxRates.load` reads."""
    from datetime import timedelta
    rates: dict[str, list[list]] = {}
    for ccy, level in SYNTH_BASE_RATES.items():
        rows, d, k = [], start, 0
        while d <= end:
            if not (skip_weekends and d.weekday() >= 5):
                rows.append([str(d), round(level * (1 + 0.03 * math.sin(k / 37.0 + len(ccy))), 6)])
            d, k = d + timedelta(days=1), k + 1
        rates[ccy] = rows
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"base": base, "source": "SYNTH-REFERENCE", "version": "2026.1", "rates": rates}, separators=(",", ":")), encoding="utf-8")
    return path
