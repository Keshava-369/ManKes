"""Loading a time-ordered series, and the classic forecasting models (statsmodels, Prophet)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import (SEED, DataError, Param, guess_column, library, looks_like_dates, parse_dates, read_table,
                   register)

SERIES = (Param("value", "Number column", None, "column"), Param("date", "Date column (optional)", None, "column"))
FORECAST = SERIES + (Param("season", "Season length (0 = from the dates)", 0, "int", low=0, high=1000),
                     Param("horizon", "Steps to forecast (0 = choose for me)", 0, "int", low=0, high=1000))


def load_series(ctx, minimum=24) -> tuple[pd.Series, str | None]:
    """The values in time order, evenly spaced. Returns (series, pandas frequency or None)."""
    df = read_table(ctx.files["data"])
    date = ctx.options.get("date")
    if not date:
        date = next((c for c in df.columns if looks_like_dates(df[c])), None)
    elif date not in df.columns:
        raise DataError(f"There is no column called '{date}'.")
    value = ctx.options.get("value")
    if not value:
        label = ctx.options.get("label")
        value = next((c for c in df.columns if c not in (date, label) and pd.api.types.is_numeric_dtype(df[c])), None)
    if not value or value not in df.columns:
        raise DataError("Choose the number column that changes over time.")
    y = pd.to_numeric(df[value], errors="coerce")
    if y.notna().mean() < 0.8:
        raise DataError(f"'{value}' is not mostly numbers.")
    freq = None
    if date:
        when = parse_dates(df[date])
        if when.notna().mean() < 0.9:
            raise DataError(f"'{date}' could not be read as dates.")
        s = pd.Series(y.to_numpy(float), index=when)[when.notna().to_numpy()].sort_index()
        if s.index.duplicated().any():
            ctx.note("Several rows have the same date: their average was used.")
            s = s.groupby(level=0).mean()
        if len(s) > 3:
            freq = pd.infer_freq(s.index)
            if freq is None:
                step = s.index.to_series().diff().median()
                days = step.total_seconds() / 86400
                freq = "MS" if 27 <= days <= 32 else "QS" if 85 <= days <= 95 else "YS" if 350 <= days <= 380 else None
                if freq is None and days > 0:
                    freq = pd.tseries.frequencies.to_offset(step).freqstr
                even = s.resample(freq).mean() if freq else s
                if freq and len(even) <= 3 * len(s):
                    ctx.note(f"The dates are uneven: values were put on a regular {freq} calendar and gaps filled.")
                    s = even
                else:
                    freq = None
    else:
        s = pd.Series(y.to_numpy(float))
        ctx.note("No date column: the rows are taken to be in time order, equally spaced.")
    if s.isna().any():
        ctx.note(f"{int(s.isna().sum())} missing values were filled from their neighbours.")
        s = s.interpolate(limit_direction="both")
    if len(s) < minimum:
        raise DataError(f"This needs at least {minimum} time points; the file has {len(s)}.")
    if s.nunique() < 3:
        raise DataError("The series hardly changes; there is nothing to learn.")
    s.name = value
    return s, freq


def season_length(ctx, freq, n) -> int:
    given = ctx.opt("season")
    if given:
        return given
    f = (freq or "").upper().lstrip("0123456789")
    for start, value in (("MS", 12), ("ME", 12), ("M", 12), ("QS", 4), ("QE", 4), ("Q", 4), ("W", 52), ("D", 7),
                         ("B", 5), ("H", 24), ("YS", 1), ("YE", 1)):
        if f.startswith(start):
            return value
    return 12 if n >= 36 else 1


def horizon_of(ctx, n, season) -> int:
    h = ctx.opt("horizon") or min(max(season, n // 10, 5), n // 4)
    if h < 1 or h > n // 2:
        raise DataError(f"The forecast length must be between 1 and {n // 2} for this series.")
    return h


def evaluate_forecast(ctx, actual, forecast, train, season):
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    if not np.isfinite(forecast).all():
        raise DataError("The model did not give usable numbers for this series. Try other settings.")
    error = actual - forecast
    ctx.metric("MAE", float(np.abs(error).mean()), "typical miss on the held-out end of the series")
    ctx.metric("RMSE", float(np.sqrt((error ** 2).mean())))
    if (np.abs(actual) > 1e-9).all():
        ctx.metric("MAPE %", float(np.mean(np.abs(error / actual)) * 100))
    m = season if 1 < season <= len(train) else 1
    naive = np.resize(np.asarray(train, float)[-m:], len(actual))
    ctx.metric("MAE of simply repeating the past", float(np.abs(actual - naive).mean()),
               f"the last {'season' if m > 1 else 'value'} repeated; a useful model beats this")


def index_after(s: pd.Series, freq, h):
    if freq and isinstance(s.index, pd.DatetimeIndex):
        return pd.date_range(s.index[-1], periods=h + 1, freq=freq)[1:]
    if isinstance(s.index, pd.DatetimeIndex):
        step = s.index.to_series().diff().median()
        return pd.DatetimeIndex([s.index[-1] + step * (i + 1) for i in range(h)])
    return pd.RangeIndex(len(s), len(s) + h)


def report_forecast(ctx, s, freq, h, fit_forecast):
    """fit_forecast(train_series, steps) -> (forecast array, model). Scored on the last h points."""
    train, test = s.iloc[:-h], s.iloc[-h:]
    season = season_length(ctx, freq, len(s))
    ctx.progress(0.25, "Fitting the model")
    guess, _ = fit_forecast(train, h)
    evaluate_forecast(ctx, test, guess, train, season)
    ctx.progress(0.65, "Forecasting the future")
    future, model = fit_forecast(s, h)
    when = index_after(s, freq, h)
    table = pd.DataFrame({"time": when.astype(str), "forecast": np.round(future, 6)})
    ctx.save_csv("forecast.csv", table)
    ctx.table("Forecast of the next steps", table, rows=24)
    ctx.save_csv("test_forecast.csv", pd.DataFrame({"time": test.index.astype(str), "actual": test.to_numpy(),
                                                    "forecast": np.asarray(guess, float)}))
    n = len(s)
    shown = max(0, n - 300)
    ctx.lines("The series, the test forecast and the future", {
        "actual": zip(range(shown, n), s.iloc[shown:]), "forecast of the test part": zip(range(n - h, n), guess),
        "future": zip(range(n, n + h), future)}, "time step", s.name)
    ctx.metric("Points: fitted / held out", f"{len(train):,} / {h}")
    if model is not None:
        ctx.save_model(model)


def differences_needed(y) -> int:
    from statsmodels.tsa.stattools import adfuller
    y = np.asarray(y, float)
    for d in range(3):
        try:
            if len(y) < 12 or adfuller(y)[1] < 0.05:
                return d
        except ValueError:
            return d
        y = np.diff(y)
    return 2


def limit(ctx, s, most=5000):
    if len(s) > most:
        ctx.note(f"Used the latest {most:,} points; fitting on more is very slow.")
        return s.iloc[-most:]
    return s


@register("arima", "ARIMA", "Time series", "sequence", params=FORECAST,
          note="Uses recent values and recent errors. No season (statsmodels).")
def arima(ctx):
    from statsmodels.tsa.arima.model import ARIMA
    s, freq = load_series(ctx)
    s = limit(ctx, s)
    h = horizon_of(ctx, len(s), season_length(ctx, freq, len(s)))
    d = differences_needed(s.iloc[:-h])
    orders = {}

    def fit_forecast(train, steps):
        y = train.to_numpy(float)
        if "best" not in orders:
            tried = []
            for p in range(4):
                for q in range(4):
                    try:
                        res = ARIMA(y, order=(p, d, q), trend="t" if d == 1 else None).fit()
                        if np.isfinite(res.aic):
                            tried.append((res.aic, p, q))
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                ctx.progress(0.25 + 0.08 * p, "Choosing the order")
            if not tried:
                raise DataError("ARIMA could not be fitted to this series.")
            _, p, q = min(tried)
            orders["best"] = (p, d, q)
        res = ARIMA(y, order=orders["best"], trend="t" if d == 1 else None).fit()
        return np.asarray(res.forecast(steps)), res
    report_forecast(ctx, s, freq, h, fit_forecast)
    ctx.metric("Order (p, d, q)", str(orders["best"]), "chosen by AIC on the fitted part")


@register("sarima", "SARIMA", "Time series", "sequence", params=FORECAST,
          note="ARIMA with a repeating season (statsmodels SARIMAX).")
def sarima(ctx):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    s, freq = load_series(ctx)
    s = limit(ctx, s, 3000)
    m = season_length(ctx, freq, len(s))
    if m < 2 or m > 400:
        raise DataError("SARIMA needs a season of 2 to 400 steps. Set 'Season length', or use ARIMA.")
    h = horizon_of(ctx, len(s), m)
    if len(s) - h < 2 * m + 10:
        raise DataError(f"SARIMA needs at least two full seasons to fit ({2 * m + 10 + h} points).")
    d = differences_needed(s.iloc[:-h])
    d = min(d, 1)
    best: dict = {}

    def fit(y, order, seasonal):
        return SARIMAX(y, order=order, seasonal_order=seasonal, enforce_stationarity=False,
                       enforce_invertibility=False).fit(disp=False, maxiter=100)

    def fit_forecast(train, steps):
        y = train.to_numpy(float)
        if "best" not in best:
            tried = []
            grid = [(p, q, P, Q) for p in (0, 1, 2) for q in (0, 1) for P in (0, 1) for Q in (0, 1)]
            for i, (p, q, P, Q) in enumerate(grid):
                try:
                    res = fit(y, (p, d, q), (P, 1, Q, m))
                    if np.isfinite(res.aic):
                        tried.append((res.aic, (p, d, q), (P, 1, Q, m)))
                except (ValueError, np.linalg.LinAlgError):
                    continue
                ctx.progress(0.25 + 0.35 * i / len(grid), "Choosing the order")
            if not tried:
                raise DataError("SARIMA could not be fitted to this series.")
            best["best"] = min(tried)[1:]
        res = fit(y, *best["best"])
        return np.asarray(res.forecast(steps)), res
    report_forecast(ctx, s, freq, h, fit_forecast)
    ctx.metric("Order / season", f"{best['best'][0]} x {best['best'][1]}", "chosen by AIC on the fitted part")


@register("holtwinters", "Holt-Winters", "Time series", "sequence", params=FORECAST,
          note="Smooths level, trend and season (statsmodels). Needs two full seasons.")
def holtwinters(ctx):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    s, freq = load_series(ctx)
    m = season_length(ctx, freq, len(s))
    if m < 2:
        raise DataError("Holt-Winters needs a season of at least 2 steps. Set 'Season length', or use ARIMA.")
    h = horizon_of(ctx, len(s), m)
    if len(s) - h < 2 * m:
        raise DataError(f"Holt-Winters needs two full seasons to fit ({2 * m + h} points).")
    chosen: dict = {}

    def fit(y, trend, seasonal):
        return ExponentialSmoothing(y, trend=trend, seasonal=seasonal, seasonal_periods=m,
                                    initialization_method="estimated").fit()

    def fit_forecast(train, steps):
        y = train.to_numpy(float)
        if "form" not in chosen:
            forms = [("add", "add"), (None, "add")]
            if (y > 0).all():
                forms += [("add", "mul"), (None, "mul")]
            tried = []
            for i, form in enumerate(forms):
                try:
                    res = fit(y, *form)
                    if np.isfinite(res.aic):
                        tried.append((res.aic, i, form))
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    continue
            if not tried:
                raise DataError("Holt-Winters could not be fitted to this series.")
            chosen["form"] = min(tried)[2]
        res = fit(y, *chosen["form"])
        return np.asarray(res.forecast(steps)), res
    report_forecast(ctx, s, freq, h, fit_forecast)
    words = {"add": "added", "mul": "multiplied", None: "none"}
    ctx.metric("Trend / season", f"{words[chosen['form'][0]]} / {words[chosen['form'][1]]} (season {m})")


@register("prophet", "Prophet", "Time series", "sequence", params=SERIES + (FORECAST[3],), libs=("prophet",),
          note="Trend plus yearly, weekly and daily patterns (Meta's Prophet). Needs a date column.")
def prophet_(ctx):
    prophet = library("prophet", "Prophet")
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    s, freq = load_series(ctx)
    if not isinstance(s.index, pd.DatetimeIndex):
        raise DataError("Prophet needs a date column.")
    season = {"MS": 12, "ME": 12, "D": 7, "h": 24}.get(freq or "", 1)
    h = ctx.opt("horizon") or min(max(season, len(s) // 10, 5), len(s) // 4)
    if h > len(s) // 2:
        raise DataError(f"The forecast length must be at most {len(s) // 2} for this series.")

    def fit_forecast(train, steps):
        model = prophet.Prophet()
        model.fit(pd.DataFrame({"ds": train.index.tz_localize(None), "y": train.to_numpy(float)}))
        future = pd.DataFrame({"ds": index_after(train, freq, steps).tz_localize(None)})
        return model.predict(future)["yhat"].to_numpy(), model
    report_forecast(ctx, s, freq, h, fit_forecast)
