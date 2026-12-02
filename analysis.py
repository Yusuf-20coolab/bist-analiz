"""Teknik analiz motoru: yalnızca pandas/numpy kullanır."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------- Göstergeler ----------
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.where(~((dn == 0) & (up > 0)), 100.0)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, n=20, k=2.0):
    mid = sma(close, n)
    sd = close.rolling(n).std()
    return mid - k * sd, mid, mid + k * sd


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def stochastic(df: pd.DataFrame, n=14, d=3):
    lo, hi = df["Low"].rolling(n).min(), df["High"].rolling(n).max()
    k = 100 * (df["Close"] - lo) / (hi - lo).replace(0, np.nan)
    return k, k.rolling(d).mean()


def adx(df: pd.DataFrame, n: int = 14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["Close"].diff()).fillna(0) * df["Volume"]).cumsum()


def support_resistance(df: pd.DataFrame, window: int = 5, lookback: int = 120):
    """Yerel tepe/dipleri bulup güncel fiyata en yakın direnç ve desteği döndürür."""
    d = df.tail(lookback)
    hi, lo = d["High"], d["Low"]
    peaks = hi[(hi == hi.rolling(2 * window + 1, center=True).max())]
    troughs = lo[(lo == lo.rolling(2 * window + 1, center=True).min())]
    price = df["Close"].iloc[-1]
    res = sorted([p for p in peaks if p > price])
    sup = sorted([t for t in troughs if t < price], reverse=True)
    return (sup[0] if sup else d["Low"].min()), (res[0] if res else d["High"].max())


# ---------- Hesaplama + puanlama ----------
def compute(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    for n in (20, 50, 200):
        out[f"SMA{n}"] = sma(c, n)
    out["EMA9"] = ema(c, 9)
    out["RSI"] = rsi(c)
    out["MACD"], out["MACD_SIG"], out["MACD_HIST"] = macd(c)
    out["BB_LO"], out["BB_MID"], out["BB_UP"] = bollinger(c)
    out["ATR"] = atr(out)
    out["STOCH_K"], out["STOCH_D"] = stochastic(out)
    out["ADX"], out["PDI"], out["MDI"] = adx(out)
    out["OBV"] = obv(out)
    out["VOL_RATIO"] = out["Volume"] / out["Volume"].rolling(20).mean()
    return out


def score(ind: pd.DataFrame) -> dict:
    """Her kriter -> (puan, açıklama). Toplam -100..+100 aralığına normalize edilir."""
    r, p = ind.iloc[-1], ind.iloc[-2]
    price = r["Close"]
    items: list[tuple[str, float, float, str]] = []  # ad, puan, ağırlık, yorum

    def add(name, pts, w, note):
        items.append((name, pts, w, note))

    # Trend
    if pd.notna(r["SMA200"]):
        add("Fiyat vs SMA200", 1 if price > r["SMA200"] else -1, 2,
            "Uzun vadeli trend " + ("yukarı" if price > r["SMA200"] else "aşağı"))
    add("Fiyat vs SMA50", 1 if price > r["SMA50"] else -1, 1.5,
        "Orta vade " + ("pozitif" if price > r["SMA50"] else "negatif"))
    add("SMA20 vs SMA50", 1 if r["SMA20"] > r["SMA50"] else -1, 1,
        "Kısa ortalama " + ("üstte" if r["SMA20"] > r["SMA50"] else "altta"))
    # Momentum
    cross_up = p["MACD"] <= p["MACD_SIG"] and r["MACD"] > r["MACD_SIG"]
    cross_dn = p["MACD"] >= p["MACD_SIG"] and r["MACD"] < r["MACD_SIG"]
    m = 1 if r["MACD"] > r["MACD_SIG"] else -1
    add("MACD", m * (1.5 if cross_up or cross_dn else 1), 1.5,
        "Al kesişimi" if cross_up else "Sat kesişimi" if cross_dn
        else ("Sinyal üzerinde" if m > 0 else "Sinyal altında"))
    rv = r["RSI"]
    if rv > 75:
        add("RSI", -0.7, 1.5, f"{rv:.0f}: aşırı alım, geri çekilme riski")
    elif rv > 55:
        add("RSI", 1, 1.5, f"{rv:.0f}: güçlü momentum")
    elif rv >= 45:
        add("RSI", 0, 1.5, f"{rv:.0f}: nötr")
    elif rv >= 25:
        add("RSI", -1, 1.5, f"{rv:.0f}: zayıf momentum")
    else:
        add("RSI", 0.6, 1.5, f"{rv:.0f}: aşırı satım, tepki ihtimali")
    k, dd = r["STOCH_K"], r["STOCH_D"]
    add("Stokastik", 1 if k > dd and k < 80 else -1 if k < dd and k > 20 else 0, 1,
        f"K={k:.0f}, D={dd:.0f}")
    # Volatilite / bant
    bw = (r["BB_UP"] - r["BB_LO"])
    pos = (price - r["BB_LO"]) / bw if bw else 0.5
    add("Bollinger", 0.5 if 0.5 < pos < 0.95 else -0.5 if pos > 0.95 else -0.5 if pos < 0.2 else 0, 1,
        f"Bant içi konum %{pos * 100:.0f}")
    # Trend gücü
    adx_v = r["ADX"]
    di = 1 if r["PDI"] > r["MDI"] else -1
    add("ADX/DI", di if adx_v > 20 else 0, 1.5,
        f"ADX {adx_v:.0f} " + ("(trend var)" if adx_v > 20 else "(trend zayıf/yatay)"))
    # Hacim
    chg = price / p["Close"] - 1
    vr = r["VOL_RATIO"]
    add("Hacim", (1 if chg > 0 else -1) if vr > 1.3 else 0, 1,
        f"Hacim 20g ort.nın {vr:.1f} katı")
    obv_up = ind["OBV"].iloc[-1] > ind["OBV"].iloc[-10]
    add("OBV (10g)", 1 if obv_up else -1, 1, "Para girişi" if obv_up else "Para çıkışı")

    tot_w = sum(w for _, _, w, _ in items)
    total = 100 * sum(pts * w for _, pts, w, _ in items) / tot_w
    if total >= 45: label = "GÜÇLÜ POZİTİF"
    elif total >= 15: label = "POZİTİF"
    elif total > -15: label = "NÖTR"
    elif total > -45: label = "NEGATİF"
    else: label = "GÜÇLÜ NEGATİF"
    return {"score": total, "label": label,
            "items": [{"Kriter": n, "Puan": pts, "Yorum": note} for n, pts, _, note in items]}


def trade_plan(ind: pd.DataFrame, sc: dict, atr_mult_stop: float = 1.5, rr: float = 2.0) -> dict:
    r = ind.iloc[-1]
    price, a = r["Close"], r["ATR"]
    sup, res = support_resistance(ind)
    stop = max(price - atr_mult_stop * a, sup * 0.99) if sup < price else price - atr_mult_stop * a
    risk = price - stop
    target = price + rr * risk
    return {
        "giris": float(price), "stop": float(stop), "hedef": float(target), "destek": float(sup), "direnc": float(res),
        "risk_pct": float(100 * risk / price), "hedef_pct": float(100 * (target - price) / price),
        "direnc_hedefe_engel": bool(res < target),
        "haftalik_atr_pct": float(100 * a * np.sqrt(5) / price),
    }


def snapshot(code: str, ind: pd.DataFrame) -> dict:
    """AI yorumuna gönderilecek özet."""
    sc = score(ind)
    plan = trade_plan(ind, sc)
    r = ind.iloc[-1]
    return {
        "hisse": code,
        "kapanis": round(r["Close"], 2),
        "gunluk_degisim_pct": round(100 * (r["Close"] / ind["Close"].iloc[-2] - 1), 2),
        "haftalik_degisim_pct": round(100 * (r["Close"] / ind["Close"].iloc[-6] - 1), 2),
        "rsi": round(r["RSI"], 1), "macd": round(r["MACD"], 3), "macd_sinyal": round(r["MACD_SIG"], 3),
        "sma20": round(r["SMA20"], 2), "sma50": round(r["SMA50"], 2),
        "sma200": None if pd.isna(r["SMA200"]) else round(r["SMA200"], 2),
        "adx": round(r["ADX"], 1), "hacim_orani": round(r["VOL_RATIO"], 2),
        "skor": round(sc["score"], 1), "etiket": sc["label"],
        "plan": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in plan.items()},
        "kriterler": sc["items"],
    }
