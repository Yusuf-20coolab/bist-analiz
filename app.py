"""BIST Teknik Analiz Paneli (Streamlit + yfinance + Claude).

Çalıştırma:  streamlit run app.py
"""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from analysis import compute, score, snapshot, trade_plan

st.set_page_config(page_title="BIST Teknik Analiz", page_icon="📈", layout="wide")

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
DISCLAIMER = ("⚠️ Bu araç yatırım tavsiyesi değildir. Göstergeler geçmiş fiyata dayanır ve "
              "gecikmeli (yfinance) veri kullanır. Kararı ve riski size aittir.")


# ---------- Veri ----------
@st.cache_data(ttl=900, show_spinner=False)
def load(code: str, period: str) -> pd.DataFrame:
    df = yf.download(f"{code}.IS", period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"])


def clean_codes(text: str) -> list[str]:
    raw = text.replace(";", ",").replace("\n", ",").replace(" ", ",").split(",")
    return list(dict.fromkeys(c.strip().upper().replace(".IS", "") for c in raw if c.strip()))


# ---------- Grafik ----------
def chart(ind: pd.DataFrame, code: str) -> go.Figure:
    d = ind.tail(160)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.55, 0.15, 0.15, 0.15])
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"],
                                 close=d["Close"], name=code), row=1, col=1)
    for col, color in (("SMA20", "#f5a623"), ("SMA50", "#4a90e2"), ("SMA200", "#9b59b6")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1.2, color=color)), row=1, col=1)
    for col in ("BB_UP", "BB_LO"):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=0.8, dash="dot", color="gray"),
                                 showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], name="Hacim", marker_color="#8899aa"), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI", line=dict(color="#e67e22")), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=3, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["MACD_HIST"], name="Hist", marker_color="#95a5a6"), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD", line=dict(color="#2980b9")), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD_SIG"], name="Sinyal", line=dict(color="#c0392b")), row=4, col=1)
    fig.update_layout(height=780, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04))
    return fig


# ---------- AI yorumu ----------
def ai_commentary(snap: dict) -> str:
    key = os.getenv("ANTHROPIC_API_KEY") or st.secrets.get("ANTHROPIC_API_KEY", None)
    if not key:
        return "AI yorumu için ANTHROPIC_API_KEY tanımlayın (README'ye bakın)."
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    system = (
        "Sen deneyimli bir Borsa İstanbul teknik analiz uzmanısın. Sana hesaplanmış gösterge verileri "
        "verilecek. Yalnızca verilen verilere dayan, veri uydurma. Türkçe, kısa ve net yaz. Format: "
        "1) Genel görünüm (2 cümle) 2) 1 haftalık senaryo: yükseliş / düşüş koşulları ve tetikleyici "
        "seviyeler 3) Riskler ve çelişen sinyaller 4) Haftalık al-sat için uygunluk (Uygun / Beklemek "
        "daha iyi / Uygun değil) ve gerekçesi. Kesin getiri vaadi verme; bu yatırım tavsiyesi değildir "
        "notunu tek cümleyle ekle."
    )
    msg = client.messages.create(
        model=MODEL, max_tokens=700, system=system,
        messages=[{"role": "user", "content": f"Veri (JSON): {snap}"}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


# ---------- Arayüz ----------
st.title("📈 BIST Teknik Analiz Paneli")
st.caption(DISCLAIMER)

with st.sidebar:
    codes_text = st.text_area("Hisse kodları (virgülle)", "THYAO, GARAN, TUPRS", height=90)
    period = st.selectbox("Veri aralığı", ["6mo", "1y", "2y"], index=1)
    use_ai = st.toggle("AI yorumu (Claude)", value=True)
    run = st.button("Analiz et", type="primary", use_container_width=True)

codes = clean_codes(codes_text)

if run and codes:
    results, frames = [], {}
    with st.spinner("Veriler çekiliyor ve analiz ediliyor..."):
        for code in codes:
            try:
                df = load(code, period)
                if len(df) < 60:
                    st.warning(f"{code}: yeterli veri yok (en az 60 gün gerekir).")
                    continue
                ind = compute(df)
                sc = score(ind)
                plan = trade_plan(ind, sc)
                frames[code] = (ind, sc, plan)
                results.append({"Hisse": code, "Fiyat": round(plan["giris"], 2), "Skor": round(sc["score"], 1),
                                "Görünüm": sc["label"], "RSI": round(ind["RSI"].iloc[-1], 1),
                                "Stop": round(plan["stop"], 2), "Hedef": round(plan["hedef"], 2),
                                "Risk %": round(plan["risk_pct"], 1)})
            except Exception as e:  # noqa: BLE001
                st.error(f"{code}: veri alınamadı ({e})")

    if results:
        st.subheader("Sıralama (skora göre)")
        st.dataframe(pd.DataFrame(results).sort_values("Skor", ascending=False),
                     hide_index=True, use_container_width=True)

        tabs = st.tabs(list(frames))
        for tab, code in zip(tabs, frames):
            ind, sc, plan = frames[code]
            with tab:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Skor", f"{sc['score']:.0f} / 100", sc["label"])
                c2.metric("Giriş (kapanış)", f"{plan['giris']:.2f}")
                c3.metric("Stop", f"{plan['stop']:.2f}", f"-%{plan['risk_pct']:.1f}", delta_color="inverse")
                c4.metric("Hedef (R:R 1:2)", f"{plan['hedef']:.2f}", f"+%{plan['hedef_pct']:.1f}")
                st.plotly_chart(chart(ind, code), use_container_width=True)

                left, right = st.columns(2)
                with left:
                    st.markdown("**Kriter dökümü**")
                    st.dataframe(pd.DataFrame(sc["items"]), hide_index=True, use_container_width=True)
                with right:
                    st.markdown("**Seviyeler**")
                    st.write(f"Yakın destek: **{plan['destek']:.2f}** · Yakın direnç: **{plan['direnc']:.2f}**")
                    st.write(f"Haftalık beklenen oynaklık (ATR): ~%{plan['haftalik_atr_pct']:.1f}")
                    if plan["direnc_hedefe_engel"]:
                        st.warning("Hedef, yakın direncin üzerinde: önce direncin kırılması gerekir.")
                    if plan["haftalik_atr_pct"] < plan["hedef_pct"] * 0.5:
                        st.info("Hedef, 1 haftalık tipik oynaklığa göre iddialı olabilir.")
                if use_ai:
                    with st.spinner("AI yorumu hazırlanıyor..."):
                        st.markdown("### 🤖 AI Yorumu")
                        st.markdown(ai_commentary(snapshot(code, ind)))
else:
    st.info("Soldan hisse kodlarını girin (ör. THYAO, GARAN) ve **Analiz et**'e basın.")
