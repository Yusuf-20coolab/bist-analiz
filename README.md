# BIST Teknik Analiz Paneli

Hisse kodlarını girin (THYAO, GARAN...), RSI/MACD/Bollinger/ADX/Stokastik/OBV/hacim ile
skor, stop-hedef planı, grafik ve Claude AI yorumu alın.

## Kurulum
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY="sk-ant-..."                # Windows: set ANTHROPIC_API_KEY=...
    streamlit run app.py

AI anahtarı olmadan da teknik analiz çalışır. Model: CLAUDE_MODEL (varsayılan claude-sonnet-5-5).
Veri yfinance'dan gelir (`KOD.IS`), gecikmeli olabilir. Yatırım tavsiyesi değildir.
