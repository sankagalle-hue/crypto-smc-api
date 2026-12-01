from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import ccxt
import pandas as pd
from smartmoneyconcepts import smc

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "Crypto SMC & AI Analysis API is Live!"}

@app.get("/analyze")
def analyze_coin(symbol: str = "BTC/USDT", timeframe: str = "1h"):
    try:
        exchange = ccxt.kucoin()
        bars = exchange.fetch_ohlcv(symbol.upper(), timeframe=timeframe, limit=150)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

        # Indicators
        df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df['RSI'] = 100 - (100 / (1 + (gain / loss)))

        # SMC
        fvg = smc.fvg(df)
        swing_hl = smc.swing_highs_lows(df, swing_length=5)
        ob = smc.ob(df, swing_hl)
        bos_choch = smc.bos_choch(df, swing_hl)
        liquidity = smc.liquidity(df, swing_hl)

        # Support & Resistance
        recent_df = df.tail(30)
        resistance = round(float(recent_df['high'].max()), 4)
        support = round(float(recent_df['low'].min()), 4)

        # Chart Patterns
        highs = df['high'].tail(20).values
        lows = df['low'].tail(20).values
        pattern = "Consolidation / No Clear Pattern"
        if abs(highs[-1] - highs.max()) / highs.max() < 0.003 and df['RSI'].iloc[-1] > 65:
            pattern = "Double Top / Resistance Retest (Bearish)"
        elif abs(lows[-1] - lows.min()) / lows.min() < 0.003 and df['RSI'].iloc[-1] < 35:
            pattern = "Double Bottom / Support Bounce (Bullish)"

        # Signal & Risk/Reward
        price = float(df['close'].iloc[-1])
        rsi = round(float(df['RSI'].iloc[-1]), 2)
        ema50 = float(df['EMA_50'].iloc[-1])

        if price > ema50 and rsi < 70:
            bias = "BULLISH (BUY SETUP)"
            sl = round(support * 0.995, 4)
            tp = round(price + (price - sl) * 2, 4)
        elif price < ema50 and rsi > 30:
            bias = "BEARISH (SELL SETUP)"
            sl = round(resistance * 1.005, 4)
            tp = round(price - (sl - price) * 2, 4)
        else:
            bias = "NEUTRAL / WAIT"
            sl, tp = 0, 0

        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "price": price,
            "bias": bias,
            "rsi": rsi,
            "resistance": resistance,
            "support": support,
            "pattern": pattern,
            "smc": {
                "fvg": bool(fvg.iloc[:, 0].tail(5).notna().any()),
                "order_block": bool(ob.iloc[:, 0].tail(5).notna().any()),
                "bos": bool(bos_choch.iloc[:, 0].tail(5).notna().any()),
                "choch": bool(bos_choch.iloc[:, 1].tail(5).notna().any()),
                "liquidity_grab": bool(liquidity.iloc[:, 0].tail(5).notna().any())
            },
            "setup": {
                "entry": price if sl != 0 else None,
                "stop_loss": sl if sl != 0 else None,
                "take_profit": tp if tp != 0 else None
            }
        }
    except Exception as e:
        return {"error": str(e)}
