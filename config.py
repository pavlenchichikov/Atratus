# config.py
import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass  # python-dotenv not installed; rely on environment variables being set externally

# The adopted genome, applied once here because every entry point imports this
# module. .env is loaded first on purpose: a value there wins, exactly like a
# shell value, so a one-off experiment does not need a revert.
try:
    from core import adopted as _adopted

    _ADOPTED = _adopted.load()
    if _ADOPTED:
        # genome_for_assets, not the global genome: an asset may be adopted onto
        # a genome of its own, and the process training it says which assets it
        # was handed. Serving names no assets and so still gets the global one,
        # which is also what every process saw before per-asset adoption existed.
        # The keys it actually set, so a launcher that starts one trainer per
        # genome can strip them from the child's environment: they are in this
        # process's os.environ, a child inherits them, and apply() never
        # overwrites what is already there - so without this the first genome
        # resolved would be the genome every child ran under.
        ADOPTED_ENV_KEYS = _adopted.apply(_adopted.genome_for_assets(
            os.getenv("GTRADE_ASSETS"), _ADOPTED))
    else:
        ADOPTED_ENV_KEYS = []
except Exception as _exc:
    # A broken adoption must never stop a run, but it must never be silent
    # either: a hand-edited value of the wrong type would otherwise leave a
    # tens-of-hours retrain running on production defaults with no adoption in
    # force and nothing on screen to say so.
    print(f"[adopt] adopted genome ignored: {_exc}")
    _ADOPTED = None
    ADOPTED_ENV_KEYS = []

# --- 1. MODEL PARAMETERS ---
SEQ_LEN = 10

# Buy/sell thresholds per asset
THRESHOLDS = {
    "DEFAULT": 0.55,    # Base threshold

    # ELITE (lower threshold for high-performing assets)
    "TSLA": 0.53,
    "ETH": 0.53,
    "GOLD": 0.54,
    "VIX": 0.53,

    # CAUTIOUS (higher threshold for safety)
    "TON": 0.60,
    "NASDAQ": 0.58,
    "SOL": 0.58,
    "DXY": 0.58,

    # CONSERVATIVE
    "BTC": 0.54,
    "SBER": 0.54
}

# Telegram settings - loaded from .env (never hardcode credentials)
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_USER_ID = os.getenv("TELEGRAM_USER_ID", "")

# Optional real-time MOEX API tokens (zero-delay 1m/1s/L1 quotes).
# Leave empty to fall back to public MOEX ISS (15-min delayed).
MOEX_LIVE_PROVIDER = os.getenv("MOEX_LIVE_PROVIDER", "auto")
MOEX_API_KEY = os.getenv("MOEX_API_KEY", "")
TINVEST_TOKEN = os.getenv("TINVEST_TOKEN", "")
FINAM_API_SECRET = os.getenv("FINAM_API_SECRET", "")
ALOR_REFRESH_TOKEN = os.getenv("ALOR_REFRESH_TOKEN", "")
BCS_REFRESH_TOKEN = os.getenv("BCS_REFRESH_TOKEN", "")

# Proxy: empty string = no proxy. The address is set only via .env.
SOCKS5_PROXY = os.getenv("SOCKS5_PROXY", "")

# --- 2. ASSET MAP ---
FULL_ASSET_MAP = {
    # GLOBAL INDICES
    'VIX': '^VIX', 'DXY': 'DX-Y.NYB', 'TNX': '^TNX',
    'SP500': '^GSPC', 'NASDAQ': '^IXIC', 'DOW': '^DJI', 'RUSSELL': '^RUT',

    # WORLD INDICES
    'NIKKEI': '^N225', 'HANGSENG': '^HSI', 'KOSPI': '^KS11', 'ASX200': '^AXJO',
    'TSX': '^GSPTSE', 'BOVESPA': '^BVSP', 'NIFTY': '^NSEI', 'SHANGHAI': '000001.SS',

    # COMMODITIES
    'GOLD': 'GC=F', 'SILVER': 'SI=F', 'OIL': 'CL=F', 'GAS': 'NG=F',
    # PALLADIUM = PALL (physical palladium fund): Yahoo's PA=F follows the delivery month nobody
    # trades, so its bars carry no high-low range (2026-10-14)
    'BRENT': 'BZ=F', 'COPPER': 'HG=F', 'PLATINUM': 'PL=F', 'PALLADIUM': 'PALL',
    'WHEAT': 'ZW=F', 'CORN': 'ZC=F', 'SOYBEAN': 'ZS=F',
    'COFFEE': 'KC=F', 'SUGAR': 'SB=F', 'COCOA': 'CC=F',

    # US TECH
    'NVDA': 'NVDA', 'TSLA': 'TSLA', 'AAPL': 'AAPL', 'MSFT': 'MSFT',
    'GOOGL': 'GOOGL', 'AMZN': 'AMZN', 'META': 'META', 'AMD': 'AMD',
    'PLTR': 'PLTR', 'COIN': 'COIN', 'MSTR': 'MSTR',
    # AI INFRASTRUCTURE
    'CRWV': 'CRWV', 'NBIS': 'NBIS', 'ARM': 'ARM', 'ANET': 'ANET', 'DELL': 'DELL',
    # OPENAI / ANTHROPIC EXPOSURE. Both are PRIVATE companies - there is no share to
    # quote, so these are the listed proxies: DXYZ is a closed-end fund holding an
    # OpenAI stake, SOFTBANK is OpenAI's largest listed shareholder, ARKVX is an
    # interval fund holding BOTH OpenAI and Anthropic (NAV-priced and thin - treat
    # its signals with care). MSFT / AMZN / GOOGL above are the funders themselves.
    'DXYZ': 'DXYZ', 'SOFTBANK': 'SFTBY', 'ARKVX': 'ARKVX',
    # ASIA / LATAM TECH
    'TENCENT': 'TCEHY', 'SAMSUNG': '005930.KS', 'BYD': 'BYDDY', 'INFOSYS': 'INFY',
    'PDD': 'PDD', 'JD': 'JD', 'NIO': 'NIO', 'XPEV': 'XPEV', 'SE': 'SE', 'MELI': 'MELI',
    'NTES': 'NTES', 'BIDU': 'BIDU', 'LI': 'LI', 'BILI': 'BILI',
    'GRAB': 'GRAB', 'CPNG': 'CPNG', 'TCOM': 'TCOM', 'UMC': 'UMC', 'WIT': 'WIT',
    # ASIA FINANCE & CONSUMER ADRs
    'SMFG': 'SMFG', 'MUFG': 'MUFG', 'IBN': 'IBN', 'KB': 'KB',
    'HMC': 'HMC', 'YUMC': 'YUMC',

    # US HEALTHCARE
    'JNJ': 'JNJ', 'UNH': 'UNH', 'PFE': 'PFE', 'LLY': 'LLY',
    'ABBV': 'ABBV', 'MRK': 'MRK',
    'TMO': 'TMO', 'ABT': 'ABT', 'AMGN': 'AMGN', 'GILD': 'GILD',
    'BMY': 'BMY', 'ISRG': 'ISRG', 'VRTX': 'VRTX',

    # US FINANCE
    'JPM': 'JPM', 'BAC': 'BAC', 'GS': 'GS', 'V': 'V',
    'MA': 'MA', 'WFC': 'WFC',
    'MS': 'MS', 'CITI': 'C', 'BLK': 'BLK', 'SCHW': 'SCHW',
    'HOOD': 'HOOD', 'SPGI': 'SPGI', 'HDFC': 'HDB',

    # US CONSUMER
    'WMT': 'WMT', 'KO': 'KO', 'PEP': 'PEP', 'MCD': 'MCD',
    'NKE': 'NKE', 'DIS': 'DIS', 'NFLX': 'NFLX', 'SBUX': 'SBUX',
    'ABNB': 'ABNB', 'BKNG': 'BKNG', 'LULU': 'LULU', 'CMG': 'CMG',
    'TGT': 'TGT', 'LOW': 'LOW', 'MO': 'MO', 'MDLZ': 'MDLZ',

    # US INDUSTRIAL & ENERGY
    'BA': 'BA', 'CAT': 'CAT', 'XOM': 'XOM', 'CVX': 'CVX', 'COP': 'COP',
    'GE': 'GE', 'HON': 'HON', 'LMT': 'LMT', 'RTX': 'RTX', 'UNP': 'UNP',
    'DE': 'DE', 'SLB': 'SLB', 'OXY': 'OXY',
    # DATA-CENTER POWER - the electricity side of the AI build-out
    'VRT': 'VRT', 'CEG': 'CEG', 'VST': 'VST', 'TLN': 'TLN',
    'NEE': 'NEE', 'OKLO': 'OKLO', 'GEV': 'GEV',

    # US SEMICONDUCTORS
    'INTC': 'INTC', 'QCOM': 'QCOM', 'AVGO': 'AVGO', 'MU': 'MU',
    'MRVL': 'MRVL', 'SMCI': 'SMCI', 'MPWR': 'MPWR', 'TXN': 'TXN', 'ADI': 'ADI',
    'LRCX': 'LRCX', 'AMAT': 'AMAT', 'KLAC': 'KLAC', 'NXPI': 'NXPI',
    'ONSEMI': 'ON', 'GFS': 'GFS',

    # US SOFTWARE
    'CRM': 'CRM', 'ORCL': 'ORCL', 'ADBE': 'ADBE', 'UBER': 'UBER', 'PYPL': 'PYPL',
    'NOW': 'NOW', 'SNOW': 'SNOW', 'DDOG': 'DDOG', 'MDB': 'MDB', 'NET': 'NET',
    'PANW': 'PANW', 'CRWD': 'CRWD', 'ZS': 'ZS', 'TEAM': 'TEAM', 'SHOP': 'SHOP',
    'INTU': 'INTU', 'WDAY': 'WDAY',

    # EU INDICES (native exchange tickers on Yahoo)
    'DAX': '^GDAXI', 'CAC40': '^FCHI', 'ESTOXX50': '^STOXX50E', 'FTSE100': '^FTSE',
    'IBEX35': '^IBEX', 'FTSEMIB': 'FTSEMIB.MI', 'AEX': '^AEX', 'SMI': '^SSMI',

    # EU STOCKS - top European large caps (key is the native EU listing on Yahoo)
    'ASML': 'ASML.AS', 'LVMH': 'MC.PA', 'SAP': 'SAP.DE', 'NESTLE': 'NESN.SW',
    'NOVO': 'NOVO-B.CO', 'AZN': 'AZN.L', 'SHELL': 'SHEL.L', 'TOTAL': 'TTE.PA',
    'SIEMENS': 'SIE.DE', 'AIRBUS': 'AIR.PA', 'LOREAL': 'OR.PA', 'ALLIANZ': 'ALV.DE',
    'HERMES': 'RMS.PA', 'SCHNEIDER': 'SU.PA', 'SANTANDER': 'SAN.MC', 'BNP': 'BNP.PA',
    'ENEL': 'ENEL.MI', 'IBERDROLA': 'IBE.MC',

    # WELL-KNOWN GLOBAL BRANDS - US-listed (incl. ADRs)
    'COST': 'COST', 'HD': 'HD', 'PG': 'PG', 'COLG': 'CL', 'ESTEE': 'EL',
    'FORD': 'F', 'GM': 'GM', 'FERRARI': 'RACE', 'STELLANTIS': 'STLA',
    'TOYOTA': 'TM', 'SPOTIFY': 'SPOT', 'AMEX': 'AXP', 'IBM': 'IBM',
    'CISCO': 'CSCO', 'SONY': 'SONY', 'TSMC': 'TSM', 'ALIBABA': 'BABA',
    # WELL-KNOWN GLOBAL BRANDS - EU-listed
    'VW': 'VOW3.DE', 'MERCEDES': 'MBG.DE', 'BMW': 'BMW.DE', 'PORSCHE': 'P911.DE',
    'ADIDAS': 'ADS.DE', 'KERING': 'KER.PA', 'RICHEMONT': 'CFR.SW',
    'UNILEVER': 'ULVR.L', 'DIAGEO': 'DGE.L', 'ABINBEV': 'ABI.BR',

    # CRYPTO
    'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'SOL': 'SOL-USD',
    # TON: Yahoo moved Toncoin from TON11419-USD (stale OHLCV after 2026-06-15,
    # stopped 2026-09-10) to GRAM-USD, matching pre-move bars from 2026-06-12 on.
    'XRP': 'XRP-USD', 'TON': 'GRAM-USD', 'DOGE': 'DOGE-USD', 'BNB': 'BNB-USD',
    'ADA': 'ADA-USD', 'AVAX': 'AVAX-USD', 'DOT': 'DOT-USD', 'LINK': 'LINK-USD',
    'SHIB': 'SHIB-USD', 'ATOM': 'ATOM-USD', 'UNI': 'UNI7083-USD', 'NEAR': 'NEAR-USD',  # UNI-USD is empty on Yahoo, Uniswap trades under UNI7083-USD
    'LTC': 'LTC-USD', 'BCH': 'BCH-USD', 'TRX': 'TRX-USD', 'XLM': 'XLM-USD',
    'ETC': 'ETC-USD', 'HBAR': 'HBAR-USD', 'ICP': 'ICP-USD', 'FIL': 'FIL-USD',
    'AAVE': 'AAVE-USD', 'OP': 'OP-USD',
    # Yahoo disambiguates these with a numeric suffix, the bare symbol returns nothing
    # POL joined them at the MATIC rename: bare POL-USD is a different token that
    # stopped in 2023, and MATIC-USD was retired after 2025-03-24. POL28321-USD
    # starts 2023-10-30, one day inside the history already stored, so it appends
    # without a gap.
    'APT': 'APT21794-USD', 'ARB': 'ARB11841-USD', 'SUI': 'SUI20947-USD',
    'POL': 'POL28321-USD',
    'PEPE': 'PEPE24478-USD', 'TAO': 'TAO22974-USD',
    # AI-themed tokens. WLD (Worldcoin, Sam Altman's project) is the one asset that
    # reprices on OpenAI news 24/7, which the equity proxies above cannot do.
    'FET': 'FET-USD', 'RENDER': 'RENDER-USD', 'WLD': 'WLD-USD',
    # Additional liquid Binance + Yahoo pairs for deeper crypto cross-section
    'INJ': 'INJ-USD', 'SEI': 'SEI-USD', 'RUNE': 'RUNE-USD', 'LDO': 'LDO-USD',
    'GRT': 'GRT6719-USD', 'IMX': 'IMX10603-USD', 'STX': 'STX4847-USD',
    'VET': 'VET-USD', 'ALGO': 'ALGO-USD', 'CRV': 'CRV-USD', 'SNX': 'SNX-USD',
    'ENS': 'ENS-USD', 'PENDLE': 'PENDLE-USD', 'JUP': 'JUP29210-USD',
    'ONDO': 'ONDO-USD', 'ENA': 'ENA-USD', 'PAXG': 'PAXG-USD',
    'CAKE': 'CAKE-USD', 'CFX': 'CFX-USD',

    # RU MARKET - Blue chips
    'IMOEX': 'IMOEX', 'SBER': 'SBER', 'GAZP': 'GAZP', 'LKOH': 'LKOH',
    'ROSN': 'ROSN', 'NVTK': 'NVTK', 'TATN': 'TATN', 'SNGS': 'SNGS',
    'PLZL': 'PLZL', 'SIBN': 'SIBN', 'MGNT': 'MGNT',
    # RU - Banks and finance
    'TCSG': 'T', 'VTBR': 'VTBR', 'BSPB': 'BSPB', 'MOEX_EX': 'MOEX',
    # RU - Tech and growth
    'YNDX': 'YDEX', 'OZON': 'OZON', 'VKCO': 'VKCO', 'POSI': 'POSI',
    'MTSS': 'MTSS', 'RTKM': 'RTKM',
    # RU - Metals and industry
    'CHMF': 'CHMF', 'NLMK': 'NLMK', 'MAGN': 'MAGN',
    'RUAL': 'RUAL', 'ALRS': 'ALRS',
    # RU - Energy and transport
    'IRAO': 'IRAO', 'HYDR': 'HYDR', 'FLOT': 'FLOT',
    'AFLT': 'AFLT', 'PIKK': 'PIKK',
    # RU - Chemicals and fertilizers
    'PHOR': 'PHOR', 'SGZH': 'SGZH',
    # RU - Retail
    'FIVE': 'X5', 'FIXP': 'FIXR', 'LENT': 'LENT', 'MVID': 'MVID',  # FIVE and FIXP renamed on MOEX to X5 and FIXR
    # RU - Construction and development
    'SMLT': 'SMLT', 'LSRG': 'LSRG',
    # RU - Banks and finance (extra)
    'CBOM': 'CBOM',
    # RU - Energy (extra)
    'FEES': 'FEES', 'UPRO': 'UPRO', 'MSNG': 'MSNG',
    # RU - Industry (extra)
    'TRMK': 'TRMK', 'MTLR': 'MTLR', 'RASP': 'RASP', 'NMTP': 'NMTP',
    # RU - IT (extra)
    'HHRU': 'HEAD', 'SOFL': 'SOFL', 'ASTR': 'ASTR', 'WUSH': 'WUSH',  # HHRU renamed on MOEX to HEAD

    # FOREX - Majors
    'EURUSD': 'EURUSD=X', 'GBPUSD': 'GBPUSD=X', 'USDJPY': 'JPY=X',
    'USDCHF': 'CHF=X', 'AUDUSD': 'AUDUSD=X', 'USDCAD': 'CAD=X',
    'NZDUSD': 'NZDUSD=X', 'USDRUB': 'RUB=X',
    # FOREX - EUR crosses
    'EURGBP': 'EURGBP=X', 'EURJPY': 'EURJPY=X', 'EURCHF': 'EURCHF=X',
    'EURAUD': 'EURAUD=X', 'EURCAD': 'EURCAD=X', 'EURNZD': 'EURNZD=X',
    # FOREX - GBP crosses
    'GBPJPY': 'GBPJPY=X', 'GBPAUD': 'GBPAUD=X', 'GBPCAD': 'GBPCAD=X',
    'GBPCHF': 'GBPCHF=X', 'GBPNZD': 'GBPNZD=X',
    # FOREX - AUD/NZD/CAD/CHF crosses
    'AUDCAD': 'AUDCAD=X', 'AUDCHF': 'AUDCHF=X', 'AUDJPY': 'AUDJPY=X',
    'AUDNZD': 'AUDNZD=X', 'CADJPY': 'CADJPY=X', 'CHFJPY': 'CHFJPY=X',
    'NZDJPY': 'NZDJPY=X',
    # FOREX - Exotics
    'USDTRY': 'TRY=X', 'USDMXN': 'MXN=X', 'USDZAR': 'ZAR=X',
    'USDSGD': 'SGD=X', 'USDNOK': 'NOK=X', 'USDSEK': 'SEK=X',
    'USDPLN': 'PLN=X', 'USDCNH': 'CNY=X',  # CNH=X is empty on Yahoo (1 bar), CNY=X returns full history; offshore/onshore yuan differ by pips

    # US TREASURY YIELDS - the rest of the curve beside TNX
    'FVX': '^FVX', 'IRX': '^IRX', 'TYX': '^TYX',

    # VOLATILITY INDICES - equity, bond, oil and gold implied vol
    'GVZ': '^GVZ', 'MOVE': '^MOVE', 'OVX': '^OVX', 'VIX3M': '^VIX3M',
    'VIX9D': '^VIX9D', 'VVIX': '^VVIX', 'VXD': '^VXD', 'VXN': '^VXN',

    # WORLD INDICES (extra)
    'ATX': '^ATX', 'BEL20': '^BFX', 'DJT': '^DJT', 'DJU': '^DJU',
    'EGX30': '^CASE30', 'EURONEXT100': '^N100', 'JAKARTA': '^JKSE',
    'KLCI': '^KLSE', 'MERVAL': '^MERV', 'MEXBOL': '^MXX',
    'MSCIWORLD': '^990100-USD-STRD', 'NASDAQ100': '^NDX', 'NYSE': '^NYA',
    'NZ50': '^NZ50', 'OMXS30': '^OMX', 'PSI20': 'PSI20.LS', 'SENSEX': '^BSESN',
    'SP400': '^MID', 'STI': '^STI', 'STOXX600': '^STOXX', 'TA125': '^TA125.TA',
    'TAIEX': '^TWII', 'WIG20': 'WIG20.WA', 'WILSHIRE': '^W5000',

    # BONDS AND CREDIT, through the liquid ETFs
    'AGG': 'AGG', 'BND': 'BND', 'BNDX': 'BNDX', 'EMB': 'EMB', 'HYG': 'HYG',
    'IEF': 'IEF', 'JNK': 'JNK', 'LQD': 'LQD', 'MUB': 'MUB', 'SHV': 'SHV',
    'SHY': 'SHY', 'TIP': 'TIP', 'TLH': 'TLH', 'TLT': 'TLT', 'VCIT': 'VCIT',

    # US SECTORS - the eleven SPDRs
    'XLB': 'XLB', 'XLC': 'XLC', 'XLE': 'XLE', 'XLF': 'XLF', 'XLI': 'XLI',
    'XLK': 'XLK', 'XLP': 'XLP', 'XLRE': 'XLRE', 'XLU': 'XLU', 'XLV': 'XLV',
    'XLY': 'XLY',

    # BROAD AND COUNTRY ETFS
    'DIA': 'DIA', 'EEM': 'EEM', 'EFA': 'EFA', 'EWA': 'EWA', 'EWC': 'EWC',
    'EWG': 'EWG', 'EWH': 'EWH', 'EWJ': 'EWJ', 'EWT': 'EWT', 'EWU': 'EWU',
    'EWW': 'EWW', 'EWY': 'EWY', 'EWZ': 'EWZ', 'EZA': 'EZA', 'FXI': 'FXI',
    'INDA': 'INDA', 'IWM': 'IWM', 'KWEB': 'KWEB', 'QQQ': 'QQQ', 'SPY': 'SPY',
    'TUR': 'TUR', 'VEA': 'VEA', 'VTI': 'VTI', 'VWO': 'VWO',

    # THEMATIC ETFS
    'ARKK': 'ARKK', 'GDX': 'GDX', 'GDXJ': 'GDXJ', 'IBB': 'IBB', 'IBIT': 'IBIT',
    'ICLN': 'ICLN', 'ITB': 'ITB', 'IYR': 'IYR', 'JETS': 'JETS', 'LIT': 'LIT',
    'MOAT': 'MOAT', 'PAVE': 'PAVE', 'SCHD': 'SCHD', 'SMH': 'SMH',
    'SOXX': 'SOXX', 'TAN': 'TAN', 'URA': 'URA', 'VNQ': 'VNQ', 'XAR': 'XAR',
    'XBI': 'XBI',

    # COMMODITY AND CURRENCY ETFS
    'CORN_ETF': 'CORN', 'CPER': 'CPER', 'DBA': 'DBA', 'DBC': 'DBC',
    'FXE': 'FXE', 'FXY': 'FXY', 'GLD': 'GLD', 'PDBC': 'PDBC', 'PPLT': 'PPLT',
    'SLV': 'SLV', 'UNG': 'UNG', 'USO': 'USO', 'UUP': 'UUP', 'WEAT': 'WEAT',

    # COMMODITIES (extra)
    'ALUMINIUM': 'ALI=F', 'CATTLE': 'LE=F', 'COTTON': 'CT=F', 'FEEDER': 'GF=F',
    'GASOLINE': 'RB=F', 'HEATOIL': 'HO=F', 'HOGS': 'HE=F', 'KCWHEAT': 'KE=F',
    'LUMBER': 'LBR=F', 'MICROGOLD': 'MGC=F', 'OATS': 'ZO=F',
    'ORANGEJUICE': 'OJ=F', 'RICE': 'ZR=F', 'SOYMEAL': 'ZM=F', 'SOYOIL': 'ZL=F',

    # US STOCKS (extra)
    'AA': 'AA', 'AAL': 'AAL', 'ADM': 'ADM', 'AEE': 'AEE', 'AEP': 'AEP',
    # ALLSTATE, not ALL: the table name is the key lowercased, `all` is a SQL
    # keyword, and this project interpolates table names unquoted in dozens of
    # queries. A test refuses any key that cannot be a table name.
    'AFL': 'AFL', 'AFRM': 'AFRM', 'AIG': 'AIG', 'ALLSTATE': 'ALL',
    'ALLY': 'ALLY',
    'AMT': 'AMT', 'AON': 'AON', 'APD': 'APD', 'APH': 'APH', 'VMRK': 'VMRK',
    'AZO': 'AZO', 'BE': 'BE', 'BEN': 'BEN', 'BG': 'BG', 'BIIB': 'BIIB',
    'BRK-B': 'BRK-B', 'BSX': 'BSX', 'CB': 'CB', 'CCI': 'CCI', 'CCL': 'CCL',
    'CF': 'CF', 'CFG': 'CFG', 'CHPT': 'CHPT', 'CI': 'CI', 'CLF': 'CLF',
    'CME': 'CME', 'CMI': 'CMI', 'CMS': 'CMS', 'COF': 'COF', 'CSX': 'CSX',
    'CVS': 'CVS', 'D': 'D', 'DAL': 'DAL', 'DASH': 'DASH', 'DD': 'DD',
    'DG': 'DG', 'DHR': 'DHR', 'DLR': 'DLR', 'DLTR': 'DLTR', 'DOWINC': 'DOW',
    'DPZ': 'DPZ', 'DTE': 'DTE', 'DUK': 'DUK', 'ECL': 'ECL', 'ED': 'ED',
    'ELV': 'ELV', 'EMR': 'EMR', 'ENPH': 'ENPH', 'EQIX': 'EQIX',
    'ES': 'ES', 'ETN': 'ETN', 'ETR': 'ETR', 'EVRG': 'EVRG', 'EXC': 'EXC',
    'FAST': 'FAST', 'FCX': 'FCX', 'FDX': 'FDX', 'FE': 'FE', 'FITB': 'FITB',
    'FSLR': 'FSLR', 'GD': 'GD', 'GIS': 'GIS', 'GLW': 'GLW', 'GWW': 'GWW',
    'HBAN': 'HBAN', 'HLT': 'HLT', 'HOG': 'HOG', 'HSY': 'HSY', 'HUM': 'HUM',
    'HWM': 'HWM', 'ICE': 'ICE', 'ITW': 'ITW', 'IVZ': 'IVZ', 'KEY': 'KEY',
    'KEYS': 'KEYS', 'KHC': 'KHC', 'KMB': 'KMB', 'KR': 'KR', 'LCID': 'LCID',
    'LHX': 'LHX', 'LIN': 'LIN', 'LNT': 'LNT', 'LUV': 'LUV', 'LYFT': 'LYFT',
    'LYV': 'LYV', 'MAR': 'MAR', 'MCK': 'MCK', 'MCO': 'MCO', 'MDT': 'MDT',
    'MET': 'MET', 'MLM': 'MLM', 'MMM': 'MMM', 'MOS': 'MOS', 'MRNA': 'MRNA',
    'MSCI': 'MSCI', 'NCLH': 'NCLH', 'NDAQ': 'NDAQ', 'NEM': 'NEM', 'NI': 'NI',
    'NOC': 'NOC', 'NSC': 'NSC', 'NTRS': 'NTRS', 'NUE': 'NUE', 'O': 'O',
    # PARA = Paramount Skydance: Yahoo's 'PARA' now names another (penny) security, SKYD carries
    # the company with its history since 2015 (2026-10-14). WBD left: bought for cash, delisted 2026-10-06.
    'ORLY': 'ORLY', 'PARA': 'SKYD', 'PCAR': 'PCAR', 'PCG': 'PCG', 'PEG': 'PEG',
    'PGR': 'PGR', 'PH': 'PH', 'PINS': 'PINS', 'PLD': 'PLD', 'PLUG': 'PLUG',
    'PNC': 'PNC', 'PPG': 'PPG', 'PPL': 'PPL', 'PRU': 'PRU', 'PSA': 'PSA',
    'RBLX': 'RBLX', 'RCL': 'RCL', 'REGN': 'REGN', 'RF': 'RF', 'RIVN': 'RIVN',
    # ROSS is Ross Stores on Yahoo; the MOEX ROST further down is a different
    # company. Routing is by KEY through MOEX_ASSETS, so the shared symbol
    # string is not a collision.
    'ROK': 'ROK', 'ROSS': 'ROST', 'RSG': 'RSG', 'SBAC': 'SBAC',
    'SEDG': 'SEDG',
    'SHW': 'SHW', 'SNAP': 'SNAP', 'SO': 'SO', 'SOFI': 'SOFI', 'SPG': 'SPG',
    'SRE': 'SRE', 'STT': 'STT', 'SYK': 'SYK', 'SYY': 'SYY', 'TDG': 'TDG',
    'TEL': 'TEL', 'TER': 'TER', 'TFC': 'TFC', 'TJX': 'TJX', 'TROW': 'TROW',
    'TRV': 'TRV', 'TSN': 'TSN', 'TTWO': 'TTWO', 'U': 'U', 'UAL': 'UAL',
    'UPS': 'UPS', 'URI': 'URI', 'USB': 'USB', 'VMC': 'VMC', 'VTR': 'VTR',
    'WEC': 'WEC', 'WELL': 'WELL', 'WM': 'WM',
    'XEL': 'XEL', 'YUM': 'YUM', 'ZION': 'ZION', 'ZTS': 'ZTS',

    # EU STOCKS (extra) - key is the native listing on Yahoo
    'ABB': 'ABBN.SW', 'ADYEN': 'ADYEN.AS', 'AENA': 'AENA.MC', 'AHOLD': 'AD.AS',
    'AIRLIQUIDE': 'AI.PA', 'ANGLO': 'AAL.L', 'ASSAABLOY': 'ASSA-B.ST',
    'ATLASCOPCO': 'ATCO-A.ST', 'BARCLAYS': 'BARC.L', 'BASF': 'BAS.DE',
    'BAT': 'BATS.L', 'BAYER': 'BAYN.DE', 'BBVA': 'BBVA.MC', 'BP': 'BP.L',
    'CAPGEMINI': 'CAP.PA', 'CARREFOUR': 'CA.PA', 'CONTI': 'CON.DE',
    'CREDITAG': 'ACA.PA', 'DANONE': 'BN.PA', 'DEUTSCHEBANK': 'DBK.DE',
    'DHL': 'DHL.DE', 'DNB': 'DNB.OL', 'DSM': 'DSFIR.AS', 'DSV': 'DSV.CO',
    'DTELEKOM': 'DTE.DE', 'ENGIE': 'ENGI.PA', 'ENI': 'ENI.MI',
    'EON': 'EOAN.DE', 'EQUINOR': 'EQNR.OL', 'ERICSSON': 'ERIC-B.ST',
    'ERSTE': 'EBS.VI', 'ESSILOR': 'EL.PA', 'FORTUM': 'FORTUM.HE',
    'GENERALI': 'G.MI', 'GIVAUDAN': 'GIVN.SW', 'GLENCORE': 'GLEN.L',
    'GSK': 'GSK.L', 'HEINEKEN': 'HEIA.AS', 'HM': 'HM-B.ST', 'HSBC': 'HSBA.L',
    'INDITEX': 'ITX.MC', 'INFINEON': 'IFX.DE', 'ING': 'INGA.AS',
    'INTESA': 'ISP.MI', 'INVESTOR': 'INVE-B.ST', 'KBC': 'KBC.BR',
    'KPN': 'KPN.AS', 'LLOYDS': 'LLOY.L', 'LSEG': 'LSEG.L',
    'MAERSK': 'MAERSK-B.CO', 'MERCKDE': 'MRK.DE', 'MICHELIN': 'ML.PA',
    'MUNICHRE': 'MUV2.DE', 'NATGRID': 'NG.L', 'NOKIA': 'NOKIA.HE',
    'NORDEA': 'NDA-FI.HE', 'NORSKHYDRO': 'NHY.OL', 'NOVARTIS': 'NOVN.SW',
    'OMV': 'OMV.VI', 'ORANGE': 'ORA.PA', 'ORSTED': 'ORSTED.CO',
    'PERNOD': 'RI.PA', 'PHILIPS': 'PHIA.AS', 'PROSUS': 'PRX.AS',
    'RANDSTAD': 'RAND.AS', 'RELX': 'REL.L', 'REPSOL': 'REP.MC', 'RIO': 'RIO.L',
    'ROLLSROYCE': 'RR.L', 'RWE': 'RWE.DE', 'SAINTGOBAIN': 'SGO.PA',
    'SAMPO': 'SAMPO.HE', 'SANDVIK': 'SAND.ST', 'SANOFI': 'SAN.PA',
    'SEB': 'SEB-A.ST', 'SIKA': 'SIKA.SW', 'SOCGEN': 'GLE.PA',
    'SOLVAY': 'SOLB.BR', 'SWISSRE': 'SREN.SW', 'TELECOMIT': 'TIT.MI',
    'TELEFONICA': 'TEF.MC', 'TELENOR': 'TEL.OL', 'TESCO': 'TSCO.L',
    'UBS': 'UBSG.SW', 'UCB': 'UCB.BR', 'UNICREDIT': 'UCG.MI', 'UPM': 'UPM.HE',
    'VEOLIA': 'VIE.PA', 'VESTAS': 'VWS.CO', 'VINCI': 'DG.PA',
    'VODAFONE': 'VOD.L', 'VOLVO': 'VOLV-B.ST', 'WOLTERS': 'WKL.AS',
    'ZALANDO': 'ZAL.DE', 'ZURICH': 'ZURN.SW',

    # RU MARKET (extra) - preferred shares, mid and small caps
    'ABIO': 'ABIO', 'ABRD': 'ABRD', 'AFKS': 'AFKS', 'AKRN': 'AKRN',
    'APTK': 'APTK', 'AQUA': 'AQUA', 'ARSA': 'ARSA', 'ASSB': 'ASSB',
    'AVAN': 'AVAN', 'BANE': 'BANE', 'BANEP': 'BANEP', 'BELU': 'BELU',
    'BRZL': 'BRZL', 'BSPBP': 'BSPBP', 'CARM': 'CARM', 'CHMK': 'CHMK',
    'CNTL': 'CNTL', 'CNTLP': 'CNTLP', 'DIAS': 'DIAS', 'DVEC': 'DVEC',
    'DZRD': 'DZRD', 'ELFV': 'ELFV', 'ENPG': 'ENPG', 'ETLN': 'ETLN',
    'EUTR': 'EUTR', 'GAZA': 'GAZA', 'GAZAP': 'GAZAP', 'GCHE': 'GCHE',
    'GEMA': 'GEMA', 'GEMC': 'GEMC', 'GTRK': 'GTRK', 'HNFG': 'HNFG',
    'IGST': 'IGST', 'IRKT': 'IRKT', 'IVAT': 'IVAT', 'KAZT': 'KAZT',
    'KAZTP': 'KAZTP', 'KCHE': 'KCHE', 'KGKC': 'KGKC', 'KLVZ': 'KLVZ',
    'KMAZ': 'KMAZ', 'KRKNP': 'KRKNP', 'KROT': 'KROT', 'KRSB': 'KRSB',
    'KUZB': 'KUZB', 'KZOS': 'KZOS', 'KZOSP': 'KZOSP', 'LEAS': 'LEAS',
    'LIFE': 'LIFE', 'LSNG': 'LSNG', 'LSNGP': 'LSNGP', 'MAGE': 'MAGE',
    'MBNK': 'MBNK', 'MDMG': 'MDMG', 'MFGS': 'MFGS', 'MGKL': 'MGKL',
    'MGTS': 'MGTS', 'MGTSP': 'MGTSP', 'MISB': 'MISB', 'MRKC': 'MRKC',
    'MRKK': 'MRKK', 'MRKP': 'MRKP', 'MRKS': 'MRKS', 'MRKU': 'MRKU',
    'MRKV': 'MRKV', 'MRKY': 'MRKY', 'MRKZ': 'MRKZ', 'MSRS': 'MSRS',
    'MTLRP': 'MTLRP', 'NAUK': 'NAUK', 'NFAZ': 'NFAZ', 'NKHP': 'NKHP',
    'NKNC': 'NKNC', 'NKNCP': 'NKNCP', 'NSVZ': 'NSVZ', 'OGKB': 'OGKB',
    'OKEY': 'OKEY', 'PAZA': 'PAZA', 'PMSB': 'PMSB', 'PRFN': 'PRFN',
    'PRMD': 'PRMD', 'RBCM': 'RBCM', 'RENI': 'RENI', 'RKKE': 'RKKE',
    'RNFT': 'RNFT', 'ROLO': 'ROLO', 'ROST': 'ROST', 'RTGZ': 'RTGZ',
    'RTKMP': 'RTKMP', 'RTSB': 'RTSB', 'RUSI': 'RUSI', 'RZSB': 'RZSB',
    'SARE': 'SARE', 'SBERP': 'SBERP', 'SELG': 'SELG', 'SFIN': 'SFIN',
    'SLEN': 'SLEN', 'SNGSP': 'SNGSP', 'SPBE': 'SPBE', 'STSB': 'STSB',
    'SVAV': 'SVAV', 'SVCB': 'SVCB', 'SVET': 'SVET', 'TASB': 'TASB',
    'TATNP': 'TATNP', 'TGKA': 'TGKA', 'TGKB': 'TGKB', 'TGKN': 'TGKN',
    'TNSE': 'TNSE', 'TORS': 'TORS', 'TRNFP': 'TRNFP', 'TTLK': 'TTLK',
    'UGLD': 'UGLD', 'UKUZ': 'UKUZ', 'UNAC': 'UNAC', 'URKZ': 'URKZ',
    'USBN': 'USBN', 'UWGN': 'UWGN', 'VGSB': 'VGSB', 'VJGZ': 'VJGZ',
    'VLHZ': 'VLHZ', 'VRSB': 'VRSB', 'VSEH': 'VSEH', 'VSMO': 'VSMO',
    'YAKG': 'YAKG', 'YKEN': 'YKEN', 'YRSB': 'YRSB', 'ZAYM': 'ZAYM',
    'ZILL': 'ZILL', 'ZVEZ': 'ZVEZ',

    # MOEX FORTS PERPETUAL FUTURES (zero expiration gaps, evening session)
    'USDRUBF': 'USDRUBF', 'EURRUBF': 'EURRUBF', 'CNYRUBF': 'CNYRUBF',
    'IMOEXF': 'IMOEXF', 'GLDRUBF': 'GLDRUBF', 'SBERF': 'SBERF', 'GAZPF': 'GAZPF',

    # MOEX GOVERNMENT BONDS & INDEX (TQOB / SNDX)
    'RGBI': 'RGBI',
    'OFZ26238': 'SU26238RMFS4', 'OFZ26243': 'SU26243RMFS4',
    'OFZ26244': 'SU26244RMFS2', 'OFZ26248': 'SU26248RMFS3',

    # CME 23/5 EQUITY, TREASURY & FX FUTURES
    'ES_F': 'ES=F', 'NQ_F': 'NQ=F', 'YM_F': 'YM=F', 'RTY_F': 'RTY=F',
    'ZN_F': 'ZN=F', 'ZB_F': 'ZB=F', 'ZF_F': 'ZF=F', 'ZT_F': 'ZT=F',
    'EUR_F': '6E=F', 'JPY_F': '6J=F', 'GBP_F': '6B=F', 'AUD_F': '6A=F',

    # TACTICAL VOLATILITY & LEVERAGED ETFS
    'TQQQ': 'TQQQ', 'SQQQ': 'SQQQ', 'SOXL': 'SOXL', 'SOXS': 'SOXS',
    'SPXL': 'SPXL', 'SPXS': 'SPXS', 'SVIX': 'SVIX', 'UVXY': 'UVXY',
    'TMF': 'TMF', 'BOIL': 'BOIL',

    # --- VERIFIED UNIVERSE EXPANSION (MOEX + GLOBAL) ---
    # MOEX TQBR equities & liquid BPIFs
    'AIIQ': 'AIIQ', 'AKBC': 'AKBC', 'AKFB': 'AKFB', 'AKGD': 'AKGD', 'AKGP': 'AKGP',
    'AKIE': 'AKIE', 'AKMB': 'AKMB', 'AKMC': 'AKMC', 'AKME': 'AKME', 'AKMM': 'AKMM',
    'AKMP': 'AKMP', 'AKPP': 'AKPP', 'AMFL': 'AMFL', 'AMGL': 'AMGL', 'AMIX': 'AMIX',
    'AMNR': 'AMNR', 'AMNY': 'AMNY', 'AMRE': 'AMRE', 'AMVD': 'AMVD', 'AMVY': 'AMVY',
    'APRI': 'APRI', 'BAZA': 'BAZA', 'BCSB': 'BCSB', 'BCSD': 'BCSD', 'BCSE': 'BCSE',
    'BCSG': 'BCSG', 'BCSR': 'BCSR', 'BCSW': 'BCSW', 'BLNG': 'BLNG', 'BNDB': 'BNDB',
    'BOND': 'BOND', 'BTBR': 'BTBR', 'CASH': 'CASH', 'CNRU': 'CNRU', 'CNYM': 'CNYM',
    'CORP': 'CORP', 'DATA': 'DATA', 'DELI': 'DELI', 'DIVD': 'DIVD', 'DOMRF': 'DOMRF',
    'DZRDP': 'DZRDP', 'EELT': 'EELT', 'ELMT': 'ELMT', 'EQMX': 'EQMX', 'EVRZ': 'EVRZ',
    'FESH': 'FESH', 'FLOW': 'FLOW', 'FMBR': 'FMBR', 'FMMM': 'FMMM', 'GECO': 'GECO',
    'GLRX': 'GLRX', 'GMKN': 'GMKN', 'GOOD': 'GOOD', 'HIMCP': 'HIMCP', 'INCB': 'INCB',
    'INFL': 'INFL', 'INGO': 'INGO', 'JNOSP': 'JNOSP', 'KCHEP': 'KCHEP', 'KGKCP': 'KGKCP',
    'KLSB': 'KLSB', 'KRSBP': 'KRSBP', 'LPSB': 'LPSB', 'LQDT': 'LQDT', 'LVHK': 'LVHK',
    'MFGSP': 'MFGSP', 'MISBP': 'MISBP', 'MRSB': 'MRSB', 'MSTT': 'MSTT', 'NFKL': 'NFKL',
    'NKSH': 'NKSH', 'OBLG': 'OBLG', 'OFZS': 'OFZS', 'OGLD': 'OGLD', 'OLIQ': 'OLIQ',
    'OMZZP': 'OMZZP', 'OZPH': 'OZPH', 'PMSBP': 'PMSBP', 'PSMM': 'PSMM', 'PSRB': 'PSRB',
    'RAGR': 'RAGR', 'RGSS': 'RGSS', 'ROBL': 'ROBL', 'SAFE': 'SAFE', 'SAGO': 'SAGO',
    'SAGOP': 'SAGOP', 'SBBC': 'SBBC', 'SBBY': 'SBBY', 'SBCB': 'SBCB', 'SBCN': 'SBCN',
    'SBDS': 'SBDS', 'SBFR': 'SBFR', 'SBGB': 'SBGB', 'SBGD': 'SBGD', 'SBHI': 'SBHI',
    'SBLB': 'SBLB', 'SBMM': 'SBMM', 'SBMX': 'SBMX', 'SBRB': 'SBRB', 'SBRS': 'SBRS',
    'SBSC': 'SBSC', 'SCLI': 'SCLI', 'SECR': 'SECR', 'SILA': 'SILA', 'SPRN': 'SPRN',
    'STME': 'STME', 'STSBP': 'STSBP', 'SUGB': 'SUGB', 'SVETP': 'SVETP', 'TBRU': 'TBRU',
    'TCNY': 'TCNY', 'TEUR': 'TEUR', 'TGLD': 'TGLD', 'TIRA': 'TIRA', 'TLCB': 'TLCB',
    'TMON': 'TMON', 'TMOS': 'TMOS', 'TOFZ': 'TOFZ', 'TOPS': 'TOPS', 'TPAY': 'TPAY',
    'TRUR': 'TRUR', 'TUSD': 'TUSD', 'TUZA': 'TUZA', 'VDOR': 'VDOR', 'WFLO': 'WFLO',
    'WFUT': 'WFUT', 'WOFZ': 'WOFZ', 'WUSD': 'WUSD', 'YRSBP': 'YRSBP', 'YUAN': 'YUAN',
    # MOEX FORTS perpetual futures
    'AAOIF': 'AAOIF', 'ABNBF': 'ABNBF', 'ADBEF': 'ADBEF', 'ALABF': 'ALABF', 'AMDF': 'AMDF',
    'AMZNF': 'AMZNF', 'ANTF': 'ANTF', 'APPF': 'APPF', 'ARMF': 'ARMF', 'BEF': 'BEF',
    'BIIBF': 'BIIBF', 'BSXF': 'BSXF', 'BTCUSDF': 'BTCUSDF', 'CIENF': 'CIENF', 'CMGF': 'CMGF',
    'COHRF': 'COHRF', 'COINF': 'COINF', 'CRCLF': 'CRCLF', 'CRDOF': 'CRDOF', 'CRWDF': 'CRWDF',
    'CRWVF': 'CRWVF', 'CVNAF': 'CVNAF', 'DASHF': 'DASHF', 'DDOGF': 'DDOGF', 'DUOLF': 'DUOLF',
    'ETHUSDF': 'ETHUSDF', 'GTLBF': 'GTLBF', 'HOODF': 'HOODF', 'INTCF': 'INTCF', 'IRENF': 'IRENF',
    'LITEF': 'LITEF', 'LULUF': 'LULUF', 'MRNAF': 'MRNAF', 'MSTRF': 'MSTRF', 'NBISF': 'NBISF',
    'NFLXF': 'NFLXF', 'NOWF': 'NOWF', 'ONF': 'ONF', 'PANWF': 'PANWF', 'QQQF': 'QQQF',
    'RDDTF': 'RDDTF', 'RGBIF': 'RGBIF', 'SHOPF': 'SHOPF', 'SLVRUBF': 'SLVRUBF', 'SMCIF': 'SMCIF',
    'SNDKF': 'SNDKF', 'SNOWF': 'SNOWF', 'SOLUSDF': 'SOLUSDF', 'SPOTF': 'SPOTF', 'TEAMF': 'TEAMF',
    'TRXUSDF': 'TRXUSDF', 'TSLAF': 'TSLAF', 'TTWOF': 'TTWOF', 'UBERF': 'UBERF', 'UF': 'UF',
    'XRPUSDF': 'XRPUSDF',
    # MOEX OFZ government bonds (TQOB)
    'OFZ26207': 'SU26207RMFS9', 'OFZ26212': 'SU26212RMFS9', 'OFZ26218': 'SU26218RMFS6', 'OFZ26221': 'SU26221RMFS0', 'OFZ26224': 'SU26224RMFS4',
    'OFZ26225': 'SU26225RMFS1', 'OFZ26228': 'SU26228RMFS5', 'OFZ26230': 'SU26230RMFS1', 'OFZ26232': 'SU26232RMFS7', 'OFZ26233': 'SU26233RMFS5',
    'OFZ26235': 'SU26235RMFS0', 'OFZ26236': 'SU26236RMFS8', 'OFZ26237': 'SU26237RMFS6', 'OFZ26239': 'SU26239RMFS2', 'OFZ26240': 'SU26240RMFS0',
    'OFZ26241': 'SU26241RMFS8', 'OFZ26242': 'SU26242RMFS6', 'OFZ26245': 'SU26245RMFS9', 'OFZ26246': 'SU26246RMFS7', 'OFZ26247': 'SU26247RMFS5',
    'OFZ26249': 'SU26249RMFS1', 'OFZ26250': 'SU26250RMFS9', 'OFZ26251': 'SU26251RMFS7', 'OFZ26252': 'SU26252RMFS5', 'OFZ26253': 'SU26253RMFS3',
    'OFZ26254': 'SU26254RMFS1',
    # US equities, REITs, utilities & global ADRs
    'A': 'A', 'AAP': 'AAP', 'ACGL': 'ACGL', 'ACHR': 'ACHR', 'ACLS': 'ACLS',
    'ACN': 'ACN', 'ADSK': 'ADSK', 'AEM': 'AEM', 'AJG': 'AJG', 'AKAM': 'AKAM',
    'ALAB': 'ALAB', 'ALB': 'ALB', 'ALGN': 'ALGN', 'ALNY': 'ALNY', 'AMCR': 'AMCR',
    'AME': 'AME', 'AMKR': 'AMKR', 'AMP': 'AMP', 'AMX': 'AMX', 'AN': 'AN',
    'ANSS': 'ANSS', 'APA': 'APA', 'APO': 'APO', 'APP': 'APP', 'ARE': 'ARE',
    'ARES': 'ARES', 'ASTS': 'ASTS', 'ASX': 'ASX', 'ATO': 'ATO', 'AUR': 'AUR',
    'AVY': 'AVY', 'AWK': 'AWK', 'AXON': 'AXON', 'BALL': 'BALL', 'BAM': 'BAM',
    'BARRICK': 'B', 'BAX': 'BAX', 'BBD': 'BBD', 'BBY': 'BBY', 'BCH_ADR': 'BCH',
    'BDX': 'BDX', 'BEKE': 'BEKE', 'BF-B': 'BF-B', 'BHP': 'BHP', 'BILL': 'BILL',
    'BIO': 'BIO', 'BIRK': 'BIRK', 'BKR': 'BKR', 'BKU': 'BKU', 'BLDR': 'BLDR',
    'BMA': 'BMA', 'BMO': 'BMO', 'BMRN': 'BMRN', 'BN': 'BN', 'BNS': 'BNS',
    'BR': 'BR', 'BRO': 'BRO', 'BSBR': 'BSBR', 'BURL': 'BURL', 'BX': 'BX',
    'BXP': 'BXP', 'CAG': 'CAG', 'CAH': 'CAH', 'CARR': 'CARR', 'CAVA': 'CAVA',
    'CBOE': 'CBOE', 'CCJ': 'CCJ', 'CDNS': 'CDNS', 'CE': 'CE', 'CELH': 'CELH',
    'CG': 'CG', 'CHD': 'CHD', 'CHRW': 'CHRW', 'CHT': 'CHT', 'CHTR': 'CHTR',
    'CHWY': 'CHWY', 'CIB': 'CIB', 'CIFR': 'CIFR', 'CINF': 'CINF', 'CLSK': 'CLSK',
    'CLX': 'CLX', 'CM': 'CM', 'CMCSA': 'CMCSA', 'CNC': 'CNC', 'CNI': 'CNI',
    'CNP': 'CNP', 'CNQ': 'CNQ', 'COHR': 'COHR', 'COO': 'COO', 'COR': 'COR',
    'CORZ': 'CORZ', 'CP': 'CP', 'CPB': 'CPB', 'CPRT': 'CPRT', 'CPT': 'CPT',
    'CRL': 'CRL', 'CROX': 'CROX', 'CRUS': 'CRUS', 'CTAS': 'CTAS', 'CTSH': 'CTSH',
    'CTVA': 'CTVA', 'CUBE': 'CUBE', 'CVNA': 'CVNA', 'CZR': 'CZR', 'DECK': 'DECK',
    'DGX': 'DGX', 'DHI': 'DHI', 'DKNG': 'DKNG', 'DNN': 'DNN', 'DOC': 'DOC',
    'DOCN': 'DOCN', 'DOCU': 'DOCU', 'DOV': 'DOV', 'DRI': 'DRI', 'DT': 'DT',
    'DUOL': 'DUOL', 'DVA': 'DVA', 'DVN': 'DVN', 'DXCM': 'DXCM', 'EBAY': 'EBAY',
    'EFX': 'EFX', 'EG': 'EG', 'EME': 'EME', 'EMN': 'EMN', 'ENB': 'ENB',
    'ENTG': 'ENTG', 'EOG': 'EOG', 'EPAM': 'EPAM', 'EQT': 'EQT', 'ESS': 'ESS',
    'ESTC': 'ESTC', 'ETSY': 'ETSY', 'EW': 'EW', 'EWBC': 'EWBC', 'EXPD': 'EXPD',
    'EXPE': 'EXPE', 'EXR': 'EXR', 'FANG': 'FANG', 'FDS': 'FDS', 'FFIV': 'FFIV',
    'FHN': 'FHN', 'FICO': 'FICO', 'FIS': 'FIS', 'FIVEBELOW': 'FIVE', 'FLEX': 'FLEX',
    'FMC': 'FMC', 'FMX': 'FMX', 'FNV': 'FNV', 'FOXA': 'FOXA', 'FR': 'FR',
    'FRT': 'FRT', 'FTNT': 'FTNT', 'FTV': 'FTV', 'FUTU': 'FUTU', 'GDDY': 'GDDY',
    'GEHC': 'GEHC', 'GEN': 'GEN', 'GGAL': 'GGAL', 'GL': 'GL', 'GLPI': 'GLPI',
    'GNRC': 'GNRC', 'GPC': 'GPC', 'GPN': 'GPN', 'GRMN': 'GRMN', 'GTLB': 'GTLB',
    'HAL': 'HAL', 'HAS': 'HAS', 'HCA': 'HCA', 'HEI': 'HEI', 'HIG': 'HIG',
    'HII': 'HII', 'HPE': 'HPE', 'HPQ': 'HPQ', 'HR': 'HR', 'HRL': 'HRL',
    'HSIC': 'HSIC', 'HST': 'HST', 'HTHT': 'HTHT', 'HUBS': 'HUBS', 'IBKR': 'IBKR',
    'IDXX': 'IDXX', 'IEX': 'IEX', 'IFF': 'IFF', 'ILMN': 'ILMN', 'INCY': 'INCY',
    'INVH': 'INVH', 'IONQ': 'IONQ', 'IOT': 'IOT', 'IP': 'IP', 'IQ': 'IQ',
    'IQV': 'IQV', 'IR': 'IR', 'IREN': 'IREN', 'IRM': 'IRM', 'ITUB': 'ITUB',
    'IX': 'IX', 'JACK': 'JACK', 'JBHT': 'JBHT', 'JBL': 'JBL', 'JOBY': 'JOBY',
    'KDP': 'KDP', 'KEP': 'KEP', 'KIM': 'KIM', 'KKR': 'KKR', 'KMI': 'KMI',
    'KMX': 'KMX', 'KNX': 'KNX', 'KOF': 'KOF', 'L': 'L', 'LAD': 'LAD',
    'LDOS': 'LDOS', 'LEN': 'LEN', 'LH': 'LH', 'LITE': 'LITE', 'LNG': 'LNG',
    'LPL': 'LPL', 'LPLA': 'LPLA', 'LSCC': 'LSCC', 'LVS': 'LVS', 'LW': 'LW',
    'LYB': 'LYB', 'MAA': 'MAA', 'MARA': 'MARA', 'MAS': 'MAS', 'MAT': 'MAT',
    'MBLY': 'MBLY', 'MCHP': 'MCHP', 'MFC': 'MFC', 'MFG': 'MFG', 'MGM': 'MGM',
    'MKC': 'MKC', 'MNSO': 'MNSO', 'MNST': 'MNST', 'MOH': 'MOH', 'MP': 'MP',
    'MPC': 'MPC', 'MSI': 'MSI', 'MTB': 'MTB', 'MTD': 'MTD', 'MTSI': 'MTSI',
    'MTZ': 'MTZ', 'NBIX': 'NBIX', 'NMR': 'NMR', 'NNE': 'NNE', 'NRG': 'NRG',
    'NTAP': 'NTAP', 'NTDOY': 'NTDOY', 'NTR': 'NTR', 'NU': 'NU', 'NVR': 'NVR',
    'NWSA': 'NWSA', 'NXE': 'NXE', 'ODFL': 'ODFL', 'OGE': 'OGE', 'OKE': 'OKE',
    'OKTA': 'OKTA', 'OMC': 'OMC', 'ONON': 'ONON', 'ONTO': 'ONTO', 'OTIS': 'OTIS',
    'OWL': 'OWL', 'PAGS': 'PAGS', 'PAM': 'PAM', 'PATH': 'PATH', 'PAYC': 'PAYC',
    'PAYX': 'PAYX', 'PB': 'PB', 'PBR': 'PBR', 'PCVX': 'PCVX', 'PHM': 'PHM',
    'PKG': 'PKG', 'PKX': 'PKX', 'PM': 'PM', 'PNR': 'PNR', 'PNW': 'PNW',
    'PODD': 'PODD', 'POOL': 'POOL', 'POWI': 'POWI', 'PSX': 'PSX', 'PTC': 'PTC',
    'PVH': 'PVH', 'PWR': 'PWR', 'PZZA': 'PZZA', 'QBTS': 'QBTS', 'QSR': 'QSR',
    'QUBT': 'QUBT', 'RDY': 'RDY', 'REG': 'REG', 'REXR': 'REXR', 'RGLD': 'RGLD',
    'RGTI': 'RGTI', 'RIOT': 'RIOT', 'RJF': 'RJF', 'RKLB': 'RKLB', 'RL': 'RL',
    'RMBS': 'RMBS', 'RMD': 'RMD', 'RNR': 'RNR', 'ROL': 'ROL', 'ROP': 'ROP',
    'RS': 'RS', 'RVTY': 'RVTY', 'RY': 'RY', 'SAIA': 'SAIA', 'SCCO': 'SCCO',
    'SEAGATE': 'STX', 'SHG': 'SHG', 'SIRI': 'SIRI', 'SJM': 'SJM', 'SLAB': 'SLAB',
    'SLF': 'SLF', 'SMMT': 'SMMT', 'SMR': 'SMR', 'SNA': 'SNA', 'SNPS': 'SNPS',
    'SOUN': 'SOUN', 'SQM': 'SQM', 'SRPT': 'SRPT', 'STE': 'STE', 'STLD': 'STLD',
    'STNE': 'STNE', 'STZ': 'STZ', 'SU': 'SU', 'SWK': 'SWK', 'SWKS': 'SWKS',
    'SYF': 'SYF', 'TAK': 'TAK', 'TAP': 'TAP', 'TD': 'TD', 'TDY': 'TDY',
    'TFX': 'TFX', 'TIGR': 'TIGR', 'TME': 'TME', 'TMUS': 'TMUS', 'TOL': 'TOL',
    'TOST': 'TOST', 'TPL': 'TPL', 'TPR': 'TPR', 'TRGP': 'TRGP', 'TRMB': 'TRMB',
    'TRP': 'TRP', 'TRU': 'TRU', 'TSCO': 'TSCO', 'TTD': 'TTD', 'TW': 'TW',
    'TWLO': 'TWLO', 'TXRH': 'TXRH', 'TXT': 'TXT', 'TYL': 'TYL', 'T_US': 'T',
    'UDR': 'UDR', 'UEC': 'UEC', 'UHS': 'UHS', 'ULTA': 'ULTA', 'UPST': 'UPST',
    'UTHR': 'UTHR', 'VALE': 'VALE', 'VEEV': 'VEEV', 'VFC': 'VFC', 'VICI': 'VICI',
    'VIK': 'VIK', 'VIPS': 'VIPS', 'VIRT': 'VIRT', 'VIST': 'VIST', 'VLO': 'VLO',
    'VMI': 'VMI', 'VNO': 'VNO', 'VRSK': 'VRSK', 'VRSN': 'VRSN', 'VZ': 'VZ',
    'W': 'W', 'WAT': 'WAT', 'WDC': 'WDC', 'WDS': 'WDS', 'WEN': 'WEN',
    'WHR': 'WHR', 'WING': 'WING', 'WLK': 'WLK', 'WMB': 'WMB', 'WPM': 'WPM',
    'WRB': 'WRB', 'WTFC': 'WTFC', 'WTW': 'WTW', 'WY': 'WY', 'WYNN': 'WYNN',
    'XP': 'XP', 'XPO': 'XPO', 'XYL': 'XYL', 'XYZ': 'XYZ', 'YMM': 'YMM',
    'YPF': 'YPF', 'ZBH': 'ZBH', 'ZBRA': 'ZBRA', 'ZM': 'ZM', 'ZTO': 'ZTO',
    # European blue chips (DE/FR/CH/UK/ES/IT/NL/BE/AT/Nordics/CEE)
    'ABF': 'ABF.L', 'AC': 'AC.PA', 'ACS': 'ACS.MC', 'AFX': 'AFX.DE', 'AGS': 'AGS.BR',
    'AKRBP': 'AKRBP.OL', 'AKZA': 'AKZA.AS', 'ALC': 'ALC.SW', 'ALCON': 'ALC.SW', 'ALE': 'ALE.WA',
    'ALFA': 'ALFA.ST', 'ALO': 'ALO.PA', 'AMS_ES': 'AMS.MC', 'ANTO': 'ANTO.L', 'ASM_NL': 'ASM.AS',
    'ASRNL': 'ASRNL.AS', 'ATCO_B': 'ATCO-B.ST', 'AV_UK': 'AV.L', 'BAE': 'BA.L', 'BAER': 'BAER.SW',
    'BAMI': 'BAMI.MI', 'BEI': 'BEI.DE', 'BESI': 'BESI.AS', 'BNR': 'BNR.DE', 'BNZL': 'BNZL.L',
    'BOL': 'BOL.ST', 'BT_UK': 'BT-A.L', 'BVI': 'BVI.PA', 'CABK': 'CABK.MC', 'CARL_B': 'CARL-B.CO',
    'CBK': 'CBK.DE', 'CDR': 'CDR.WA', 'CEZ': 'CEZ.PR', 'CLNX': 'CLNX.MC', 'COLO_B': 'COLO-B.CO',
    'CPG': 'CPG.L', 'DANSKE': 'DANSKE.CO', 'DEMANT': 'DEMANT.CO', 'DNP': 'DNP.WA', 'DSY': 'DSY.PA',
    'DTG': 'DTG.DE', 'EDEN': 'EDEN.PA', 'ELE': 'ELE.MC', 'EN': 'EN.PA', 'ENR': 'ENR.DE',
    'EPI': 'EPI-A.ST', 'ERF': 'ERF.PA', 'ESSITY': 'ESSITY-B.ST', 'EVK': 'EVK.DE', 'EVO': 'EVO.ST',
    'EXOR': 'EXO.AS', 'EXPN': 'EXPN.L', 'FBK': 'FBK.MI', 'FER': 'FER.MC', 'FGR': 'FGR.PA',
    'FME': 'FME.DE', 'FRE': 'FRE.DE', 'G1A': 'G1A.DE', 'GEBN': 'GEBN.SW', 'GMAB': 'GMAB.CO',
    'GRF': 'GRF.MC', 'HAG': 'HAG.DE', 'HALEON': 'HLN.L', 'HEI_DE': 'HEI.DE', 'HEXA': 'HEXA-B.ST',
    'HFG': 'HFG.DE', 'HLMA': 'HLMA.L', 'HNR1': 'HNR1.DE', 'HO': 'HO.PA', 'HOLN': 'HOLN.SW',
    'IHG': 'IHG.L', 'III': 'III.L', 'IMCD': 'IMCD.AS', 'IMT': 'IMB.L', 'INF_UK': 'INF.L',
    'JD_UK': 'JD.L', 'KBX': 'KBX.DE', 'KESKOB': 'KESKOB.HE', 'KGF': 'KGF.L', 'KGH': 'KGH.WA',
    'KNEBV': 'KNEBV.HE', 'KOG': 'KOG.OL', 'LDO_MI': 'LDO.MI', 'LEG': 'LEG.DE', 'LGEN': 'LGEN.L',
    'LISN': 'LISN.SW', 'LOGN': 'LOGN.SW', 'LONN': 'LONN.SW', 'LPP': 'LPP.WA', 'LR': 'LR.PA',
    'MB': 'MB.MI', 'MNG': 'MNG.L', 'MONC': 'MONC.MI', 'MOWI': 'MOWI.OL', 'MTX': 'MTX.DE',
    'MT_EU': 'MT.AS', 'NESTE': 'NESTE.HE', 'NEXT': 'NXT.L', 'NIBE': 'NIBE-B.ST', 'NN_NL': 'NN.AS',
    'NSISB': 'NSIS-B.CO', 'NTGY': 'NTGY.MC', 'NWG': 'NWG.L', 'ORK': 'ORK.OL', 'ORNBV': 'ORNBV.HE',
    'OTP': 'OTP.BD', 'PAH3': 'PAH3.DE', 'PEO': 'PEO.WA', 'PGHN': 'PGHN.SW', 'PKN': 'PKN.WA',
    'PKO': 'PKO.WA', 'PNDORA': 'PNDORA.CO', 'PRU_UK': 'PRU.L', 'PRY': 'PRY.MI', 'PST': 'PST.MI',
    'PUB': 'PUB.PA', 'PUM': 'PUM.DE', 'PZU': 'PZU.WA', 'QIA': 'QIA.DE', 'RACE_MI': 'RACE.MI',
    'RHM': 'RHM.DE', 'RKT': 'RKT.L', 'RNO': 'RNO.PA', 'SAF': 'SAF.PA', 'SBRY': 'SBRY.L',
    'SCMN': 'SCMN.SW', 'SGE': 'SGE.L', 'SGSN': 'SGSN.SW', 'SHB_A': 'SHB-A.ST', 'SKA_B': 'SKA-B.ST',
    'SLHN': 'SLHN.SW', 'SMT': 'SMT.L', 'SOON': 'SOON.SW', 'SPX_UK': 'SPX.L', 'SRG': 'SRG.MI',
    'SRT3': 'SRT3.DE', 'SSE': 'SSE.L', 'STAN': 'STAN.L', 'STB': 'STB.OL', 'STERV': 'STERV.HE',
    'STLAM': 'STLAM.MI', 'STMN': 'STMN.SW', 'STMPA': 'STMPA.PA', 'SWED_A': 'SWED-A.ST', 'SY1': 'SY1.DE',
    'SYENS': 'SYENS.BR', 'TELIA': 'TELIA.ST', 'TEN': 'TEN.MI', 'TEP': 'TEP.PA', 'TKA': 'TKA.DE',
    'TRN': 'TRN.MI', 'TRYG': 'TRYG.CO', 'URW': 'URW.PA', 'VACN': 'VACN.SW', 'VER': 'VER.VI',
    'VIV': 'VIV.PA', 'VNA': 'VNA.DE', 'VOE': 'VOE.VI', 'WIE': 'WIE.VI', 'WPP': 'WPP.L',
    'WRT1V': 'WRT1V.HE', 'YAR': 'YAR.OL',
    # Forex crosses & emerging-market pairs
    'AUDSGD': 'AUDSGD=X', 'CADCHF': 'CADCHF=X', 'CHFSGD': 'CHFSGD=X', 'EURCZK': 'EURCZK=X', 'EURHUF': 'EURHUF=X',
    'EURMXN': 'EURMXN=X', 'EURNOK': 'EURNOK=X', 'EURPLN': 'EURPLN=X', 'EURSEK': 'EURSEK=X', 'EURSGD': 'EURSGD=X',
    'EURTRY': 'EURTRY=X', 'EURZAR': 'EURZAR=X', 'GBPSGD': 'GBPSGD=X', 'GBPZAR': 'GBPZAR=X', 'MXNJPY': 'MXNJPY=X',
    'NOKJPY': 'NOKJPY=X', 'NZDCAD': 'NZDCAD=X', 'NZDCHF': 'NZDCHF=X', 'NZDSGD': 'NZDSGD=X', 'PLNJPY': 'PLNJPY=X',
    'SEKJPY': 'SEKJPY=X', 'SGDJPY': 'SGDJPY=X', 'TRYJPY': 'TRYJPY=X', 'USDBRL': 'BRL=X', 'USDCLP': 'CLP=X',
    'USDCOP': 'COP=X', 'USDCZK': 'CZK=X', 'USDHKD': 'HKD=X', 'USDHUF': 'HUF=X', 'USDIDR': 'IDR=X',
    'USDILS': 'ILS=X', 'USDINR': 'INR=X', 'USDKRW': 'KRW=X', 'USDMYR': 'MYR=X', 'USDPHP': 'PHP=X',
    'USDTHB': 'THB=X', 'USDTWD': 'TWD=X', 'ZARJPY': 'ZARJPY=X',
    # World equity & sector indices
    'BIST100': 'XU100.IS', 'COLCAP': 'ICOLCAP.CL', 'FANGPLUS': '^NYFANG', 'FTSE250': '^FTMC', 'HSCEI': '^HSCE',
    'J200': '^J203.JO', 'KOSDAQ': '^KQ11', 'NSEBANK': '^NSEBANK', 'OMXC25': '^OMXC25', 'OMXH25': '^OMXH25',
    'SP600': '^SP600', 'TECDAX': '^TECDAX',
    # CME 23/5 micro, FX, metals & crypto futures
    'BTC_F': 'BTC=F', 'CAD_F': '6C=F', 'CHF_F': '6S=F', 'ETH_F': 'ETH=F', 'M2K_F': 'M2K=F',
    'MES_F': 'MES=F', 'MNQ_F': 'MNQ=F', 'MXN_F': '6M=F', 'MYM_F': 'MYM=F', 'NIKKEI_F': 'NIY=F',
    'NZD_F': '6N=F', 'SIL_F': 'SIL=F',
    # Crypto (verified liquid on both Binance USDT and Yahoo)
    'AERO': 'AERO-USD', 'BOME': 'BOME-USD', 'CKB': 'CKB-USD', 'EIGEN': 'EIGEN-USD', 'ENJ': 'ENJ-USD',
    'ETHFI': 'ETHFI-USD', 'HYPE': 'HYPE32196-USD', 'INIT': 'INIT-USD', 'JST': 'JST-USD', 'KAVA': 'KAVA-USD',
    'MINA': 'MINA-USD', 'PNUT': 'PNUT-USD', 'QNT': 'QNT-USD', 'RAY': 'RAY-USD', 'STRK': 'STRK22691-USD',
    'TURBO': 'TURBO-USD', 'XAUT': 'XAUT-USD', 'ZEC': 'ZEC-USD', 'ZRO': 'ZRO26997-USD',
    # Broad, country & factor ETFs
    'AAXJ': 'AAXJ', 'ACWI': 'ACWI', 'ARGT': 'ARGT', 'ASHR': 'ASHR', 'CXSE': 'CXSE',
    'DIVO': 'DIVO', 'DVY': 'DVY', 'ECH': 'ECH', 'EIDO': 'EIDO', 'EIS': 'EIS',
    'ENZL': 'ENZL', 'EPHE': 'EPHE', 'EPI_ETF': 'EPI', 'EPOL': 'EPOL', 'EPU': 'EPU',
    'EWD': 'EWD', 'EWI': 'EWI', 'EWK': 'EWK', 'EWL': 'EWL', 'EWM': 'EWM',
    'EWN': 'EWN', 'EWO': 'EWO', 'EWP': 'EWP', 'EWQ': 'EWQ', 'EWS': 'EWS',
    'EWX': 'EWX', 'FEZ': 'FEZ', 'FLBR': 'FLBR', 'GREK': 'GREK', 'HDV': 'HDV',
    'IEUR': 'IEUR', 'IVV': 'IVV', 'IXUS': 'IXUS', 'JEPI': 'JEPI', 'JEPQ': 'JEPQ',
    'KSA': 'KSA', 'MCHI': 'MCHI', 'MDY': 'MDY', 'MTUM': 'MTUM', 'PGJ': 'PGJ',
    'QAT': 'QAT', 'QUAL': 'QUAL', 'QYLD': 'QYLD', 'RSP': 'RSP', 'SDY': 'SDY',
    'SMIN': 'SMIN', 'SPHD': 'SPHD', 'SPLV': 'SPLV', 'THD': 'THD', 'UAE': 'UAE',
    'USMV': 'USMV', 'VAW': 'VAW', 'VB': 'VB', 'VBK': 'VBK', 'VBR': 'VBR',
    'VCR': 'VCR', 'VDC': 'VDC', 'VDE': 'VDE', 'VFH': 'VFH', 'VGK': 'VGK',
    'VGT': 'VGT', 'VHT': 'VHT', 'VIG': 'VIG', 'VIS': 'VIS', 'VLUE': 'VLUE',
    'VNM': 'VNM', 'VOO': 'VOO', 'VOX': 'VOX', 'VPU': 'VPU', 'VT': 'VT',
    'VTV': 'VTV', 'VUG': 'VUG', 'VXUS': 'VXUS', 'VYM': 'VYM',
    # Bond & fixed-income ETFs
    'ANGL': 'ANGL', 'BIL': 'BIL', 'BKLN': 'BKLN', 'EDV': 'EDV', 'EMLC': 'EMLC',
    'FLOT_ETF': 'FLOT', 'GOVT': 'GOVT', 'IGIB': 'IGIB', 'IGLB': 'IGLB', 'IGSB': 'IGSB',
    'MBB': 'MBB', 'PFF': 'PFF', 'SGOV': 'SGOV', 'SJNK': 'SJNK', 'SRLN': 'SRLN',
    'USFR': 'USFR', 'VGIT': 'VGIT', 'VGLT': 'VGLT', 'VGSH': 'VGSH', 'VMBS': 'VMBS',
    'VWOB': 'VWOB', 'ZROZ': 'ZROZ',
    # Commodity & currency ETFs
    'BNO': 'BNO', 'CANE': 'CANE', 'DBB': 'DBB', 'DBE': 'DBE', 'FXA': 'FXA',
    'FXB': 'FXB', 'FXC': 'FXC', 'FXF': 'FXF', 'IAU': 'IAU', 'PHYS': 'PHYS',
    'PSLV': 'PSLV', 'SGOL': 'SGOL', 'SOYB': 'SOYB', 'SPPP': 'SPPP', 'UDN': 'UDN',
    'USL': 'USL',
    # Thematic ETFs
    'AIQ': 'AIQ', 'ARKF': 'ARKF', 'ARKG': 'ARKG', 'ARKQ': 'ARKQ', 'ARKW': 'ARKW',
    'BITO': 'BITO', 'BOTZ': 'BOTZ', 'BUG': 'BUG', 'CHAT': 'CHAT', 'CIBR': 'CIBR',
    'CLOU': 'CLOU', 'COPX': 'COPX', 'DRIV': 'DRIV', 'ETHA': 'ETHA', 'FAN': 'FAN',
    'FBTC': 'FBTC', 'FINX': 'FINX', 'GBTC': 'GBTC', 'GRID': 'GRID', 'HACK': 'HACK',
    'IDRV': 'IDRV', 'IGV': 'IGV', 'ITA': 'ITA', 'KBE': 'KBE', 'KCE': 'KCE',
    'KIE': 'KIE', 'KRE': 'KRE', 'MOO': 'MOO', 'NLR': 'NLR', 'OIH': 'OIH',
    'PBW': 'PBW', 'PHO': 'PHO', 'PPA': 'PPA', 'QCLN': 'QCLN', 'REMX': 'REMX',
    'ROBO': 'ROBO', 'SIL': 'SIL', 'SILJ': 'SILJ', 'SKYY': 'SKYY', 'SLX': 'SLX',
    'UFO': 'UFO', 'URNM': 'URNM', 'XES': 'XES', 'XHB': 'XHB', 'XME': 'XME',
    'XOP': 'XOP', 'XRT': 'XRT',
    # Tactical leveraged & inverse ETFs
    'AGQ': 'AGQ', 'CURE': 'CURE', 'DFEN': 'DFEN', 'DOG': 'DOG', 'DPST': 'DPST',
    'DRIP': 'DRIP', 'DUST': 'DUST', 'FAS': 'FAS', 'FAZ': 'FAZ', 'FNGD': 'FNGD',
    'FNGU': 'FNGU', 'GUSH': 'GUSH', 'JDST': 'JDST', 'JNUG': 'JNUG', 'KOLD': 'KOLD',
    'LABD': 'LABD', 'LABU': 'LABU', 'NAIL': 'NAIL', 'NUGT': 'NUGT', 'PSQ': 'PSQ',
    'QLD': 'QLD', 'RWM': 'RWM', 'SCO': 'SCO', 'SDOW': 'SDOW', 'SDS': 'SDS',
    'SH': 'SH', 'SPXU': 'SPXU', 'SSO': 'SSO', 'SVXY': 'SVXY', 'TBT': 'TBT',
    'TECL': 'TECL', 'TECS': 'TECS', 'TMV': 'TMV', 'TNA': 'TNA', 'TZA': 'TZA',
    'UCO': 'UCO', 'UDOW': 'UDOW', 'UPRO_ETF': 'UPRO', 'VIXY': 'VIXY', 'VXX': 'VXX',
    'YANG': 'YANG', 'YINN': 'YINN', 'ZSL': 'ZSL',
}

MOEX_FORTS_ASSETS = [
    "USDRUBF", "EURRUBF", "CNYRUBF", "IMOEXF", "GLDRUBF", "SBERF", "GAZPF",
    "AAOIF", "ABNBF", "ADBEF", "ALABF", "AMDF", "AMZNF", "ANTF", "APPF",
    "ARMF", "BEF", "BIIBF", "BSXF", "BTCUSDF", "CIENF", "CMGF", "COHRF",
    "COINF", "CRCLF", "CRDOF", "CRWDF", "CRWVF", "CVNAF", "DASHF", "DDOGF",
    "DUOLF", "ETHUSDF", "GTLBF", "HOODF", "INTCF", "IRENF", "LITEF", "LULUF",
    "MRNAF", "MSTRF", "NBISF", "NFLXF", "NOWF", "ONF", "PANWF", "QQQF",
    "RDDTF", "RGBIF", "SHOPF", "SLVRUBF", "SMCIF", "SNDKF", "SNOWF", "SOLUSDF",
    "SPOTF", "TEAMF", "TRXUSDF", "TSLAF", "TTWOF", "UBERF", "UF", "XRPUSDF",
]
MOEX_BONDS_ASSETS = [
    "RGBI", "OFZ26238", "OFZ26243", "OFZ26244", "OFZ26248",
    "OFZ26207", "OFZ26212", "OFZ26218", "OFZ26221", "OFZ26224", "OFZ26225", "OFZ26228", "OFZ26230",
    "OFZ26232", "OFZ26233", "OFZ26235", "OFZ26236", "OFZ26237", "OFZ26239", "OFZ26240", "OFZ26241",
    "OFZ26242", "OFZ26245", "OFZ26246", "OFZ26247", "OFZ26249", "OFZ26250", "OFZ26251", "OFZ26252",
    "OFZ26253", "OFZ26254",
]

# Keys fetched from MOEX rather than Yahoo. data_engine reads this; it used to
# keep a second copy of the list, and a ticker added to FULL_ASSET_MAP but not
# to that copy was fetched from Yahoo, returned nothing and stayed stale.
MOEX_ASSETS = [
    "IMOEX", "SBER", "GAZP", "LKOH", "ROSN", "NVTK", "TATN", "SNGS", "PLZL",
    "SIBN", "MGNT", "TCSG", "VTBR", "BSPB", "MOEX_EX", "CBOM", "YNDX", "OZON",
    "VKCO", "POSI", "MTSS", "RTKM", "HHRU", "SOFL", "ASTR", "WUSH", "CHMF",
    "NLMK", "MAGN", "RUAL", "ALRS", "TRMK", "MTLR", "RASP", "IRAO", "HYDR",
    "FLOT", "AFLT", "PIKK", "FEES", "UPRO", "MSNG", "NMTP", "PHOR", "SGZH",
    "FIVE", "FIXP", "LENT", "MVID", "SMLT", "LSRG", "ABIO", "ABRD", "AFKS",
    "AKRN", "APTK", "AQUA", "ARSA", "ASSB", "AVAN", "BANE", "BANEP", "BELU",
    "BRZL", "BSPBP", "CARM", "CHMK", "CNTL", "CNTLP", "DIAS", "DVEC", "DZRD",
    "ELFV", "ENPG", "ETLN", "EUTR", "GAZA", "GAZAP", "GCHE", "GEMA", "GEMC",
    "GTRK", "HNFG", "IGST", "IRKT", "IVAT", "KAZT", "KAZTP", "KCHE", "KGKC",
    "KLVZ", "KMAZ", "KRKNP", "KROT", "KRSB", "KUZB", "KZOS", "KZOSP", "LEAS",
    "LIFE", "LSNG", "LSNGP", "MAGE", "MBNK", "MDMG", "MFGS", "MGKL", "MGTS",
    "MGTSP", "MISB", "MRKC", "MRKK", "MRKP", "MRKS", "MRKU", "MRKV", "MRKY",
    "MRKZ", "MSRS", "MTLRP", "NAUK", "NFAZ", "NKHP", "NKNC", "NKNCP", "NSVZ",
    "OGKB", "OKEY", "PAZA", "PMSB", "PRFN", "PRMD", "RBCM", "RENI", "RKKE",
    "RNFT", "ROLO", "ROST", "RTGZ", "RTKMP", "RTSB", "RUSI", "RZSB", "SARE",
    "SBERP", "SELG", "SFIN", "SLEN", "SNGSP", "SPBE", "STSB", "SVAV", "SVCB",
    "SVET", "TASB", "TATNP", "TGKA", "TGKB", "TGKN", "TNSE", "TORS", "TRNFP",
    "TTLK", "UGLD", "UKUZ", "UNAC", "URKZ", "USBN", "UWGN", "VGSB", "VJGZ",
    "VLHZ", "VRSB", "VSEH", "VSMO", "YAKG", "YKEN", "YRSB", "ZAYM", "ZILL",
    "ZVEZ",
    "AIIQ", "AKBC", "AKFB", "AKGD", "AKGP", "AKIE", "AKMB", "AKMC",
    "AKME", "AKMM", "AKMP", "AKPP", "AMFL", "AMGL", "AMIX", "AMNR",
    "AMNY", "AMRE", "AMVD", "AMVY", "APRI", "BAZA", "BCSB", "BCSD",
    "BCSE", "BCSG", "BCSR", "BCSW", "BLNG", "BNDB", "BOND", "BTBR",
    "CASH", "CNRU", "CNYM", "CORP", "DATA", "DELI", "DIVD", "DOMRF",
    "DZRDP", "EELT", "ELMT", "EQMX", "EVRZ", "FESH", "FLOW", "FMBR",
    "FMMM", "GECO", "GLRX", "GMKN", "GOOD", "HIMCP", "INCB", "INFL",
    "INGO", "JNOSP", "KCHEP", "KGKCP", "KLSB", "KRSBP", "LPSB", "LQDT",
    "LVHK", "MFGSP", "MISBP", "MRSB", "MSTT", "NFKL", "NKSH", "OBLG",
    "OFZS", "OGLD", "OLIQ", "OMZZP", "OZPH", "PMSBP", "PSMM", "PSRB",
    "RAGR", "RGSS", "ROBL", "SAFE", "SAGO", "SAGOP", "SBBC", "SBBY",
    "SBCB", "SBCN", "SBDS", "SBFR", "SBGB", "SBGD", "SBHI", "SBLB",
    "SBMM", "SBMX", "SBRB", "SBRS", "SBSC", "SCLI", "SECR", "SILA",
    "SPRN", "STME", "STSBP", "SUGB", "SVETP", "TBRU", "TCNY", "TEUR",
    "TGLD", "TIRA", "TLCB", "TMON", "TMOS", "TOFZ", "TOPS", "TPAY",
    "TRUR", "TUSD", "TUZA", "VDOR", "WFLO", "WFUT", "WOFZ", "WUSD",
    "YRSBP", "YUAN",
] + MOEX_FORTS_ASSETS + MOEX_BONDS_ASSETS


def moex_iss_board(symbol_or_asset: str) -> tuple[str, str, str]:
    """Return `(engine, market, board)` for a MOEX ISS security identifier."""
    s = str(symbol_or_asset or "").split(".")[0].upper()
    if s in ("IMOEX", "RGBI"):
        return "stock", "index", "SNDX"
    if s in set(MOEX_FORTS_ASSETS) or (
        s.endswith("F") and s[:-1] in ("USDRUB", "EURRUB", "CNYRUB", "IMOEX", "GLDRUB", "SBER", "GAZP", "BTCUSD")
    ):
        return "futures", "forts", "RFUD"
    if s.startswith("SU2") or (s.startswith("OFZ") and len(s) > 3 and s[3].isdigit()):
        return "stock", "bonds", "TQOB"
    return "stock", "shares", "TQBR"

# --- 3. GROUPING ---
ASSET_TYPES = {
    "TOP SIGNALS": ["ETH", "TSLA", "GOLD", "VIX", "PLTR", "IMOEX"],
    "CRYPTO": ["BTC", "ETH", "SOL", "XRP", "TON", "DOGE", "BNB",
               "ADA", "AVAX", "DOT", "LINK", "SHIB", "ATOM", "UNI", "NEAR",
               "LTC", "BCH", "TRX", "XLM", "ETC", "HBAR", "ICP", "FIL", "AAVE",
               "POL", "OP", "APT", "ARB", "SUI", "PEPE",
               "TAO", "FET", "RENDER", "WLD",
               "INJ", "SEI", "RUNE", "LDO", "GRT", "IMX", "STX", "VET",
               "ALGO", "CRV", "SNX", "ENS", "PENDLE", "JUP", "ONDO", "ENA",
               "PAXG", "CAKE", "CFX"],
    "COMMODITIES": ["GOLD", "SILVER", "OIL", "GAS", "BRENT", "COPPER", "PLATINUM",
                    "PALLADIUM", "WHEAT", "CORN", "SOYBEAN", "COFFEE", "SUGAR", "COCOA"],
    "INDICES & MACRO": ["SP500", "NASDAQ", "DOW", "RUSSELL", "IMOEX", "VIX", "DXY", "TNX",
                        "NIKKEI", "HANGSENG", "KOSPI", "ASX200", "TSX", "BOVESPA",
                        "NIFTY", "SHANGHAI"],
    "US TECH": ["NVDA", "TSLA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "AMD", "PLTR", "COIN", "MSTR", "SONY", "TSMC", "ALIBABA",
                "CRWV", "NBIS", "ARM", "ANET", "DELL",
                "DXYZ", "SOFTBANK", "ARKVX",
                "TENCENT", "SAMSUNG", "BYD", "INFOSYS", "PDD", "JD", "NIO", "XPEV", "SE", "MELI",
                "NTES", "BIDU", "LI", "BILI", "GRAB", "CPNG", "TCOM", "UMC", "WIT"],
    "US HEALTHCARE": ["JNJ", "UNH", "PFE", "LLY", "ABBV", "MRK",
                      "TMO", "ABT", "AMGN", "GILD", "BMY", "ISRG", "VRTX"],
    "US FINANCE": ["JPM", "BAC", "GS", "V", "MA", "WFC", "AMEX",
                   "MS", "CITI", "BLK", "SCHW", "HOOD", "SPGI", "HDFC",
                   "SMFG", "MUFG", "IBN", "KB"],
    "US CONSUMER": ["WMT", "KO", "PEP", "MCD", "NKE", "DIS", "NFLX", "SBUX", "COST", "HD", "PG", "COLG", "ESTEE", "FORD", "GM", "FERRARI", "STELLANTIS", "TOYOTA", "SPOTIFY",
                    "ABNB", "BKNG", "LULU", "CMG", "TGT", "LOW", "MO", "MDLZ",
                    "HMC", "YUMC"],
    "US INDUSTRIAL": ["BA", "CAT", "XOM", "CVX", "COP",
                      "GE", "HON", "LMT", "RTX", "UNP", "DE", "SLB", "OXY",
                      "VRT", "CEG", "VST", "TLN", "NEE", "OKLO", "GEV"],
    "US SEMI": ["INTC", "QCOM", "AVGO", "MU",
                "MRVL", "SMCI", "MPWR", "TXN", "ADI", "LRCX", "AMAT", "KLAC",
                "NXPI", "ONSEMI", "GFS"],
    "US SOFTWARE": ["CRM", "ORCL", "ADBE", "UBER", "PYPL", "IBM", "CISCO",
                    "NOW", "SNOW", "DDOG", "MDB", "NET", "PANW", "CRWD", "ZS",
                    "TEAM", "SHOP", "INTU", "WDAY"],
    "EU INDICES": ["DAX", "CAC40", "ESTOXX50", "FTSE100", "IBEX35", "FTSEMIB", "AEX", "SMI"],
    "EU STOCKS": ["ASML", "LVMH", "SAP", "NESTLE", "NOVO", "AZN", "SHELL", "TOTAL",
                  "SIEMENS", "AIRBUS", "LOREAL", "ALLIANZ", "HERMES", "SCHNEIDER",
                  "SANTANDER", "BNP", "ENEL", "IBERDROLA",
                  "VW", "MERCEDES", "BMW", "PORSCHE", "ADIDAS", "KERING", "RICHEMONT", "UNILEVER", "DIAGEO", "ABINBEV"],
    "RUS BLUE CHIPS": ["SBER", "GAZP", "LKOH", "ROSN", "NVTK", "TATN", "SNGS", "PLZL", "SIBN", "MGNT"],
    "RUS FINANCE": ["TCSG", "VTBR", "BSPB", "MOEX_EX", "CBOM"],
    "RUS TECH": ["YNDX", "OZON", "VKCO", "POSI", "MTSS", "RTKM", "HHRU", "SOFL", "ASTR", "WUSH"],
    "RUS METALS": ["CHMF", "NLMK", "MAGN", "RUAL", "ALRS", "TRMK", "MTLR", "RASP"],
    "RUS INFRA": ["IRAO", "HYDR", "FLOT", "AFLT", "PIKK", "FEES", "UPRO", "MSNG", "NMTP"],
    "RUS CONSUMER": ["FIVE", "FIXP", "LENT", "MVID"],
    "RUS PROPERTY": ["SMLT", "LSRG", "PHOR", "SGZH"],
    "FOREX MAJORS": ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD", "USDRUB"],
    "FOREX CROSSES": ["EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURCAD", "EURNZD",
                      "GBPJPY", "GBPAUD", "GBPCAD", "GBPCHF", "GBPNZD",
                      "AUDCAD", "AUDCHF", "AUDJPY", "AUDNZD",
                      "CADJPY", "CHFJPY", "NZDJPY"],
    "FOREX EXOTIC": ["USDTRY", "USDMXN", "USDZAR", "USDSGD", "USDNOK", "USDSEK", "USDPLN", "USDCNH"],
    # Classes for the 2026-08-25 additions. Every asset needs one: the holdout
    # is grown balanced across these, and an asset outside every class falls
    # into a single unnamed bucket that then dominates the draw.
    "RATES": [
        "FVX", "IRX", "TYX"],
    "VOLATILITY": [
        "GVZ", "MOVE", "OVX", "VIX3M", "VIX9D", "VVIX", "VXD", "VXN"],
    "WORLD INDICES": [
        "ATX", "BEL20", "DJT", "DJU", "EGX30", "EURONEXT100", "JAKARTA",
        "KLCI", "MERVAL", "MEXBOL", "MSCIWORLD", "NASDAQ100", "NYSE", "NZ50",
        "OMXS30", "PSI20", "SENSEX", "SP400", "STI", "STOXX600", "TA125",
        "TAIEX", "WIG20", "WILSHIRE"],
    "BOND ETFS": [
        "AGG", "BND", "BNDX", "EMB", "HYG", "IEF", "JNK", "LQD", "MUB",
        "SHV", "SHY", "TIP", "TLH", "TLT", "VCIT"],
    "SECTOR ETFS": [
        "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU",
        "XLV", "XLY"],
    "BROAD ETFS": [
        "DIA", "EEM", "EFA", "EWA", "EWC", "EWG", "EWH", "EWJ", "EWT", "EWU",
        "EWW", "EWY", "EWZ", "EZA", "FXI", "INDA", "IWM", "KWEB", "QQQ",
        "SPY", "TUR", "VEA", "VTI", "VWO"],
    "THEME ETFS": [
        "ARKK", "GDX", "GDXJ", "IBB", "IBIT", "ICLN", "ITB", "IYR", "JETS",
        "LIT", "MOAT", "PAVE", "SCHD", "SMH", "SOXX", "TAN", "URA", "VNQ",
        "XAR", "XBI"],
    "COMMODITY ETFS": [
        "CORN_ETF", "CPER", "DBA", "DBC", "FXE", "FXY", "GLD", "PDBC",
        "PPLT", "SLV", "UNG", "USO", "UUP", "WEAT"],
    "COMMODITIES EXTRA": [
        "ALUMINIUM", "CATTLE", "COTTON", "FEEDER", "GASOLINE", "HEATOIL",
        "HOGS", "KCWHEAT", "LUMBER", "MICROGOLD", "OATS", "ORANGEJUICE",
        "RICE", "SOYMEAL", "SOYOIL"],
    "US EXTRA": [
        "AA", "AAL", "ADM", "AEE", "AEP", "AFL", "AFRM", "AIG", "ALLSTATE",
        "ALLY", "AMT", "AON", "APD", "APH", "AZO", "BE", "BEN", "BG",
        "BIIB", "BRK-B", "BSX", "CB", "CCI", "CCL", "CF", "CFG", "CHPT",
        "CI", "CLF", "CME", "CMI", "CMS", "COF", "CSX", "CVS", "D", "DAL",
        "DASH", "DD", "DG", "DHR", "DLR", "DLTR", "DOWINC", "DPZ", "DTE",
        "DUK", "ECL", "ED", "ELV", "EMR", "ENPH", "EQIX", "ES", "ETN",
        "ETR", "EVRG", "EXC", "FAST", "FCX", "FDX", "FE", "FITB", "FSLR",
        "GD", "GIS", "GLW", "GWW", "HBAN", "HLT", "HOG", "HSY", "HUM", "HWM",
        "ICE", "ITW", "IVZ", "KEY", "KEYS", "KHC", "KMB", "KR", "LCID",
        "LHX", "LIN", "LNT", "LUV", "LYFT", "LYV", "MAR", "MCK", "MCO",
        "MDT", "MET", "MLM", "MMM", "MOS", "MRNA", "MSCI", "NCLH", "NDAQ",
        "NEM", "NI", "NOC", "NSC", "NTRS", "NUE", "O", "ORLY", "PARA",
        "PCAR", "PCG", "PEG", "PGR", "PH", "PINS", "PLD", "PLUG", "PNC",
        "PPG", "PPL", "PRU", "PSA", "RBLX", "RCL", "REGN", "RF", "RIVN",
        "ROK", "ROSS", "RSG", "SBAC", "SEDG", "SHW", "SNAP", "SO", "SOFI",
        "SPG", "SRE", "STT", "SYK", "SYY", "TDG", "TEL", "TER", "TFC", "TJX",
        "TROW", "TRV", "TSN", "TTWO", "U", "UAL", "UPS", "URI", "USB", "VMC",
        "VMRK", "VTR", "WEC", "WELL", "WM", "XEL", "YUM", "ZION",
        "ZTS"],
    "EU EXTRA": [
        "ABB", "ADYEN", "AENA", "AHOLD", "AIRLIQUIDE", "ANGLO", "ASSAABLOY",
        "ATLASCOPCO", "BARCLAYS", "BASF", "BAT", "BAYER", "BBVA", "BP",
        "CAPGEMINI", "CARREFOUR", "CONTI", "CREDITAG", "DANONE",
        "DEUTSCHEBANK", "DHL", "DNB", "DSM", "DSV", "DTELEKOM", "ENGIE",
        "ENI", "EON", "EQUINOR", "ERICSSON", "ERSTE", "ESSILOR", "FORTUM",
        "GENERALI", "GIVAUDAN", "GLENCORE", "GSK", "HEINEKEN", "HM", "HSBC",
        "INDITEX", "INFINEON", "ING", "INTESA", "INVESTOR", "KBC", "KPN",
        "LLOYDS", "LSEG", "MAERSK", "MERCKDE", "MICHELIN", "MUNICHRE",
        "NATGRID", "NOKIA", "NORDEA", "NORSKHYDRO", "NOVARTIS", "OMV",
        "ORANGE", "ORSTED", "PERNOD", "PHILIPS", "PROSUS", "RANDSTAD",
        "RELX", "REPSOL", "RIO", "ROLLSROYCE", "RWE", "SAINTGOBAIN", "SAMPO",
        "SANDVIK", "SANOFI", "SEB", "SIKA", "SOCGEN", "SOLVAY", "SWISSRE",
        "TELECOMIT", "TELEFONICA", "TELENOR", "TESCO", "UBS", "UCB",
        "UNICREDIT", "UPM", "VEOLIA", "VESTAS", "VINCI", "VODAFONE", "VOLVO",
        "WOLTERS", "ZALANDO", "ZURICH"],
    "RUS EXTRA": [
        "ABIO", "ABRD", "AFKS", "AKRN", "APTK", "AQUA", "ARSA", "ASSB",
        "AVAN", "BANE", "BANEP", "BELU", "BRZL", "BSPBP", "CARM", "CHMK",
        "CNTL", "CNTLP", "DIAS", "DVEC", "DZRD", "ELFV", "ENPG", "ETLN",
        "EUTR", "GAZA", "GAZAP", "GCHE", "GEMA", "GEMC", "GTRK", "HNFG",
        "IGST", "IRKT", "IVAT", "KAZT", "KAZTP", "KCHE", "KGKC", "KLVZ",
        "KMAZ", "KRKNP", "KROT", "KRSB", "KUZB", "KZOS", "KZOSP", "LEAS",
        "LIFE", "LSNG", "LSNGP", "MAGE", "MBNK", "MDMG", "MFGS", "MGKL",
        "MGTS", "MGTSP", "MISB", "MRKC", "MRKK", "MRKP", "MRKS", "MRKU",
        "MRKV", "MRKY", "MRKZ", "MSRS", "MTLRP", "NAUK", "NFAZ", "NKHP",
        "NKNC", "NKNCP", "NSVZ", "OGKB", "OKEY", "PAZA", "PMSB", "PRFN",
        "PRMD", "RBCM", "RENI", "RKKE", "RNFT", "ROLO", "ROST", "RTGZ",
        "RTKMP", "RTSB", "RUSI", "RZSB", "SARE", "SBERP", "SELG", "SFIN",
        "SLEN", "SNGSP", "SPBE", "STSB", "SVAV", "SVCB", "SVET", "TASB",
        "TATNP", "TGKA", "TGKB", "TGKN", "TNSE", "TORS", "TRNFP", "TTLK",
        "UGLD", "UKUZ", "UNAC", "URKZ", "USBN", "UWGN", "VGSB", "VJGZ",
        "VLHZ", "VRSB", "VSEH", "VSMO", "YAKG", "YKEN", "YRSB", "ZAYM",
        "ZILL", "ZVEZ"],
    "RUS FUTURES": list(MOEX_FORTS_ASSETS),
    "RUS BONDS": list(MOEX_BONDS_ASSETS),
    "CME FUTURES": [
        "ES_F", "NQ_F", "YM_F", "RTY_F",
        "ZN_F", "ZB_F", "ZF_F", "ZT_F",
        "EUR_F", "JPY_F", "GBP_F", "AUD_F"],
    "TACTICAL ETFS": [
        "TQQQ", "SQQQ", "SOXL", "SOXS", "SPXL", "SPXS",
        "SVIX", "UVXY", "TMF", "BOIL"],
}


ASSET_TYPES["RUS EXTRA"] = ASSET_TYPES["RUS EXTRA"] + [
    "AIIQ", "AKBC", "AKFB", "AKGD", "AKGP", "AKIE", "AKMB", "AKMC",
    "AKME", "AKMM", "AKMP", "AKPP", "AMFL", "AMGL", "AMIX", "AMNR",
    "AMNY", "AMRE", "AMVD", "AMVY", "APRI", "BAZA", "BCSB", "BCSD",
    "BCSE", "BCSG", "BCSR", "BCSW", "BLNG", "BNDB", "BOND", "BTBR",
    "CASH", "CNRU", "CNYM", "CORP", "DATA", "DELI", "DIVD", "DOMRF",
    "DZRDP", "EELT", "ELMT", "EQMX", "EVRZ", "FESH", "FLOW", "FMBR",
    "FMMM", "GECO", "GLRX", "GMKN", "GOOD", "HIMCP", "INCB", "INFL",
    "INGO", "JNOSP", "KCHEP", "KGKCP", "KLSB", "KRSBP", "LPSB", "LQDT",
    "LVHK", "MFGSP", "MISBP", "MRSB", "MSTT", "NFKL", "NKSH", "OBLG",
    "OFZS", "OGLD", "OLIQ", "OMZZP", "OZPH", "PMSBP", "PSMM", "PSRB",
    "RAGR", "RGSS", "ROBL", "SAFE", "SAGO", "SAGOP", "SBBC", "SBBY",
    "SBCB", "SBCN", "SBDS", "SBFR", "SBGB", "SBGD", "SBHI", "SBLB",
    "SBMM", "SBMX", "SBRB", "SBRS", "SBSC", "SCLI", "SECR", "SILA",
    "SPRN", "STME", "STSBP", "SUGB", "SVETP", "TBRU", "TCNY", "TEUR",
    "TGLD", "TIRA", "TLCB", "TMON", "TMOS", "TOFZ", "TOPS", "TPAY",
    "TRUR", "TUSD", "TUZA", "VDOR", "WFLO", "WFUT", "WOFZ", "WUSD",
    "YRSBP", "YUAN",
]
ASSET_TYPES["US EXTRA"] = ASSET_TYPES["US EXTRA"] + [
    "A", "AAP", "ACGL", "ACHR", "ACLS", "ACN", "ADSK", "AEM",
    "AJG", "AKAM", "ALAB", "ALB", "ALGN", "ALNY", "AMCR", "AME",
    "AMKR", "AMP", "AMX", "AN", "ANSS", "APA", "APO", "APP",
    "ARE", "ARES", "ASTS", "ASX", "ATO", "AUR", "AVY", "AWK",
    "AXON", "BALL", "BAM", "BARRICK", "BAX", "BBD", "BBY", "BCH_ADR",
    "BDX", "BEKE", "BF-B", "BHP", "BILL", "BIO", "BIRK", "BKR",
    "BKU", "BLDR", "BMA", "BMO", "BMRN", "BN", "BNS", "BR",
    "BRO", "BSBR", "BURL", "BX", "BXP", "CAG", "CAH", "CARR",
    "CAVA", "CBOE", "CCJ", "CDNS", "CE", "CELH", "CG", "CHD",
    "CHRW", "CHT", "CHTR", "CHWY", "CIB", "CIFR", "CINF", "CLSK",
    "CLX", "CM", "CMCSA", "CNC", "CNI", "CNP", "CNQ", "COHR",
    "COO", "COR", "CORZ", "CP", "CPB", "CPRT", "CPT", "CRL",
    "CROX", "CRUS", "CTAS", "CTSH", "CTVA", "CUBE", "CVNA", "CZR",
    "DECK", "DGX", "DHI", "DKNG", "DNN", "DOC", "DOCN", "DOCU",
    "DOV", "DRI", "DT", "DUOL", "DVA", "DVN", "DXCM", "EBAY",
    "EFX", "EG", "EME", "EMN", "ENB", "ENTG", "EOG", "EPAM",
    "EQT", "ESS", "ESTC", "ETSY", "EW", "EWBC", "EXPD", "EXPE",
    "EXR", "FANG", "FDS", "FFIV", "FHN", "FICO", "FIS", "FIVEBELOW",
    "FLEX", "FMC", "FMX", "FNV", "FOXA", "FR", "FRT", "FTNT",
    "FTV", "FUTU", "GDDY", "GEHC", "GEN", "GGAL", "GL", "GLPI",
    "GNRC", "GPC", "GPN", "GRMN", "GTLB", "HAL", "HAS", "HCA",
    "HEI", "HIG", "HII", "HPE", "HPQ", "HR", "HRL", "HSIC",
    "HST", "HTHT", "HUBS", "IBKR", "IDXX", "IEX", "IFF", "ILMN",
    "INCY", "INVH", "IONQ", "IOT", "IP", "IQ", "IQV", "IR",
    "IREN", "IRM", "ITUB", "IX", "JACK", "JBHT", "JBL", "JOBY",
    "KDP", "KEP", "KIM", "KKR", "KMI", "KMX", "KNX", "KOF",
    "L", "LAD", "LDOS", "LEN", "LH", "LITE", "LNG", "LPL",
    "LPLA", "LSCC", "LVS", "LW", "LYB", "MAA", "MARA", "MAS",
    "MAT", "MBLY", "MCHP", "MFC", "MFG", "MGM", "MKC", "MNSO",
    "MNST", "MOH", "MP", "MPC", "MSI", "MTB", "MTD", "MTSI",
    "MTZ", "NBIX", "NMR", "NNE", "NRG", "NTAP", "NTDOY", "NTR",
    "NU", "NVR", "NWSA", "NXE", "ODFL", "OGE", "OKE", "OKTA",
    "OMC", "ONON", "ONTO", "OTIS", "OWL", "PAGS", "PAM", "PATH",
    "PAYC", "PAYX", "PB", "PBR", "PCVX", "PHM", "PKG", "PKX",
    "PM", "PNR", "PNW", "PODD", "POOL", "POWI", "PSX", "PTC",
    "PVH", "PWR", "PZZA", "QBTS", "QSR", "QUBT", "RDY", "REG",
    "REXR", "RGLD", "RGTI", "RIOT", "RJF", "RKLB", "RL", "RMBS",
    "RMD", "RNR", "ROL", "ROP", "RS", "RVTY", "RY", "SAIA",
    "SCCO", "SEAGATE", "SHG", "SIRI", "SJM", "SLAB", "SLF", "SMMT",
    "SMR", "SNA", "SNPS", "SOUN", "SQM", "SRPT", "STE", "STLD",
    "STNE", "STZ", "SU", "SWK", "SWKS", "SYF", "TAK", "TAP",
    "TD", "TDY", "TFX", "TIGR", "TME", "TMUS", "TOL", "TOST",
    "TPL", "TPR", "TRGP", "TRMB", "TRP", "TRU", "TSCO", "TTD",
    "TW", "TWLO", "TXRH", "TXT", "TYL", "T_US", "UDR", "UEC",
    "UHS", "ULTA", "UPST", "UTHR", "VALE", "VEEV", "VFC", "VICI",
    "VIK", "VIPS", "VIRT", "VIST", "VLO", "VMI", "VNO", "VRSK",
    "VRSN", "VZ", "W", "WAT", "WDC", "WDS", "WEN", "WHR",
    "WING", "WLK", "WMB", "WPM", "WRB", "WTFC", "WTW", "WY",
    "WYNN", "XP", "XPO", "XYL", "XYZ", "YMM", "YPF", "ZBH",
    "ZBRA", "ZM", "ZTO",
]
ASSET_TYPES["EU EXTRA"] = ASSET_TYPES["EU EXTRA"] + [
    "ABF", "AC", "ACS", "AFX", "AGS", "AKRBP", "AKZA", "ALC",
    "ALCON", "ALE", "ALFA", "ALO", "AMS_ES", "ANTO", "ASM_NL", "ASRNL",
    "ATCO_B", "AV_UK", "BAE", "BAER", "BAMI", "BEI", "BESI", "BNR",
    "BNZL", "BOL", "BT_UK", "BVI", "CABK", "CARL_B", "CBK", "CDR",
    "CEZ", "CLNX", "COLO_B", "CPG", "DANSKE", "DEMANT", "DNP", "DSY",
    "DTG", "EDEN", "ELE", "EN", "ENR", "EPI", "ERF", "ESSITY",
    "EVK", "EVO", "EXOR", "EXPN", "FBK", "FER", "FGR", "FME",
    "FRE", "G1A", "GEBN", "GMAB", "GRF", "HAG", "HALEON", "HEI_DE",
    "HEXA", "HFG", "HLMA", "HNR1", "HO", "HOLN", "IHG", "III",
    "IMCD", "IMT", "INF_UK", "JD_UK", "KBX", "KESKOB", "KGF", "KGH",
    "KNEBV", "KOG", "LDO_MI", "LEG", "LGEN", "LISN", "LOGN", "LONN",
    "LPP", "LR", "MB", "MNG", "MONC", "MOWI", "MTX", "MT_EU",
    "NESTE", "NEXT", "NIBE", "NN_NL", "NSISB", "NTGY", "NWG", "ORK",
    "ORNBV", "OTP", "PAH3", "PEO", "PGHN", "PKN", "PKO", "PNDORA",
    "PRU_UK", "PRY", "PST", "PUB", "PUM", "PZU", "QIA", "RACE_MI",
    "RHM", "RKT", "RNO", "SAF", "SBRY", "SCMN", "SGE", "SGSN",
    "SHB_A", "SKA_B", "SLHN", "SMT", "SOON", "SPX_UK", "SRG", "SRT3",
    "SSE", "STAN", "STB", "STERV", "STLAM", "STMN", "STMPA", "SWED_A",
    "SY1", "SYENS", "TELIA", "TEN", "TEP", "TKA", "TRN", "TRYG",
    "URW", "VACN", "VER", "VIV", "VNA", "VOE", "WIE", "WPP",
    "WRT1V", "YAR",
]
ASSET_TYPES["FOREX EXOTIC"] = ASSET_TYPES["FOREX EXOTIC"] + [
    "AUDSGD", "CADCHF", "CHFSGD", "EURCZK", "EURHUF", "EURMXN", "EURNOK", "EURPLN",
    "EURSEK", "EURSGD", "EURTRY", "EURZAR", "GBPSGD", "GBPZAR", "MXNJPY", "NOKJPY",
    "NZDCAD", "NZDCHF", "NZDSGD", "PLNJPY", "SEKJPY", "SGDJPY", "TRYJPY", "USDBRL",
    "USDCLP", "USDCOP", "USDCZK", "USDHKD", "USDHUF", "USDIDR", "USDILS", "USDINR",
    "USDKRW", "USDMYR", "USDPHP", "USDTHB", "USDTWD", "ZARJPY",
]
ASSET_TYPES["WORLD INDICES"] = ASSET_TYPES["WORLD INDICES"] + [
    "BIST100", "COLCAP", "FANGPLUS", "FTSE250", "HSCEI", "J200", "KOSDAQ", "NSEBANK",
    "OMXC25", "OMXH25", "SP600", "TECDAX",
]
ASSET_TYPES["CME FUTURES"] = ASSET_TYPES["CME FUTURES"] + [
    "BTC_F", "CAD_F", "CHF_F", "ETH_F", "M2K_F", "MES_F", "MNQ_F", "MXN_F",
    "MYM_F", "NIKKEI_F", "NZD_F", "SIL_F",
]
ASSET_TYPES["CRYPTO"] = ASSET_TYPES["CRYPTO"] + [
    "AERO", "BOME", "CKB", "EIGEN", "ENJ", "ETHFI", "HYPE", "INIT",
    "JST", "KAVA", "MINA", "PNUT", "QNT", "RAY", "STRK", "TURBO",
    "XAUT", "ZEC", "ZRO",
]
ASSET_TYPES["BROAD ETFS"] = ASSET_TYPES["BROAD ETFS"] + [
    "AAXJ", "ACWI", "ARGT", "ASHR", "CXSE", "DIVO", "DVY", "ECH",
    "EIDO", "EIS", "ENZL", "EPHE", "EPI_ETF", "EPOL", "EPU", "EWD",
    "EWI", "EWK", "EWL", "EWM", "EWN", "EWO", "EWP", "EWQ",
    "EWS", "EWX", "FEZ", "FLBR", "GREK", "HDV", "IEUR", "IVV",
    "IXUS", "JEPI", "JEPQ", "KSA", "MCHI", "MDY", "MTUM", "PGJ",
    "QAT", "QUAL", "QYLD", "RSP", "SDY", "SMIN", "SPHD", "SPLV",
    "THD", "UAE", "USMV", "VAW", "VB", "VBK", "VBR", "VCR",
    "VDC", "VDE", "VFH", "VGK", "VGT", "VHT", "VIG", "VIS",
    "VLUE", "VNM", "VOO", "VOX", "VPU", "VT", "VTV", "VUG",
    "VXUS", "VYM",
]
ASSET_TYPES["BOND ETFS"] = ASSET_TYPES["BOND ETFS"] + [
    "ANGL", "BIL", "BKLN", "EDV", "EMLC", "FLOT_ETF", "GOVT", "IGIB",
    "IGLB", "IGSB", "MBB", "PFF", "SGOV", "SJNK", "SRLN", "USFR",
    "VGIT", "VGLT", "VGSH", "VMBS", "VWOB", "ZROZ",
]
ASSET_TYPES["COMMODITY ETFS"] = ASSET_TYPES["COMMODITY ETFS"] + [
    "BNO", "CANE", "DBB", "DBE", "FXA", "FXB", "FXC", "FXF",
    "IAU", "PHYS", "PSLV", "SGOL", "SOYB", "SPPP", "UDN", "USL",
]
ASSET_TYPES["THEME ETFS"] = ASSET_TYPES["THEME ETFS"] + [
    "AIQ", "ARKF", "ARKG", "ARKQ", "ARKW", "BITO", "BOTZ", "BUG",
    "CHAT", "CIBR", "CLOU", "COPX", "DRIV", "ETHA", "FAN", "FBTC",
    "FINX", "GBTC", "GRID", "HACK", "IDRV", "IGV", "ITA", "KBE",
    "KCE", "KIE", "KRE", "MOO", "NLR", "OIH", "PBW", "PHO",
    "PPA", "QCLN", "REMX", "ROBO", "SIL", "SILJ", "SKYY", "SLX",
    "UFO", "URNM", "XES", "XHB", "XME", "XOP", "XRT",
]
ASSET_TYPES["TACTICAL ETFS"] = ASSET_TYPES["TACTICAL ETFS"] + [
    "AGQ", "CURE", "DFEN", "DOG", "DPST", "DRIP", "DUST", "FAS",
    "FAZ", "FNGD", "FNGU", "GUSH", "JDST", "JNUG", "KOLD", "LABD",
    "LABU", "NAIL", "NUGT", "PSQ", "QLD", "RWM", "SCO", "SDOW",
    "SDS", "SH", "SPXU", "SSO", "SVXY", "TBT", "TECL", "TECS",
    "TMV", "TNA", "TZA", "UCO", "UDOW", "UPRO_ETF", "VIXY", "VXX",
    "YANG", "YINN", "ZSL",
]

# --- 3b. CONSOLE RADAR GROUPS (predict.py) ---
# Coarser groups for console output. Assembled from ASSET_TYPES so that adding an
# asset does not require a second list that you have to remember to update.

def _merge_types(*keys: str) -> list:
    out = []
    for k in keys:
        out.extend(ASSET_TYPES[k])
    return out


RADAR_GROUPS = {
    "INDICES & MACRO": [a for a in ASSET_TYPES["INDICES & MACRO"] if a != "IMOEX"]
        + _merge_types("WORLD INDICES", "RATES", "VOLATILITY"),
    "COMMODITIES":     _merge_types("COMMODITIES", "COMMODITIES EXTRA"),
    "US TECH":         ASSET_TYPES["US TECH"],
    "US HEALTHCARE":   ASSET_TYPES["US HEALTHCARE"],
    "US FINANCE":      ASSET_TYPES["US FINANCE"],
    "US CONSUMER":     ASSET_TYPES["US CONSUMER"],
    "US INDUSTRIAL":   ASSET_TYPES["US INDUSTRIAL"],
    "US SEMI":         ASSET_TYPES["US SEMI"],
    "US SOFTWARE":     ASSET_TYPES["US SOFTWARE"],
    "US BROAD & ADRS": ASSET_TYPES["US EXTRA"],
    "EUROPE":          _merge_types("EU INDICES", "EU STOCKS", "EU EXTRA"),
    "CRYPTO":          ASSET_TYPES["CRYPTO"],
    # show IMOEX together with the Russian names
    # RUS EXTRA belongs here and was missing. radar_category falls back to "us"
    # for anything unlisted, so 130 second-tier Moscow names read as American:
    # _is_moex went false, can_have_earnings went TRUE, and the earnings scan
    # asked Yahoo about a bare MOEX ticker and bought one 404 each - the failure
    # 844a70b fixed for SBER and VTBR and never reached these. They also lost
    # their Smart-Lab fundamentals and wore the wrong accent on the radar.
    "MOEX":            ["IMOEX"] + _merge_types(
        "RUS BLUE CHIPS", "RUS FINANCE", "RUS TECH", "RUS METALS",
        "RUS INFRA", "RUS CONSUMER", "RUS PROPERTY", "RUS EXTRA",
        "RUS FUTURES", "RUS BONDS"),
    "FUTURES 23/5":    ASSET_TYPES["CME FUTURES"],
    "BROAD & SECTOR ETFS": _merge_types("BROAD ETFS", "SECTOR ETFS"),
    "THEMATIC ETFS":   ASSET_TYPES["THEME ETFS"],
    "BOND & COMMODITY ETFS": _merge_types("BOND ETFS", "COMMODITY ETFS"),
    "TACTICAL ETFS":   ASSET_TYPES["TACTICAL ETFS"],
    "FOREX":           _merge_types("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC"),
}

# RADAR_GROUPS key maps to a webapp.py chip-cat-* CSS suffix (style.css). Anything not
# listed here (US sectors, indices, forex) falls back to "us" in radar_category().
_CATEGORY_CSS = {"CRYPTO": "crypto", "MOEX": "ru", "COMMODITIES": "commodity", "EUROPE": "eu"}


def radar_category(asset: str) -> str:
    """Coarse category for the webapp's chip-cat accent color: crypto/ru/commodity/us."""
    for group, members in RADAR_GROUPS.items():
        if asset in members:
            return _CATEGORY_CSS.get(group, "us")
    return "us"


# --- 3c. CANONICAL SECTOR MAP ---
# Single source of coarse asset-to-sector membership, DERIVED from ASSET_TYPES so
# adding an asset to its ASSET_TYPES category flows everywhere automatically.
# Consumed by portfolio.py (exposure limits) and sector_rotation.py (rotation),
# replacing the per-module copies they used to keep. Names are display-friendly.
SECTOR_MAP = {
    "Crypto":        ASSET_TYPES["CRYPTO"],
    "US Tech":       ASSET_TYPES["US TECH"],
    "US Health":     ASSET_TYPES["US HEALTHCARE"],
    "US Finance":    ASSET_TYPES["US FINANCE"],
    "US Consumer":   ASSET_TYPES["US CONSUMER"],
    "US Industrial": _merge_types("US INDUSTRIAL", "US SEMI", "US SOFTWARE"),
    "Indices":       [a for a in ASSET_TYPES["INDICES & MACRO"]
                      if a not in ("VIX", "DXY", "TNX", "IMOEX")] + ASSET_TYPES["EU INDICES"],
    "Macro":         ["VIX", "DXY", "TNX"],
    "Commodities":   ASSET_TYPES["COMMODITIES"],
    "Europe":        ASSET_TYPES["EU STOCKS"],
    "Russia":        ["IMOEX"] + _merge_types(
        "RUS BLUE CHIPS", "RUS FINANCE", "RUS TECH", "RUS METALS",
        "RUS INFRA", "RUS CONSUMER", "RUS PROPERTY"),
    "Forex":         _merge_types("FOREX MAJORS", "FOREX CROSSES", "FOREX EXOTIC"),
    # Added 2026-08-31. SECTOR_MAP named 12 of the 35 ASSET_TYPES categories and
    # stopped being extended as the map grew, so 523 of 847 assets belonged to no
    # sector at all: invisible to the rotation heatmap and pooled into portfolio's
    # OTHER bucket for exposure. The EXTRA categories fold into the region they
    # belong to; the rest are their own row because an ETF sleeve is not a sector
    # of the equity market and averaging it into one would say nothing.
    "Rates":         ASSET_TYPES["RATES"],
    "Volatility":    ASSET_TYPES["VOLATILITY"],
    "World Indices": ASSET_TYPES["WORLD INDICES"],
    "Bond ETFs":     ASSET_TYPES["BOND ETFS"],
    "Sector ETFs":   ASSET_TYPES["SECTOR ETFS"],
    "Broad ETFs":    ASSET_TYPES["BROAD ETFS"],
    "Theme ETFs":    ASSET_TYPES["THEME ETFS"],
    "Commodity ETFs": ASSET_TYPES["COMMODITY ETFS"],
    # US EXTRA is 167 names with no recorded sector of their own. One row rather
    # than a guess: splitting them across the existing US sectors would need
    # membership nobody wrote down, and inventing it would make the rotation
    # reading confidently wrong instead of coarse.
    "US Broad":      ASSET_TYPES["US EXTRA"],
    "Futures":       ASSET_TYPES["CME FUTURES"],
}
SECTOR_MAP["Commodities"] = SECTOR_MAP["Commodities"] + ASSET_TYPES["COMMODITIES EXTRA"]
SECTOR_MAP["Europe"] = SECTOR_MAP["Europe"] + ASSET_TYPES["EU EXTRA"]
SECTOR_MAP["Russia"] = (
    SECTOR_MAP["Russia"]
    + ASSET_TYPES["RUS EXTRA"]
    + ASSET_TYPES["RUS FUTURES"]
    + ASSET_TYPES["RUS BONDS"]
)
SECTOR_MAP["Theme ETFs"] = SECTOR_MAP["Theme ETFs"] + ASSET_TYPES["TACTICAL ETFS"]


# --- 4. ENVIRONMENT VALIDATION ---
# Importing config.py must not fail when secrets are unset: most scripts
# (data_engine, train_hybrid, predict, backtest) work without Telegram. Scripts
# that really need credentials call require_env(...) at startup and get a clear
# error instead of failing somewhere deep in network code.

class ConfigError(RuntimeError):
    """A required environment variable is not set."""


def require_env(*names: str) -> None:
    """Fail with a clear message if any of the variables is empty.

    Example: require_env("TELEGRAM_TOKEN", "TELEGRAM_USER_ID") at the start of alert_bot.py.
    """
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        raise ConfigError(
            "Environment variables not set: " + ", ".join(missing) + ". "
            "Copy .env.example to .env and fill in the values."
        )


def validate_telegram_config() -> None:
    """Check that Telegram credentials are set. Call before sending alerts."""
    require_env("TELEGRAM_TOKEN", "TELEGRAM_USER_ID")
