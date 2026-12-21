import datetime
import math

import numpy as np
import pandas as pd
from jqdata import *


# ==============================================================================
# 行业与跨资产 ETF 轮动策略 V6.5（基金池正交化与截面去拥挤版）
# ==============================================================================
#
# 【V6.5 相比 V6.4 的三大结构性升级（基于事前因子正交与趋势机制适配）】
# 一、风险资产候选池正交精简与机制适配（40 只 -> 33 只，覆盖 16 个独立经济驱动 driver）：
#    1. 坚持“纯趋势弹性进攻池”原则（剔除低波防御类与边缘噪音品种）：
#       - 不在进攻槽位混入低波防御类权益（如港股红利 513530、电力公用 159611），避免低波标的
#         凭极小 ATR 抢占唯一的 45% 增强槽位、挤出高弹性主升浪龙头；防御由底仓层独立承担。
#       - 海外聚焦高流动性美股核心宽基（纳指沪深双标的 + 标普500），不引入小众单国 QDII（如日经225）。
#    2. 精简同源冗余（剔除 7 只高度重叠细分）：
#       - A 股宽基：剔除中证500(510500)、创业板50(159949)、科创50(588000)，保留大小盘两极+创业板；
#       - 产业链细分：剔除电池(159755)、医疗(512170)、酒(512690)、稀有金属(562800)。
#    3. 保留完整主线与 OFF 期正交覆盖：
#       - 新能源保留综合(516160)+新能源车(515030)+光伏(515790)，依托同 driver 截面择优覆盖双主线；
#       - 港股保留恒生国企(510900)+恒生科技(513180)及行业代表，大宗商品保留独立农产品因子豆粕(159985)。
# 二、跨市场同源 driver 穿透修复：
#    - 香港证券(513090)与 A 股金融统一归入 driver='金融'；
#    - 港股创新药(513120)与 A 股医药/创新药统一归入 driver='医药'，防止两地同源 Beta 同时入选。
# 三、截面排序按 driver 两阶段去拥挤（calculate_ranked_candidates）：
#    - 保留全部存量持仓的同时，每个 driver 仅保留得分最高的 1 只代表进入最终横截面重排，
#      消除多 bucket 板块霸占 Top-3/Top-5 入场名额与扭曲 efficiency60 中位数的结构偏差。
#
# 【一、策略核心定位：双引擎架构】
# 本策略面向聚宽平台 A 股场内 ETF，采用“风险趋势引擎 + 防御底仓引擎”双层物理隔离架构，
# 目标是在严格控制组合尾部回撤的前提下，捕捉跨市场、跨大类资产的右尾主升浪行情：
#
# 1. 风险趋势引擎（进攻层，33 只权益与大宗商品 ETF，16 个正交 driver）
#    - 资产池覆盖 A 股宽基/核心行业、港股宽基与成长、海外高流动性美股宽基、
#      大宗商品（有色股期、能源化工、黄金、农产品期货），剔除低波防御与同源重叠噪音。
#    - 最多持有 3 只风险资产，实行“15% 试仓 -> 30% 确认 -> 45% 增强”三级仓位推进（全组合
#      最多 1 只增强仓），以小仓位试错换取大趋势重仓持有，形成高盈亏比右尾分布。
#
# 2. 防御底仓引擎（防御层，511880 货币 ETF + 511260 十年国债 ETF）
#    - 与 3 个风险槽位彻底物理隔离：不占用风险槽位、不进入横截面排名与方向效率计算、
#      不触发风险仓位状态机，专门承接风险槽位空余资金（目标总仓位上限 98%）。
#    - 基于十年国债 ETF 前收盘 MA60 趋势状态机动态切换：债牛趋势确认时配置 511260 增厚
#      空仓期收益并利用股债负相关平滑回撤；债市破位或触发组合级硬止损时切回 511880。
#
# 【二、策略关键设计点】
# 1. 严格无未来函数与复权一致：
#    - 全部选品评分、宏观状态机、防御底仓状态机与趋势退出均使用前一交易日完整日线。
#    - 10:00 仅执行盘中成本硬止损；14:35 统一执行组合回撤检查、趋势退出、调仓与底仓维护。
#    - 跨日持仓通过固定锚日动态重查前复权比例，确保成本、ATR 与历史高点始终处于同一尺度。
# 2. 双节奏驱动与无量纲准入过滤：
#    - 固定 20 日正式调仓（含启动建仓、沪深300状态切换、锁定期释放）+ 固定 5 日点火扫描。
#    - 5 日扫描要求排名前 3、收盘创 60 日新高且方向效率达标；20 日正式调仓允许前 5 名、
#      R²>=0.30、距 60 日高点<=3%、脱离 ATR 黏合区且方向效率达标的强趋势标的入场。
#    - 方向效率过滤具备小样本保护：存活池 >=8 只取截面中位数，<8 只（多为 OFF 期）改用绝对下限。
#    - 新开仓受 MA20 乖离<=12% 与盘中跳空<=3% 限制；已有盈利底仓的加仓受短期趋势健康、
#      综合均价盈利、盘中跳空<=6%/ATR自适应急跌(3%~5%)、距最高前收ATR自适应回撤(3%~5%)及保护线+0.5ATR 约束。
# 3. 四重分散约束：
#    - 同 bucket 按 60 日中位成交额去重（优先保留当前存量仓位，防止微幅反超误杀）；
#    - 同经济驱动 driver 严格互斥（含纳指/标普同属美股、有色股/期货同属有色金属、油/煤/化同属能源化工）；
#    - 同宏观大类 macro_group（A股权益/港股权益/海外权益/大宗商品）最多占 2 个风险槽位；
#    - 新开仓与已选仓位近 60 日两两相关性严格低于 0.75（存量持仓免受相关性微幅上穿强平）。
# 4. 宏观择时与分级止盈止损：
#    - 沪深 300 MA60 状态机控制 A 股开关：OFF 期禁止境内风险资产新开、确认、增强与补仓，
#      但允许存量强势仓位自然持有直至触发止盈/趋势退出。
#    - 试仓期采用 8% 成本硬止损 + MA20 破位退出（且禁止未确认试仓同阶段补仓摊平）；
#      确认仓相对综合均价走出 +1.0 ATR 后单调锁定局部牛市保护（bull_active），切入
#      max(2.5 ATR, 5%) 双轨移动止盈（10日动量转负或深度击穿 0.5 ATR 无条件止盈）与 MA60 结构破位退出，
#      且在调仓日免受排名轮出与 MA20 短期洗盘误杀。
#    - 组合净值自高水位回撤达 8% 触发组合硬止损，清仓风险资产并切入纯货币 ETF 冷静 5 日。
# 5. 实盘级执行保护：
#    - 先卖后买、防御底仓同日无缝无对倒切换、单标的风控退出后自动归集闲置现金；
#    - 存量流动性滞回保护（新开 3000 万元 / 存量 1500 万元）、85% 阶段到位容差、涨跌停与停牌保护。
#
# 【三、核心参数含义与建议调整范围】
# 一、节奏与槽位配置：
#   REBALANCE_INTERVAL = 20        正式调仓周期（交易日）。固定 20 日匹配月度中期动量节奏。
#   REBALANCE_PHASE = 10           绝对日历调仓相位，经历史对照验证当前相位最优，建议固定不动。
#   IGNITION_SCAN_INTERVAL = 5     局部牛市点火/确认/增强扫描周期（建议范围：5，即周度节奏）。
#   MAX_RISK_HOLDINGS = 3          最大风险持仓数（建议范围：2~4；3 只兼顾分散度与单票弹性）。
#   RISK_SLOT_WEIGHT = 0.30        单个确认槽位基础权重（建议范围：0.25~0.35）。
#   BOOSTED_SLOT_WEIGHT = 0.45     单个增强槽位基础权重（建议范围：0.40~0.50；全组合限 1 只）。
#   STARTER_WEIGHT_RATIO = 0.50    试仓相对确认槽位的比例（建议范围：0.40~0.60，对应 12%~18% 试仓）。
#   MAX_TOTAL_EXPOSURE = 0.98      组合总投资上限，预留 2% 现金防整手与滑点缺口（建议：0.95~0.98）。
#
# 二、波动率缩放（仅降仓不加杠杆）：
#   TARGET_ASSET_VOLATILITY = 0.32 单资产 60 日对称目标年化波动率（建议范围：0.28~0.38）。
#                                  实测 0.32~0.35 区间结果不敏感；对称总波动率在主升浪末端兼具
#                                  “高位隐性止盈”与“过热试仓降权”双重风控效果（不宜改用下行半波动率）。
#                                  调低（如 0.28）更保守降回撤，调高（如 0.35~0.38）略增高波题材弹性。
#   MIN_VOLATILITY_SCALE = 0.60    单资产波动率缩放下限（建议范围：0.50~0.70），防止高波龙头仓位过轻。
#
# 三、三级推进与准入过滤：
#   CONFIRM_ATR_MULTIPLE = 1.0     试仓升确认所需首笔成本利润垫（建议范围：0.8~1.2 ATR）。
#   BULL_ACTIVATION_ATR_MULTIPLE = 1.0  确认仓启动局部牛市保护所需综合均价利润垫（建议：0.8~1.5 ATR）。
#   BOOST_ACTIVATION_ATR_MULTIPLE / BOOST_MIN_GAIN_PCT = 2.0 / 0.06
#                                  确认仓升增强所需首笔成本利润垫取 max(2.0 ATR, 6%)，防低波标的微涨抢占增强槽位。
#   MIN_STREAK_GAP_DAYS = 3        排名连续计数最小冷却交易日（建议：2~4，防状态切换紧邻 1~2 日闪确认）。
#   FORMAL_MIN_ENTRY_ATR_BIAS = 0.80    正式调仓脱离 MA20 黏合区 ATR 倍数（建议范围：0.60~1.00）。
#   FORMAL_MIN_ENTRY_MA20_BIAS_FLOOR = 0.010  脱离 MA20 黏合区最小百分比下限（建议范围：0.008~0.015）。
#   EFFICIENCY_MEDIAN_MIN_POOL = 8 启用方向效率截面中位数的最小存活池规模（建议范围：6~10）。
#   MIN_ABSOLUTE_EFFICIENCY = 0.10 小样本（<8）时的绝对方向效率下限（建议范围：0.08~0.14）。
#   MAX_ENTRY_MA20_BIAS = 0.12     新开试仓前收相对 MA20 乖离上限（建议范围：0.10~0.15）。
#   MAX_ENTRY_INTRADAY_JUMP = 0.03 新开试仓盘中冲高/跳空拦截上限（建议范围：0.025~0.04）。
#   MAX_ADDON_INTRADAY_JUMP = 0.06 已有盈利底仓的确认/增强加仓极端脉冲上限（建议范围：0.05~0.07）。
#   MAX_ADDON_INTRADAY_DROP_ATR / FLOOR / CAP = 1.3 / 0.03 / 0.05
#                                  已有底仓加仓 ATR 自适应盘中急跌上限（低波 3%，高波最高 5%）。
#   MAX_ADDON_HIGH_DRAWDOWN_ATR / FLOOR / CAP = 1.3 / 0.03 / 0.05
#                                  已有底仓加仓距持仓最高前收的 ATR 自适应最大允许回撤（3%~5%）。
#   BULL_ADDON_TRAILING_BUFFER_ATR = 0.5  bull_active 持仓加仓高于移动保护线的最小 ATR 缓冲。
#
# 四、分散与流动性约束：
#   MAX_PAIR_CORRELATION = 0.75    新开仓两两 60 日相关性上限（建议范围：0.70~0.80）。
#   MAX_MACRO_GROUP_HOLDINGS = 2   单一宏观大类最多占用的风险槽位数（建议范围：2，3 槽下保跨资产底线）。
#   MAX_MACRO_GROUP_WEIGHT = 0.50  单一宏观大类风险总权重上限（防止增强仓叠加同大类标的形成过度共振）。
#   MIN_MEDIAN_MONEY = 3.0e7       新开仓 60 日中位成交额门槛 3000 万元（大资金可上调至 5000 万~1 亿）。
#   HOLD_MIN_MEDIAN_MONEY = 1.5e7  存量持仓流动性滞回淘汰门槛 1500 万元（建议为开仓门槛的一半）。
#
# 五、风控与防御底仓状态机：
#   MARKET_MA_DAYS / MARKET_BUFFER = 60 / 0.005       沪深 300 风险开关均线与缓冲（建议：60 / 0.003~0.010）。
#   POSITION_HARD_STOP = 0.08                         单标的盘中成本硬止损线（建议范围：0.07~0.10）。
#   BULL_TRAILING_ATR_MULTIPLE / BULL_TRAILING_MIN_PCT = 2.5 / 0.05
#                                                     局部牛市移动止盈宽度（建议：2.0~3.0 ATR，下限 4%~6%）。
#   BULL_DEEP_TRAILING_EXTRA_ATR = 0.5                深度击穿移动保护线无条件止盈的额外 ATR 宽度。
#   PORTFOLIO_DRAWDOWN_STOP / PORTFOLIO_STOP_COOLDOWN = 0.08 / 5
#                                                     组合高水位硬止损线与冷静期（建议：0.08~0.10 / 5~10日）。
#   DEFENSIVE_BOND_ASSET = '511260.XSHG'              防御底仓利率债标的（十年国债 ETF，低波高流动性）。
#   DEFENSIVE_BOND_MA_DAYS / DEFENSIVE_BOND_BUFFER = 60 / 0.002
#                                                     防御国债趋势开关均线与缓冲（按国债波动率量级，建议 0.0015~0.003）。
#   DEFENSIVE_BOND_CONFIRM_DAYS = 2                   防御底仓切换连续确认交易日（建议：2~3 日防抖）。
#
# 【四、实盘/回测资金建议】
#   511880（银华日利）与 511260（十年国债 ETF）单手市值均约 1.0 万~1.35 万元；建议 50 万~100 万
#   及以上资金规模运行或回测，避免小资金因整手颗粒度产生较高的零头现金拖累。
# ==============================================================================


# ========================= 环境与交易参数 =========================

STRATEGY_VERSION = 'V6.5'
BENCHMARK = '000300.XSHG'

# 10:00只检查盘中成本硬止损；14:35处理组合回撤、前收盘趋势退出和正式调仓。
MORNING_RISK_TIME = '10:00'
DECISION_TIME = '14:35'

# 使用绝对交易日序号固定调仓日，避免回测开始日期改变整个调仓序列。
CALENDAR_ANCHOR_DATE = datetime.date(2005, 1, 4)
REBALANCE_INTERVAL = 20
REBALANCE_PHASE = 10

# 5日局部牛市扫描节奏；正式20日调仓日天然也是扫描日。
IGNITION_SCAN_INTERVAL = 5
IGNITION_SCAN_PHASE = REBALANCE_PHASE % IGNITION_SCAN_INTERVAL

# 最多三个风险槽位，基础权重30%，增强槽位45%，组合目标总仓位98%。
# 注：511880.XSHG（银华日利）一手约1万元，若用10万元回测会存在约5%~10%的零头现金拖累；
# 建议同时用50万~100万初始资金做对照测试，以剔除货基颗粒度噪音。
MAX_RISK_HOLDINGS = 3
RISK_SLOT_WEIGHT = 0.30
BOOSTED_SLOT_WEIGHT = 0.45
MAX_TOTAL_EXPOSURE = 0.98
SAFE_ASSET = '511880.XSHG'
DEFENSIVE_BOND_ASSET = '511260.XSHG'
DEFENSIVE_ASSETS = (SAFE_ASSET, DEFENSIVE_BOND_ASSET)

# 防御底仓层状态机参数（与沪深300状态机同构，缓冲按国债波动率量级设为0.2%）。
DEFENSIVE_BOND_MA_DAYS = 60
DEFENSIVE_BOND_BUFFER = 0.002
DEFENSIVE_BOND_CONFIRM_DAYS = 2
DEFENSIVE_BOND_REPLAY_OBSERVATIONS = 250

# 三级仓位推进参数：试仓15% -> 确认30% -> 增强45%。
# 强制先完成确认成交（actual_stage == 'confirmed'），下一周期才允许评估增强；
# 确认门槛为首笔+1.0 ATR，局部牛市保护激活门槛为综合持仓均价+1.0 ATR，并设 3 日最小排名冷却间隔。
STARTER_WEIGHT_RATIO = 0.50
CONFIRM_RANK_LIMIT = 5
CONFIRM_ATR_MULTIPLE = 1.0
MIN_STREAK_GAP_DAYS = 3
STAGE_FILL_TOLERANCE_RATIO = 0.85

BOOST_ACTIVATION_ATR_MULTIPLE = 2.0
BOOST_MIN_GAIN_PCT = 0.06
BOOST_RANK_LIMIT = 3
MAX_BOOSTED_HOLDINGS = 1

# 5日点火扫描维持严格突破；20日正式调仓允许贴近60日高点的强趋势标的入场。
IGNITION_RANK_LIMIT = 3
IGNITION_BREAKOUT_LOOKBACK = 60

FORMAL_ENTRY_RANK_LIMIT = 5
FORMAL_HIGH_DRAWDOWN_TOLERANCE = 0.03
FORMAL_MIN_TREND_QUALITY = 0.30
# 跨资产无量纲入场过滤：小样本(<8)绝对方向效率下限 0.10；MA20黏合区 0.80 ATR（下限 1.0%）。
FORMAL_REQUIRE_EFFICIENCY_MEDIAN = True
EFFICIENCY_MEDIAN_MIN_POOL = 8
MIN_ABSOLUTE_EFFICIENCY = 0.10
FORMAL_MIN_ENTRY_ATR_BIAS = 0.80
FORMAL_MIN_ENTRY_MA20_BIAS_FLOOR = 0.010

# 防追高、防跳空与加仓回撤护栏：新开试仓冲高上限 3%；
# 已有盈利底仓加码盘中冲高上限 6%，盘中急跌与距最高前收回撤均按 1.3*ATR20 在 [3%, 5%] 内自适应。
MAX_ENTRY_MA20_BIAS = 0.12
MAX_ENTRY_INTRADAY_JUMP = 0.03
MAX_ADDON_INTRADAY_JUMP = 0.06
MAX_ADDON_INTRADAY_DROP_ATR = 1.3
MAX_ADDON_INTRADAY_DROP_FLOOR = 0.03
MAX_ADDON_INTRADAY_DROP_CAP = 0.05
MAX_ADDON_HIGH_DRAWDOWN_ATR = 1.3
MAX_ADDON_HIGH_DRAWDOWN_FLOOR = 0.03
MAX_ADDON_HIGH_DRAWDOWN_CAP = 0.05
BULL_ADDON_TRAILING_BUFFER_ATR = 0.5

# 交易成本与最小成交约束。
MIN_COMMISSION = 5.0
COMMISSION_RATE = 0.0002
SLIPPAGE_RATE = 0.0002
MIN_ORDER_VALUE = 3000.0
ETF_LOT_SIZE = 100


# ========================= 数据与信号参数 =========================

PRICE_HISTORY_COUNT = 150
MIN_REQUIRED_BARS = 121

MIN_LIST_TRADING_DAYS = 120
LIQUIDITY_LOOKBACK = 60
MIN_MEDIAN_MONEY = 3.0e7
HOLD_MIN_MEDIAN_MONEY = 1.5e7

MOMENTUM_WEIGHTS = {
    'mom20_rank': 0.30,
    'mom60_rank': 0.30,
    'mom120_rank': 0.20,
    'risk_adjusted_rank': 0.10,
    'trend_quality_rank': 0.10,
}

MIN_TREND_QUALITY = 0.15

# 存量持仓排名缓冲、非境内资产组内缓冲、新仓最短轮动保护期（硬止损与趋势退出不受限）。
HOLD_RANK_BUFFER = 5
NON_DOMESTIC_HOLD_RANK_BUFFER = 3
MIN_HOLD_TRADING_DAYS = 5
MAX_PAIR_CORRELATION = 0.75
MAX_MACRO_GROUP_HOLDINGS = 2
MAX_MACRO_GROUP_WEIGHT = 0.50

# 单资产波动率缩放：仅降仓不加杠杆。
TARGET_ASSET_VOLATILITY = 0.32
MIN_VOLATILITY_SCALE = 0.60


# ========================= 风险控制参数 =========================

MARKET_MA_DAYS = 60
MARKET_BUFFER = 0.005
MARKET_CONFIRM_DAYS = 2
MARKET_SWITCH_COOLDOWN = 2
MARKET_REPLAY_OBSERVATIONS = 500

POSITION_HARD_STOP = 0.08
POSITION_MA20_BUFFER = 0.005

# 确认局部牛市移动保护：相对综合持仓均价走出 1.0*ATR20 后启用，回撤取 2.5*ATR20 与 5% 的较大值；
# 跌破保护线且 10 日动量为负时止盈，若深度击穿保护线超 0.5*ATR20 则无条件止盈。
BULL_ACTIVATION_ATR_MULTIPLE = 1.0
BULL_TRAILING_ATR_MULTIPLE = 2.5
BULL_TRAILING_MIN_PCT = 0.05
BULL_DEEP_TRAILING_EXTRA_ATR = 0.5

PORTFOLIO_DRAWDOWN_STOP = 0.08
PORTFOLIO_STOP_COOLDOWN = 5


# ========================= 初始化 =========================

def initialize(context):
    """配置聚宽环境、ETF元数据、市场状态和每日任务。"""
    set_benchmark(BENCHMARK)
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    set_order_cost(
        OrderCost(
            open_tax=0,
            close_tax=0,
            open_commission=COMMISSION_RATE,
            close_commission=COMMISSION_RATE,
            close_today_commission=0,
            min_commission=MIN_COMMISSION
        ),
        type='fund'
    )
    set_slippage(PriceRelatedSlippage(SLIPPAGE_RATE), type='fund')

    g.asset_definitions = get_asset_definitions()
    g.universe = [item['code'] for item in g.asset_definitions]
    g.definition_map = {
        item['code']: item for item in g.asset_definitions
    }

    g.security_dates = {}
    for security in g.universe + list(DEFENSIVE_ASSETS):
        info = get_security_info(security)
        if info is None:
            continue
        g.security_dates[security] = {
            'start_date': normalize_date(info.start_date),
            'end_date': normalize_date(info.end_date),
        }

    g.market_state = 'OFF'
    g.market_on_streak = 0
    g.market_off_streak = 0
    g.market_cooldown_until = -1
    g.last_market_signal_date = None

    current_trade_index = get_absolute_trade_index(context.current_dt.date())
    if current_trade_index is None:
        current_trade_index = -1
    initialize_market_state(context, current_trade_index)

    g.defensive_state = 'CASH'
    g.defensive_bond_streak = 0
    g.defensive_cash_streak = 0
    g.last_defensive_signal_date = None
    initialize_defensive_state(context)

    g.portfolio_high = context.portfolio.total_value
    g.portfolio_lock_until = -1
    g.initial_rebalance_pending = True
    g.retry_full_rebalance = False

    g.audit_date = None
    g.exited_today = set()

    g.position_states = {}
    g.last_candidate_scan_date = None

    run_daily(morning_risk_manage, time=MORNING_RISK_TIME)
    run_daily(daily_manage, time=DECISION_TIME)

    log.info(
        '%s初始化完成：候选ETF=%d，只使用前收盘排名；市场状态=%s，防御底仓=%s(%s)，'
        '正式调仓=%d日，点火扫描=%d日，试仓/确认/增强槽位=%.0f%%/%.0f%%/%.0f%%，'
        '确认(首笔)/牛市保护(均价)/增强(首笔)=%.1f/%.1f/max(%.1fATR,%.0f%%)，'
        '新开跳空<=%.0f%%，加仓冲高<=%.0f%%/急跌与回撤=%.1fATR(%.0f%%~%.0f%%)，'
        '相关性上限=%.2f，单宏观大类上限=%d只/%.0f%%，移动止盈下限=%.0f%%（mom10<0或深度+%.1fATR）'
        % (
            STRATEGY_VERSION,
            len(g.universe),
            g.market_state,
            g.defensive_state,
            active_safe_asset(),
            REBALANCE_INTERVAL,
            IGNITION_SCAN_INTERVAL,
            RISK_SLOT_WEIGHT * STARTER_WEIGHT_RATIO * 100,
            RISK_SLOT_WEIGHT * 100,
            BOOSTED_SLOT_WEIGHT * 100,
            CONFIRM_ATR_MULTIPLE,
            BULL_ACTIVATION_ATR_MULTIPLE,
            BOOST_ACTIVATION_ATR_MULTIPLE,
            BOOST_MIN_GAIN_PCT * 100,
            MAX_ENTRY_INTRADAY_JUMP * 100,
            MAX_ADDON_INTRADAY_JUMP * 100,
            MAX_ADDON_HIGH_DRAWDOWN_ATR,
            MAX_ADDON_HIGH_DRAWDOWN_FLOOR * 100,
            MAX_ADDON_HIGH_DRAWDOWN_CAP * 100,
            MAX_PAIR_CORRELATION,
            MAX_MACRO_GROUP_HOLDINGS,
            MAX_MACRO_GROUP_WEIGHT * 100,
            BULL_TRAILING_MIN_PCT * 100,
            BULL_DEEP_TRAILING_EXTRA_ATR
        )
    )


# ========================= 每日任务入口 =========================

def prepare_daily_state(context):
    """在每天第一次任务执行时重置当日退出集合，避免跨日误排除标的。"""
    current_date = normalize_date(context.current_dt)
    if g.audit_date == current_date:
        return
    g.audit_date = current_date
    g.exited_today = set()
    synchronize_position_states(context)


def morning_risk_manage(context):
    """10:00仅执行盘中成本硬止损，不使用未完成日线判断趋势。"""
    prepare_daily_state(context)
    exited = check_position_risk(
        context=context,
        trigger_time=MORNING_RISK_TIME,
        allow_trend_exit=False
    )
    g.exited_today.update(exited)


def daily_manage(context):
    """14:35统一处理组合风险、市场状态、单标的趋势退出和正式调仓。"""
    prepare_daily_state(context)
    trade_index = get_absolute_trade_index(context.current_dt.date())
    if trade_index is None:
        log.warn('无法取得绝对交易日序号，为避免错误交易，本日全部决策跳过')
        return

    old_market_state = g.market_state
    market_switched = update_market_state(context, trade_index)
    defensive_switched = update_defensive_state(context)
    switched_to_on = (
        market_switched
        and old_market_state == 'OFF'
        and g.market_state == 'ON'
    )

    # 组合级止损优先级最高。
    if check_portfolio_drawdown_stop(context, trade_index):
        return

    # 锁定期内每日重复校准防御目标，处理停牌或跌停遗留仓位。
    if trade_index < g.portfolio_lock_until:
        execute_target_portfolio(
            context,
            {SAFE_ASSET: MAX_TOTAL_EXPOSURE},
            '组合回撤锁定期，仅持有货币ETF'
        )
        return

    lock_just_released = (
        g.portfolio_lock_until >= 0
        and trade_index >= g.portfolio_lock_until
    )
    if lock_just_released:
        g.portfolio_lock_until = -1
        g.portfolio_high = context.portfolio.total_value

    # 下午使用前收盘完整日线检查趋势退出与移动保护。
    exited = check_position_risk(
        context=context,
        trigger_time=DECISION_TIME,
        allow_trend_exit=True
    )
    g.exited_today.update(exited)
    remaining = remaining_exit_positions(context, g.exited_today)
    if remaining:
        log.warn('有触发退出的风险仓仍未清掉，本轮暂停新增，剩余份额=%s' % remaining)
        if market_switched or lock_just_released or is_fixed_rebalance_day(trade_index):
            g.retry_full_rebalance = True
        return

    full_rebalance_due = (
        g.initial_rebalance_pending
        or g.retry_full_rebalance
        or is_fixed_rebalance_day(trade_index)
        or market_switched
        or lock_just_released
    )
    ignition_scan_due = is_ignition_scan_day(trade_index)
    if not (full_rebalance_due or ignition_scan_due):
        if defensive_switched:
            defensive_reason = '防御底仓切换至%s' % active_safe_asset()
        elif g.exited_today:
            defensive_reason = '风控退出后闲置现金归集'
        else:
            defensive_reason = '闲置现金归集至防御底仓'
        rebalance_defensive_layer(context, defensive_reason)
        return

    held_risk = risk_holdings(context)
    scored, returns_map = calculate_ranked_candidates(context.previous_date, held_risk)
    if scored is None:
        if full_rebalance_due:
            g.retry_full_rebalance = True
        if g.exited_today or defensive_switched:
            rebalance_defensive_layer(context, '数据异常跳过调仓：防御底仓维护')
        return
    g.last_candidate_scan_date = normalize_date(context.previous_date)
    update_rank_streaks(scored, trade_index)

    if not full_rebalance_due:
        run_ignition_scan(
            context=context,
            trade_index=trade_index,
            scored=scored,
            returns_map=returns_map,
            excluded=g.exited_today
        )
        return

    selected = select_with_buffer_and_correlation(
        context=context,
        scored=scored,
        returns_map=returns_map,
        trade_index=trade_index,
        excluded=g.exited_today,
        switched_to_on=switched_to_on
    )
    update_selected_position_stages(
        context=context,
        selected=selected,
        scored=scored,
        trade_index=trade_index
    )
    activate_best_boost(selected, scored)
    target_weights = build_target_weights(
        selected=selected,
        scored=scored,
        use_position_stages=True,
        context=context
    )

    reasons = []
    if g.retry_full_rebalance:
        reasons.append('重试上次未完成的正式调仓')
    if g.initial_rebalance_pending:
        reasons.append('启动后首次建仓')
    if is_fixed_rebalance_day(trade_index):
        reasons.append('命中固定调仓日')
    if market_switched:
        reasons.append('沪深300风险状态切换')
    if lock_just_released:
        reasons.append('组合锁定期结束')

    before = snapshot_position_stages(context)
    execute_target_portfolio(
        context,
        target_weights,
        '/'.join(reasons) if reasons else '正式调仓'
    )
    finalize_position_stages(context, before, target_weights)
    log_rebalance_summary(scored, selected, target_weights, reasons)
    g.retry_full_rebalance = False
    g.initial_rebalance_pending = False


# ========================= 固定交易日历 =========================

def normalize_date(value):
    """把date、datetime和Timestamp统一转换为不含时间的date对象。"""
    if value is None or pd.isnull(value):
        return None
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    return pd.Timestamp(value).date()


def get_absolute_trade_index(trade_date):
    """返回固定锚点至目标日期的A股交易日序号。"""
    trade_date = normalize_date(trade_date)
    if trade_date is None or trade_date < CALENDAR_ANCHOR_DATE:
        return None
    trade_days = get_trade_days(
        start_date=CALENDAR_ANCHOR_DATE,
        end_date=trade_date
    )
    if trade_days is None or len(trade_days) == 0:
        return None
    return len(trade_days) - 1


def is_fixed_rebalance_day(trade_index):
    """判断当前绝对交易日序号是否命中固定20日调仓相位。"""
    if trade_index is None or trade_index < REBALANCE_PHASE:
        return False
    return (trade_index - REBALANCE_PHASE) % REBALANCE_INTERVAL == 0


def is_ignition_scan_day(trade_index):
    """判断当前绝对交易日序号是否命中固定5日局部牛市扫描。"""
    if trade_index is None or trade_index < IGNITION_SCAN_PHASE:
        return False
    return (trade_index - IGNITION_SCAN_PHASE) % IGNITION_SCAN_INTERVAL == 0


# ========================= 沪深300风险状态机 =========================

def initialize_market_state(context, current_trade_index):
    """回放启动日前历史行情，恢复连续确认和剩余冷静期状态。"""
    count = MARKET_REPLAY_OBSERVATIONS + MARKET_MA_DAYS + 5
    history = get_price(
        BENCHMARK,
        count=count,
        end_date=context.previous_date,
        frequency='1d',
        fields=['close'],
        fq='pre'
    )
    if history is None or len(history) < MARKET_MA_DAYS + 5:
        g.last_market_signal_date = normalize_date(context.previous_date)
        log.warn('沪深300历史数据不足，初始风险状态保持OFF')
        return

    close = history['close'].astype(float).dropna()
    state = 'OFF'
    on_streak = 0
    off_streak = 0
    local_index = -1
    local_cooldown_until = -1

    for i in range(MARKET_MA_DAYS + 4, len(close)):
        local_index += 1
        last_close = close.iloc[i]
        ma60 = close.iloc[i - MARKET_MA_DAYS + 1:i + 1].mean()
        ma60_five_days_ago = close.iloc[
            i - MARKET_MA_DAYS - 4:i - 4
        ].mean()

        off_condition = last_close < ma60 * (1.0 - MARKET_BUFFER)
        on_condition = (
            last_close > ma60 * (1.0 + MARKET_BUFFER)
            and ma60 > ma60_five_days_ago
        )

        if state == 'ON':
            on_streak = 0
            off_streak = off_streak + 1 if off_condition else 0
            if off_streak >= MARKET_CONFIRM_DAYS:
                state = 'OFF'
                off_streak = 0
                local_cooldown_until = max(
                    local_cooldown_until,
                    local_index + MARKET_SWITCH_COOLDOWN
                )
        else:
            off_streak = 0
            on_streak = on_streak + 1 if on_condition else 0
            if (
                on_streak >= MARKET_CONFIRM_DAYS
                and local_index >= local_cooldown_until
            ):
                state = 'ON'
                on_streak = 0

    cooldown_remaining = max(0, local_cooldown_until - local_index)
    g.market_state = state
    g.market_on_streak = on_streak
    g.market_off_streak = off_streak
    g.market_cooldown_until = current_trade_index + cooldown_remaining
    g.last_market_signal_date = normalize_date(context.previous_date)

    log.info(
        '沪深300状态回放完成：状态=%s，ON连续=%d，OFF连续=%d，冷静剩余=%d日'
        % (state, on_streak, off_streak, cooldown_remaining)
    )


def get_market_snapshot(as_of_date):
    """读取指定历史截面的沪深300收盘、MA60和五日前MA60。"""
    history = get_price(
        BENCHMARK,
        count=MARKET_MA_DAYS + 10,
        end_date=as_of_date,
        frequency='1d',
        fields=['close'],
        fq='pre'
    )
    if history is None or len(history) < MARKET_MA_DAYS + 5:
        return None

    close = history['close'].astype(float).dropna()
    if len(close) < MARKET_MA_DAYS + 5:
        return None

    return {
        'close': close.iloc[-1],
        'ma60': close.tail(MARKET_MA_DAYS).mean(),
        'ma60_five_days_ago': close.iloc[-(MARKET_MA_DAYS + 5):-5].mean(),
    }


def update_market_state(context, trade_index):
    """按前收盘信号更新A股风险状态，并返回本日是否发生状态切换。"""
    signal_date = normalize_date(context.previous_date)
    if signal_date == g.last_market_signal_date:
        return False

    try:
        snapshot = get_market_snapshot(context.previous_date)
    except Exception as error:
        log.warn('沪深300状态取数失败，继续执行组合风控：%s' % error)
        return False
    g.last_market_signal_date = signal_date
    if snapshot is None:
        log.warn('沪深300状态数据不足，本日维持原状态%s' % g.market_state)
        return False

    last_close = snapshot['close']
    ma60 = snapshot['ma60']
    ma60_five_days_ago = snapshot['ma60_five_days_ago']
    off_condition = last_close < ma60 * (1.0 - MARKET_BUFFER)
    on_condition = (
        last_close > ma60 * (1.0 + MARKET_BUFFER)
        and ma60 > ma60_five_days_ago
    )
    old_state = g.market_state

    if g.market_state == 'ON':
        g.market_on_streak = 0
        g.market_off_streak = g.market_off_streak + 1 if off_condition else 0
        if g.market_off_streak >= MARKET_CONFIRM_DAYS:
            g.market_state = 'OFF'
            g.market_off_streak = 0
            g.market_cooldown_until = max(
                g.market_cooldown_until,
                trade_index + MARKET_SWITCH_COOLDOWN
            )
    else:
        g.market_off_streak = 0
        g.market_on_streak = g.market_on_streak + 1 if on_condition else 0
        if (
            g.market_on_streak >= MARKET_CONFIRM_DAYS
            and trade_index >= g.market_cooldown_until
        ):
            g.market_state = 'ON'
            g.market_on_streak = 0

    switched = old_state != g.market_state
    if switched:
        log.info(
            '沪深300风险状态%s→%s；前收=%.3f，MA60=%.3f'
            % (old_state, g.market_state, last_close, ma60)
        )
    return switched


# ========================= 防御底仓状态机（十年国债 / 货币ETF） =========================

def active_safe_asset():
    """返回当前生效的防御底仓标的：国债多头趋势用十年国债ETF，否则用货币ETF。"""
    return DEFENSIVE_BOND_ASSET if g.defensive_state == 'BOND' else SAFE_ASSET


def get_defensive_bond_snapshot(as_of_date):
    """读取十年国债ETF在指定历史截面的前收盘、MA60和五日前MA60。"""
    date_info = g.security_dates.get(DEFENSIVE_BOND_ASSET)
    as_of_date = normalize_date(as_of_date)
    if date_info is None or as_of_date is None:
        return None
    if date_info['start_date'] is not None and date_info['start_date'] > as_of_date:
        return None
    if date_info['end_date'] is not None and date_info['end_date'] < as_of_date:
        return None

    history = get_price(
        DEFENSIVE_BOND_ASSET,
        count=DEFENSIVE_BOND_MA_DAYS + 10,
        end_date=as_of_date,
        frequency='1d',
        fields=['close'],
        fq='pre'
    )
    if history is None or len(history) < DEFENSIVE_BOND_MA_DAYS + 5:
        return None

    close = history['close'].astype(float).dropna()
    close = close[close > 0]
    if len(close) < DEFENSIVE_BOND_MA_DAYS + 5:
        return None

    return {
        'close': float(close.iloc[-1]),
        'ma60': float(close.tail(DEFENSIVE_BOND_MA_DAYS).mean()),
        'ma60_five_days_ago': float(close.iloc[-(DEFENSIVE_BOND_MA_DAYS + 5):-5].mean()),
    }


def initialize_defensive_state(context):
    """回放启动日前十年国债ETF历史行情，恢复防御底仓趋势状态与连续确认计数。"""
    g.last_defensive_signal_date = normalize_date(context.previous_date)
    date_info = g.security_dates.get(DEFENSIVE_BOND_ASSET)
    if date_info is None:
        log.warn('防御国债%s元数据缺失，防御底仓保持CASH' % DEFENSIVE_BOND_ASSET)
        return

    count = DEFENSIVE_BOND_REPLAY_OBSERVATIONS + DEFENSIVE_BOND_MA_DAYS + 5
    try:
        history = get_price(
            DEFENSIVE_BOND_ASSET,
            count=count,
            end_date=context.previous_date,
            frequency='1d',
            fields=['close'],
            fq='pre'
        )
    except Exception as error:
        log.warn('防御国债历史取数失败，初始防御底仓保持CASH：%s' % error)
        return

    if history is None or len(history) < DEFENSIVE_BOND_MA_DAYS + 5:
        log.info('防御国债历史数据不足，初始防御底仓保持CASH')
        return

    close = history['close'].astype(float).dropna()
    close = close[close > 0]
    if len(close) < DEFENSIVE_BOND_MA_DAYS + 5:
        log.info('防御国债有效收盘不足，初始防御底仓保持CASH')
        return

    state = 'CASH'
    bond_streak = 0
    cash_streak = 0
    for i in range(DEFENSIVE_BOND_MA_DAYS + 4, len(close)):
        last_close = float(close.iloc[i])
        ma60 = float(close.iloc[i - DEFENSIVE_BOND_MA_DAYS + 1:i + 1].mean())
        ma60_five_days_ago = float(
            close.iloc[i - DEFENSIVE_BOND_MA_DAYS - 4:i - 4].mean()
        )
        cash_condition = last_close < ma60 * (1.0 - DEFENSIVE_BOND_BUFFER)
        bond_condition = (
            last_close > ma60 * (1.0 + DEFENSIVE_BOND_BUFFER)
            and ma60 > ma60_five_days_ago
        )
        if state == 'BOND':
            bond_streak = 0
            cash_streak = cash_streak + 1 if cash_condition else 0
            if cash_streak >= DEFENSIVE_BOND_CONFIRM_DAYS:
                state = 'CASH'
                cash_streak = 0
        else:
            cash_streak = 0
            bond_streak = bond_streak + 1 if bond_condition else 0
            if bond_streak >= DEFENSIVE_BOND_CONFIRM_DAYS:
                state = 'BOND'
                bond_streak = 0

    g.defensive_state = state
    g.defensive_bond_streak = bond_streak
    g.defensive_cash_streak = cash_streak
    log.info(
        '防御底仓状态回放完成：状态=%s(%s)，BOND连续=%d，CASH连续=%d'
        % (state, active_safe_asset(), bond_streak, cash_streak)
    )


def update_defensive_state(context):
    """按前收盘完整日线更新十年国债防御底仓状态，并返回本日是否发生切换。"""
    signal_date = normalize_date(context.previous_date)
    if signal_date == g.last_defensive_signal_date:
        return False

    try:
        snapshot = get_defensive_bond_snapshot(context.previous_date)
    except Exception as error:
        log.warn('防御国债状态取数失败，维持原状态%s：%s' % (g.defensive_state, error))
        return False
    g.last_defensive_signal_date = signal_date
    if snapshot is None:
        return False

    last_close = snapshot['close']
    ma60 = snapshot['ma60']
    ma60_five_days_ago = snapshot['ma60_five_days_ago']
    cash_condition = last_close < ma60 * (1.0 - DEFENSIVE_BOND_BUFFER)
    bond_condition = (
        last_close > ma60 * (1.0 + DEFENSIVE_BOND_BUFFER)
        and ma60 > ma60_five_days_ago
    )
    old_state = g.defensive_state

    if g.defensive_state == 'BOND':
        g.defensive_bond_streak = 0
        g.defensive_cash_streak = g.defensive_cash_streak + 1 if cash_condition else 0
        if g.defensive_cash_streak >= DEFENSIVE_BOND_CONFIRM_DAYS:
            g.defensive_state = 'CASH'
            g.defensive_cash_streak = 0
    else:
        g.defensive_cash_streak = 0
        g.defensive_bond_streak = g.defensive_bond_streak + 1 if bond_condition else 0
        if g.defensive_bond_streak >= DEFENSIVE_BOND_CONFIRM_DAYS:
            g.defensive_state = 'BOND'
            g.defensive_bond_streak = 0

    switched = old_state != g.defensive_state
    if switched:
        log.info(
            '防御底仓状态%s→%s（目标=%s）；%s前收=%.3f，MA60=%.3f'
            % (
                old_state,
                g.defensive_state,
                active_safe_asset(),
                DEFENSIVE_BOND_ASSET,
                last_close,
                ma60
            )
        )
    return switched


# ========================= ETF横截面评分 =========================

def calculate_ranked_candidates(as_of_date, held_securities=()):
    """在历史截面筛选同主题流动性代表，并计算价格趋势综合排名与组内排名。"""
    as_of_date = normalize_date(as_of_date)
    returns_map = {}
    held_securities = set(held_securities or ()) - set(DEFENSIVE_ASSETS)

    try:
        eligibility_days = get_trade_days(
            end_date=as_of_date,
            count=max(PRICE_HISTORY_COUNT, MIN_LIST_TRADING_DAYS)
        )
        if eligibility_days is None or len(eligibility_days) < MIN_LIST_TRADING_DAYS:
            log.warn('排名数据失败：交易日历不足，跳过本次排名换仓')
            return None, {}
        trading_dates = pd.DatetimeIndex(pd.to_datetime(eligibility_days)).normalize()
        oldest_allowed_start = normalize_date(eligibility_days[-MIN_LIST_TRADING_DAYS])
        requested = list(dict.fromkeys(list(g.universe) + sorted(held_securities)))
        raw = get_price(
            requested,
            count=PRICE_HISTORY_COUNT,
            end_date=as_of_date,
            frequency='1d',
            fields=['close', 'high', 'low', 'money', 'paused'],
            fq='pre',
            panel=False
        )
    except Exception as error:
        log.warn('排名数据失败：%s；跳过本次排名换仓' % error)
        return None, {}

    required_columns = {'code', 'time', 'close', 'high', 'low', 'money', 'paused'}
    if raw is None or raw.empty or not required_columns.issubset(raw.columns):
        log.warn('排名数据失败：批量ETF行情为空或缺少字段；跳过本次排名换仓')
        return None, {}

    if normalize_date(pd.to_datetime(raw['time'], errors='coerce').max()) != as_of_date:
        log.warn('排名数据失败：批量行情缺少最新交易日，跳过排名换仓')
        return None, {}

    for security in held_securities:
        date_info = g.security_dates.get(security)
        if date_info and (
            (date_info['start_date'] is not None and date_info['start_date'] > oldest_allowed_start)
            or (date_info['end_date'] is not None and date_info['end_date'] < as_of_date)
        ):
            continue
        held_rows = raw[raw['code'] == security].sort_values('time')
        if not held_rows.empty and held_rows['paused'].iloc[-1] == 1:
            continue
        closes = pd.to_numeric(held_rows['close'], errors='coerce')
        valid_closes = np.isfinite(closes) & (closes > 0)
        if (
            valid_closes.sum() < MIN_REQUIRED_BARS
            or normalize_date(held_rows['time'].iloc[-1]) != as_of_date
            or not bool(valid_closes.iloc[-1])
        ):
            log.warn('排名数据失败：实际持仓%s评分行情不足或最新收盘缺失，跳过排名换仓' % security)
            return None, {}

    for security in requested:
        returns_map[security] = calculate_calendar_daily_returns(
            raw[raw['code'] == security], trading_dates
        )

    records = []
    for security in g.universe:
        definition = g.definition_map[security]
        date_info = g.security_dates.get(security)
        if date_info is None:
            continue
        if (
            date_info['start_date'] is None
            or date_info['start_date'] > oldest_allowed_start
        ):
            continue
        if (
            date_info['end_date'] is not None
            and date_info['end_date'] < as_of_date
        ):
            continue

        security_rows = raw[raw['code'] == security].sort_values('time')
        if len(security_rows) < MIN_REQUIRED_BARS:
            continue
        if (
            normalize_date(security_rows['time'].iloc[-1]) != as_of_date
            or bool(security_rows['paused'].iloc[-1])
            or not np.isfinite(security_rows['close'].iloc[-1])
            or security_rows['close'].iloc[-1] <= 0
        ):
            continue

        valid = security_rows['close'].notnull() & (security_rows['close'] > 0)
        security_rows = security_rows.loc[valid]
        if len(security_rows) < MIN_REQUIRED_BARS:
            continue

        close = security_rows['close'].astype(float)
        high = security_rows['high'].astype(float).fillna(close)
        low = security_rows['low'].astype(float).fillna(close)
        money = security_rows['money'].astype(float).fillna(0)
        metrics = calculate_price_metrics(close, high, low, money)
        if metrics is None:
            continue

        min_money_threshold = (
            HOLD_MIN_MEDIAN_MONEY
            if security in held_securities
            else MIN_MEDIAN_MONEY
        )
        if metrics['money60'] < min_money_threshold:
            if security in held_securities:
                log.warn(
                    '存量持仓流动性不足：%s，近60日中位成交额%.2f万元低于存量门槛%.0f万元'
                    % (security, metrics['money60'] / 1e4, HOLD_MIN_MEDIAN_MONEY / 1e4)
                )
            continue

        record = {
            'code': security,
            'name': definition['name'],
            'bucket': definition['bucket'],
            'driver': definition['driver'],
            'macro_group': definition['macro_group'],
            'domestic_risk': definition['domestic_risk'],
        }
        record.update(metrics)
        records.append(record)

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame, returns_map

    frame['is_held'] = frame['code'].isin(held_securities)
    if g.market_state == 'OFF':
        frame = frame[(~frame['domestic_risk']) | frame['is_held']]
    # 同 bucket 去重时优先保留当前已持仓标的，防止流动性微幅反超导致存量仓位被误杀。
    frame = frame.sort_values(
        ['bucket', 'is_held', 'money60'], ascending=[True, False, False]
    ).drop_duplicates('bucket', keep='first')

    bull_protected_codes = {
        code for code in held_securities
        if g.position_states.get(code, {}).get('bull_active', False)
    }
    ordinary_pass = (
        (frame['last_close'] > frame['ma20'])
        & (frame['last_close'] > frame['ma60'])
        & (frame['mom20'] > 0)
        & (frame['mom60'] > 0)
        & (frame['mom120'] > -0.03)
        & (frame['trend_quality'] >= MIN_TREND_QUALITY)
    )
    # 与日频风控的 MA60 结构破位口径保持严格一致：仅当跌破 MA60 缓冲且 20 日动量为负时才淘汰。
    bull_structural_break = (
        (frame['last_close'] < frame['ma60'] * (1.0 - POSITION_MA20_BUFFER))
        & (frame['mom20'] < 0)
    )
    bull_hold_pass = (
        frame['code'].isin(bull_protected_codes)
        & (~bull_structural_break)
    )
    frame = frame[ordinary_pass | bull_hold_pass].copy()
    if frame.empty:
        return frame, returns_map

    # 第一阶段截面打分：用于在同 driver 内部择优，避免多 bucket 板块挤占最终截面排名与中位数。
    frame = score_candidate_frame(frame)

    # 每个 driver 仅保留得分最高的 1 只代表进入最终截面，同时无条件保留当前存量持仓。
    top_by_driver = frame.drop_duplicates('driver', keep='first')['code']
    keep_mask = frame['is_held'] | frame['code'].isin(top_by_driver)
    frame = frame[keep_mask].copy()

    # 第二阶段截面重排：在按 driver 去拥挤后的正交候选集上计算最终百分位得分与排名。
    frame = score_candidate_frame(frame)
    frame['rank'] = np.arange(1, len(frame) + 1)
    # 境内与非境内各自维护组内排名，避免OFF→ON池子扩容时误杀强势海外/黄金仓位。
    frame['group_rank'] = (
        frame.groupby('domestic_risk').cumcount() + 1
    ).astype(int)

    return frame, returns_map


def score_candidate_frame(frame):
    """计算横截面百分位得分并按综合分、60日动量、20日动量降序排列。"""
    scored = frame.copy()
    scored['mom20_rank'] = scored['mom20'].rank(pct=True)
    scored['mom60_rank'] = scored['mom60'].rank(pct=True)
    scored['mom120_rank'] = scored['mom120'].rank(pct=True)
    scored['risk_adjusted_rank'] = scored['risk_adjusted'].rank(pct=True)
    scored['trend_quality_rank'] = scored['trend_quality'].rank(pct=True)

    scored['score'] = 0.0
    for column, weight in MOMENTUM_WEIGHTS.items():
        scored['score'] += scored[column] * weight

    return scored.sort_values(
        ['score', 'mom60', 'mom20'],
        ascending=False
    ).reset_index(drop=True)


def calculate_price_metrics(close, high, low, money):
    """计算单只ETF的趋势、突破、ATR、方向效率和流动性指标。"""
    if len(close) < MIN_REQUIRED_BARS:
        return None

    close = close.tail(PRICE_HISTORY_COUNT)
    high = high.reindex(close.index).fillna(close)
    low = low.reindex(close.index).fillna(close)
    money = money.reindex(close.index).fillna(0)
    last_close = close.iloc[-1]
    mom20 = last_close / close.iloc[-21] - 1.0
    mom60 = last_close / close.iloc[-61] - 1.0
    mom120 = last_close / close.iloc[-121] - 1.0
    ma20 = close.tail(20).mean()
    ma60 = close.tail(60).mean()

    prior_high60 = close.iloc[-(IGNITION_BREAKOUT_LOOKBACK + 1):-1].max()

    efficiency_window = close.tail(61)
    path_length = efficiency_window.diff().abs().sum()
    efficiency60 = (
        abs(efficiency_window.iloc[-1] - efficiency_window.iloc[0])
        / path_length
        if path_length > 0 else 0.0
    )

    atr20 = calculate_atr(high, low, close, 20)

    daily_returns = close.pct_change().dropna()
    vol60 = daily_returns.tail(60).std(ddof=1) * math.sqrt(252)
    money60 = money.tail(LIQUIDITY_LOOKBACK).median()
    if (
        pd.isnull(vol60)
        or vol60 <= 0
        or pd.isnull(money60)
        or pd.isnull(atr20)
        or atr20 <= 0
    ):
        return None

    risk_adjusted = mom60 / max(vol60, 0.05)
    trend_quality = calculate_log_trend_quality(close.tail(60))

    return {
        'last_close': last_close,
        'mom20': mom20,
        'mom60': mom60,
        'mom120': mom120,
        'ma20': ma20,
        'ma60': ma60,
        'prior_high60': prior_high60,
        'efficiency60': efficiency60,
        'atr20': atr20,
        'vol60': vol60,
        'money60': money60,
        'risk_adjusted': risk_adjusted,
        'trend_quality': trend_quality,
    }


def calculate_atr(high, low, close, lookback):
    """按完整日线计算真实波幅均值。"""
    aligned = pd.concat(
        [high.rename('high'), low.rename('low'), close.rename('close')],
        axis=1,
        join='inner'
    ).dropna()
    if len(aligned) < lookback + 1:
        return np.nan

    previous_close = aligned['close'].shift(1)
    true_range = pd.concat(
        [
            aligned['high'] - aligned['low'],
            (aligned['high'] - previous_close).abs(),
            (aligned['low'] - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)
    return true_range.dropna().tail(lookback).mean()


def calculate_log_trend_quality(close):
    """返回60日对数价格线性趋势的R²。"""
    values = np.asarray(close, dtype=float)
    if len(values) < 20 or np.any(values <= 0):
        return 0.0

    y = np.log(values)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual_sum = np.sum((y - fitted) ** 2)
    total_sum = np.sum((y - np.mean(y)) ** 2)
    if total_sum <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - residual_sum / total_sum))


# ========================= 选取、防追高与阶段状态 =========================

def refresh_position_price_basis(security, state, context):
    """重查固定锚日，按同一动态复权尺度换算跨日保存的价格。"""
    anchor_date = state.get('price_anchor_date')
    anchor_close = state.get('entry_signal_close', np.nan)
    if anchor_date is None or not np.isfinite(anchor_close) or anchor_close <= 0:
        state['price_basis_ready'] = False
        return
    basis_date = normalize_date(context.current_dt)
    if state.get('price_basis_date') == basis_date:
        return
    state['price_basis_date'] = basis_date
    try:
        history = get_price(
            security,
            count=1,
            end_date=anchor_date,
            frequency='1d',
            fields=['close'],
            fq='pre'
        )
        if history is None or len(history) != 1:
            raise ValueError('缺少复权锚点')
        if normalize_date(history.index[-1]) != normalize_date(anchor_date):
            raise ValueError('复权锚点日期不一致')
        refreshed_close = float(history['close'].iloc[-1])
        if not np.isfinite(refreshed_close) or refreshed_close <= 0:
            raise ValueError('无效复权锚点')
        scale = refreshed_close / anchor_close
        for field in ('entry_signal_close', 'entry_atr', 'first_fill_cost', 'highest_close'):
            value = state.get(field, np.nan)
            if np.isfinite(value):
                state[field] = float(value) * scale
        if abs(scale - 1.0) > 1e-10:
            state.pop('pending_confirm_amount', None)
            state.pop('pending_boost_amount', None)
            state.pop('pending_order_price', None)
        state['price_basis_date'] = basis_date
        state['price_basis_ready'] = True
    except Exception as error:
        state['price_basis_ready'] = False
        log.warn('%s复权锚点不可用，本日停用ATR升级及慢保护：%s' % (security, error))


def synchronize_position_states(context, prune_missing=True, reconcile_pending=True):
    """同步实际持仓成本与阶段，首次正仓成本仅捕捉一次。"""
    g.stage_signal_date = normalize_date(context.previous_date)
    g.stage_current_date = normalize_date(context.current_dt)
    actual_holdings = set(risk_holdings(context))
    for security in list(g.position_states):
        if prune_missing and security not in actual_holdings:
            del g.position_states[security]
    for security in actual_holdings:
        position = context.portfolio.positions[security]
        if security not in g.position_states:
            reference_price = float(position.avg_cost) if position.avg_cost > 0 else np.nan
            g.position_states[security] = {
                'stage': 'confirmed',
                'boosted': False,
                'actual_stage': 'confirmed',
                'actual_boosted': False,
                'entry_trade_index': None,
                'entry_signal_close': reference_price,
                'first_fill_cost': reference_price,
                'actual_avg_cost': reference_price,
                'entry_atr': np.nan,
                'highest_close': reference_price,
                'rank_streak': 0,
                'last_streak_trade_index': None,
                'bull_active': False,
                'price_basis_ready': False,
            }
            log.info('%s登记为重启旧持仓，缺少入场历史，沿用普通MA20退出' % security)
            continue
        state = g.position_states[security]
        state['actual_amount'] = float(position.total_amount)
        state['actual_avg_cost'] = (
            float(position.avg_cost) if position.avg_cost > 0 else np.nan
        )
        refresh_position_price_basis(security, state, context)
        if (
            state.get('price_basis_ready', False)
            and not np.isfinite(state.get('first_fill_cost', np.nan))
            and position.avg_cost > 0
        ):
            state['first_fill_cost'] = float(position.avg_cost)
            state['highest_close'] = state['first_fill_cost']
            state['actual_stage'] = 'starter'
            state['actual_boosted'] = False
            log.info(
                '%s首次实际成交成本=%.3f，信号阶段=%s'
                % (security, state['first_fill_cost'], state['stage'])
            )
        if reconcile_pending:
            reconcile_filled_position_stage(state, float(position.total_amount))
            if state.get('pending_order_date') != g.stage_current_date:
                state.pop('pending_confirm_amount', None)
                state.pop('pending_boost_amount', None)
                state.pop('pending_order_price', None)


def stage_target_reached(amount, target_amount, price=None):
    """允许85%到位容差或不足一笔最小成交额的微小尾差，避免因现金/最小门槛误降级。"""
    if target_amount is None or target_amount <= 0:
        return False
    if amount + 1e-6 >= target_amount * STAGE_FILL_TOLERANCE_RATIO:
        return True
    if (
        price is not None
        and np.isfinite(price)
        and price > 0
        and amount + 1e-6 >= target_amount * 0.75
    ):
        min_trade = max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE)
        if (target_amount - amount) * price < min_trade:
            return True
    return False


def reconcile_filled_position_stage(state, amount):
    """按容差核对确认与增强是否到位，未到位则维持原实际阶段。"""
    if amount <= 0:
        return
    if state.get('actual_stage') is None:
        state['actual_stage'] = 'starter'
    price = state.get('pending_order_price')
    confirmed_amount = state.get('pending_confirm_amount')
    boosted_amount = state.get('pending_boost_amount')
    if stage_target_reached(amount, confirmed_amount, price):
        state['actual_stage'] = 'confirmed'
    if stage_target_reached(amount, boosted_amount, price):
        state['actual_stage'] = 'confirmed'
        state['actual_boosted'] = True
    if state.get('stage') != 'exiting':
        state['stage'] = state['actual_stage']
        state['boosted'] = state.get('actual_boosted', False)


def snapshot_position_stages(context):
    """保存委托前的份额、报价与净值，成交后的涨跌不改变验收数量。"""
    before = {
        security: float(position.total_amount)
        for security, position in context.portfolio.positions.items()
        if security not in DEFENSIVE_ASSETS and position.total_amount > 0
    }
    current_data = get_current_data()
    prices = {}
    for security in set(before) | set(g.position_states):
        price = quote_price(current_data[security])
        if price is not None:
            prices[security] = float(price)
    before['_prices'] = prices
    before['_total_value'] = float(context.portfolio.total_value)
    return before


def stage_target_amount(before, security, weight):
    """与执行器一致：已有尾股保留，只把需要增买的差额向下取整手。"""
    price = before.get('_prices', {}).get(security)
    nav = before.get('_total_value')
    if price is None or nav is None or price <= 0:
        return None
    return target_share_count(before.get(security, 0), weight * nav, price)


def finalize_position_stages(context, before, target_weights):
    """依委托前的可执行目标收尾，并记录实际阶段。"""
    signal_states = {
        security: (state.get('stage'), state.get('boosted', False))
        for security, state in g.position_states.items()
    }
    synchronize_position_states(context, prune_missing=False, reconcile_pending=False)
    for security, signal in signal_states.items():
        state = g.position_states.get(security)
        if state is None:
            continue
        desired_stage, desired_boosted = signal
        state['signal_stage'] = desired_stage
        state['signal_boosted'] = desired_boosted
        state.pop('pending_confirm_amount', None)
        state.pop('pending_boost_amount', None)
        state.pop('pending_order_price', None)
        if desired_stage == 'exiting' or target_weights.get(security, 0) <= 0:
            continue
        weight = float(target_weights[security])
        state['pending_order_price'] = before.get('_prices', {}).get(security)
        if desired_stage == 'confirmed':
            confirmed_weight = (
                weight * (RISK_SLOT_WEIGHT / BOOSTED_SLOT_WEIGHT)
                if desired_boosted else weight
            )
            state['pending_confirm_amount'] = stage_target_amount(
                before, security, confirmed_weight
            )
            if desired_boosted:
                state['pending_boost_amount'] = stage_target_amount(
                    before, security, weight
                )
        state['pending_order_date'] = normalize_date(context.current_dt)
        state['target_amount'] = stage_target_amount(before, security, weight)
        state['target_value'] = weight * before.get('_total_value', context.portfolio.total_value)
        position = get_position_or_none(context, security)
        amount = float(position.total_amount) if position is not None else 0.0
        state['actual_amount'] = amount
        if amount > 0:
            reconcile_filled_position_stage(state, amount)
        else:
            state['actual_stage'] = None
            state['actual_boosted'] = False
            state['stage'] = 'starter'
            state['boosted'] = False
        log.info(
            '%s阶段核对：信号=%s/%s，实际=%s/%s，份额=%.0f，目标份额=%s'
            % (
                security,
                desired_stage,
                desired_boosted,
                state['actual_stage'],
                state['actual_boosted'],
                amount,
                state['target_amount']
            )
        )


def calculate_bull_trailing_line(highest_close, atr20):
    """统一计算局部牛市移动保护线与保护宽度，供风控退出与加仓守卫共用。"""
    trailing_distance = max(
        BULL_TRAILING_ATR_MULTIPLE * atr20,
        highest_close * BULL_TRAILING_MIN_PCT
    )
    return highest_close - trailing_distance, trailing_distance


def stage_profit_cushion_met(security, row, multiple, min_gain_pct=0.0):
    """校验首笔利润垫（支持绝对涨幅下限）、综合均价盈利、短期趋势健康、高点回撤/保护线安全边际及盘中双向波动。"""
    state = g.position_states.get(security, {})
    cost = state.get('first_fill_cost', np.nan)
    atr = state.get('entry_atr', np.nan)
    if (
        not state.get('price_basis_ready', False)
        or state.get('actual_stage') not in ('starter', 'confirmed')
        or not np.isfinite(cost)
        or cost <= 0
        or not np.isfinite(atr)
        or atr <= 0
    ):
        return False
    cushion = max(multiple * atr, cost * max(0.0, float(min_gain_pct)))
    threshold = cost + cushion
    tolerance = max(abs(threshold), 1.0) * 1e-10
    close = finite_number(row['last_close'])
    ma20 = finite_number(row['ma20'])
    mom20 = finite_number(row['mom20'])
    current_atr = finite_number(row['atr20'])
    if (
        close is None
        or close <= 0
        or ma20 is None
        or ma20 <= 0
        or mom20 is None
        or current_atr is None
        or current_atr <= 0
    ):
        return False

    snapshot = get_current_data()[security]
    price = quote_price(snapshot)
    if not (
        close >= threshold - tolerance
        and price is not None
        and price >= threshold - tolerance
        and not trade_is_blocked(security, snapshot, True)
    ):
        return False

    avg_cost = finite_number(state.get('actual_avg_cost'))
    if avg_cost is not None and avg_cost > 0 and (close <= avg_cost or price <= avg_cost):
        log.info(
            '加仓综合均价拦截：%s，前收%.3f/现价%.3f未高于综合持仓均价%.3f'
            % (security, close, price, avg_cost)
        )
        return False

    if close <= ma20 or price <= ma20 or mom20 <= 0:
        log.info(
            '加仓趋势健康拦截：%s，前收%.3f/现价%.3f需站上MA20(%.3f)且20日动量%.2f%%需为正'
            % (security, close, price, ma20, mom20 * 100)
        )
        return False

    intraday_change = price / close - 1.0
    if intraday_change > MAX_ADDON_INTRADAY_JUMP:
        log.info(
            '加仓防跳空拦截：%s，现价%.3f较前收%.3f高开/冲高%.2f%%（上限%.0f%%）'
            % (
                security,
                price,
                close,
                intraday_change * 100,
                MAX_ADDON_INTRADAY_JUMP * 100
            )
        )
        return False
    intraday_drop_limit = min(
        MAX_ADDON_INTRADAY_DROP_CAP,
        max(
            MAX_ADDON_INTRADAY_DROP_FLOOR,
            MAX_ADDON_INTRADAY_DROP_ATR * current_atr / close
        )
    )
    if intraday_change < -intraday_drop_limit:
        log.info(
            '加仓防急跌拦截：%s，现价%.3f较前收%.3f下跌%.2f%%（上限%.2f%%，%.1fATR）'
            % (
                security,
                price,
                close,
                -intraday_change * 100,
                intraday_drop_limit * 100,
                MAX_ADDON_INTRADAY_DROP_ATR
            )
        )
        return False

    recorded_high = finite_number(state.get('highest_close'))
    highest_close = (
        max(recorded_high, close)
        if recorded_high is not None and recorded_high > 0
        else close
    )
    close_drawdown = 1.0 - close / highest_close
    price_drawdown = 1.0 - price / highest_close
    high_drawdown_limit = min(
        MAX_ADDON_HIGH_DRAWDOWN_CAP,
        max(
            MAX_ADDON_HIGH_DRAWDOWN_FLOOR,
            MAX_ADDON_HIGH_DRAWDOWN_ATR * current_atr / highest_close
        )
    )
    if (
        close_drawdown > high_drawdown_limit
        or price_drawdown > high_drawdown_limit
    ):
        log.info(
            '加仓防回撤拦截：%s，最高前收=%.3f，前收=%.3f（回撤%.2f%%），现价=%.3f（回撤%.2f%%），上限%.2f%%（%.1fATR）'
            % (
                security,
                highest_close,
                close,
                close_drawdown * 100,
                price,
                price_drawdown * 100,
                high_drawdown_limit * 100,
                MAX_ADDON_HIGH_DRAWDOWN_ATR
            )
        )
        return False

    if state.get('bull_active', False):
        trailing_line, _ = calculate_bull_trailing_line(highest_close, current_atr)
        safe_floor = trailing_line + BULL_ADDON_TRAILING_BUFFER_ATR * current_atr
        if close <= safe_floor or price <= safe_floor:
            log.info(
                '加仓贴近保护线拦截：%s，前收=%.3f，现价=%.3f，移动保护线=%.3f（安全线=%.3f，缓冲%.1fATR）'
                % (
                    security,
                    close,
                    price,
                    trailing_line,
                    safe_floor,
                    BULL_ADDON_TRAILING_BUFFER_ATR
                )
            )
            return False

    return True


def entry_chase_filter_passed(security, row, current_data):
    """拦截短期暴涨末端与跨境盘中高溢价脉冲，仅对新开试仓生效。"""
    last_close = float(row['last_close'])
    ma20 = float(row['ma20'])
    if ma20 <= 0 or last_close <= 0:
        return False

    ma20_bias = last_close / ma20 - 1.0
    if ma20_bias > MAX_ENTRY_MA20_BIAS:
        log.info(
            '防追高拦截：%s，前收偏离MA20达%.2f%%（上限%.0f%%）'
            % (security, ma20_bias * 100, MAX_ENTRY_MA20_BIAS * 100)
        )
        return False

    snapshot = current_data[security]
    price = quote_price(snapshot)
    if price is None or trade_is_blocked(security, snapshot, True):
        return False

    intraday_jump = price / last_close - 1.0
    if intraday_jump > MAX_ENTRY_INTRADAY_JUMP:
        log.info(
            '防跳空拦截：%s，现价%.3f较前收%.3f高开/冲高%.2f%%（上限%.0f%%）'
            % (
                security,
                price,
                last_close,
                intraday_jump * 100,
                MAX_ENTRY_INTRADAY_JUMP * 100
            )
        )
        return False
    return True


def update_rank_streaks(scored, trade_index=None):
    """按最小冷却间隔节流更新持仓连续处于前五名的次数，掉出前五立即清零。"""
    rank_map = {}
    if scored is not None and not scored.empty:
        rank_map = dict(zip(scored['code'], scored['rank']))

    for security, state in g.position_states.items():
        rank_value = rank_map.get(security)
        if rank_value is not None and rank_value <= CONFIRM_RANK_LIMIT:
            last_idx = state.get('last_streak_trade_index')
            if (
                last_idx is None
                or trade_index is None
                or (trade_index - last_idx) >= MIN_STREAK_GAP_DAYS
            ):
                state['rank_streak'] = state.get('rank_streak', 0) + 1
                state['last_streak_trade_index'] = trade_index
        else:
            state['rank_streak'] = 0
            state['last_streak_trade_index'] = None


def register_starter_position(security, row, trade_index):
    """只登记试仓目标；实际成本和实际阶段等待平台正仓确认。"""
    entry_close = float(row['last_close'])
    g.position_states[security] = {
        'stage': 'starter',
        'boosted': False,
        'actual_stage': None,
        'actual_boosted': False,
        'entry_trade_index': trade_index,
        'entry_signal_close': entry_close,
        'first_fill_cost': np.nan,
        'actual_avg_cost': np.nan,
        'entry_atr': float(row['atr20']),
        'highest_close': entry_close,
        'rank_streak': 1,
        'last_streak_trade_index': trade_index,
        'bull_active': False,
        'price_anchor_date': g.stage_signal_date,
        'price_basis_date': g.stage_current_date,
        'price_basis_ready': True,
    }


def starter_can_confirm(security, row):
    """排名保持领先且获得确认利润垫；沪深300 OFF 状态禁止对境内风险资产确认加仓。"""
    state = g.position_states.get(security)
    if not (
        state is not None
        and state.get('actual_stage') == 'starter'
        and state.get('stage') == 'starter'
        and state.get('rank_streak', 0) >= 2
        and int(row['rank']) <= CONFIRM_RANK_LIMIT
    ):
        return False
    is_domestic = bool(g.definition_map.get(security, {}).get('domestic_risk', True))
    if g.market_state == 'OFF' and is_domestic:
        log.info('OFF状态禁止境内加仓：%s，维持试仓不确认' % security)
        return False
    return stage_profit_cushion_met(security, row, CONFIRM_ATR_MULTIPLE)


def confirm_starter_position(security, row):
    """确认信号提高目标阶段至confirmed，实际仓位由成交结果核对登记。"""
    state = g.position_states[security]
    state['stage'] = 'confirmed'
    state['highest_close'] = max(float(state['highest_close']), float(row['last_close']))
    log.info(
        '%s确认信号%s：首笔成本=%.3f，前收=%.3f，目标完整槽位，当前实际阶段=%s'
        % (
            STRATEGY_VERSION,
            security,
            state['first_fill_cost'],
            row['last_close'],
            state['actual_stage']
        )
    )


def update_selected_position_stages(context, selected, scored, trade_index):
    """新标的先登记试仓，已有试仓达到利润垫才提高目标。"""
    if scored is None or scored.empty:
        return
    metrics = scored.set_index('code')
    for security in selected:
        if security not in metrics.index:
            continue
        row = metrics.loc[security]
        state = g.position_states.get(security)
        if state is None:
            position = get_position_or_none(context, security)
            if position is not None and position.total_amount > 0:
                synchronize_position_states(context)
            else:
                register_starter_position(security, row, trade_index)
                log.info(
                    '%s新试仓信号%s：排名=%d，ATR20=%.3f，等待实际成交'
                    % (STRATEGY_VERSION, security, int(row['rank']), float(row['atr20']))
                )
        elif starter_can_confirm(security, row):
            confirm_starter_position(security, row)


def get_efficiency_threshold(scored):
    """候选数充足时取截面中位数；小样本（如OFF期）改用绝对方向效率下限，避免中位数失真。"""
    if scored is None or scored.empty or len(scored) < EFFICIENCY_MEDIAN_MIN_POOL:
        return MIN_ABSOLUTE_EFFICIENCY, '小样本绝对门槛'
    return float(scored['efficiency60'].median()), '候选池中位数'


def is_ignition_candidate(row, efficiency_threshold):
    """5日点火扫描：维持严格的前三名 + 60日收盘突破 + 方向效率达标。"""
    return (
        int(row['rank']) <= IGNITION_RANK_LIMIT
        and float(row['last_close']) >= float(row['prior_high60'])
        and float(row['efficiency60']) >= efficiency_threshold
    )


def is_formal_rebalance_candidate(
    row,
    efficiency_threshold=None,
    threshold_source='候选池中位数'
):
    """20日正式调仓/状态切换：前五名、R²达标、贴近60日高点，且方向效率达标并脱离ATR黏合区。"""
    last_close = float(row['last_close'])
    ma20 = float(row['ma20'])
    atr20 = float(row['atr20'])
    if ma20 <= 0 or last_close <= 0 or not np.isfinite(atr20) or atr20 <= 0:
        return False

    base_ok = (
        int(row['rank']) <= FORMAL_ENTRY_RANK_LIMIT
        and float(row['trend_quality']) >= FORMAL_MIN_TREND_QUALITY
        and last_close >= (
            float(row['prior_high60']) * (1.0 - FORMAL_HIGH_DRAWDOWN_TOLERANCE)
        )
    )
    if not base_ok:
        return False

    ma20_bias = last_close / ma20 - 1.0
    min_ma20_bias = max(
        FORMAL_MIN_ENTRY_MA20_BIAS_FLOOR,
        FORMAL_MIN_ENTRY_ATR_BIAS * atr20 / ma20
    )
    if ma20_bias < min_ma20_bias:
        log.info(
            '正式调仓试仓过滤：%s，前收仅高出MA20 %.2f%%（低于%.2f%%黏合区门槛，%.2fATR）'
            % (
                row['code'],
                ma20_bias * 100,
                min_ma20_bias * 100,
                FORMAL_MIN_ENTRY_ATR_BIAS
            )
        )
        return False

    if (
        FORMAL_REQUIRE_EFFICIENCY_MEDIAN
        and efficiency_threshold is not None
        and np.isfinite(efficiency_threshold)
    ):
        eff = float(row['efficiency60'])
        if not np.isfinite(eff) or eff < efficiency_threshold:
            log.info(
                '正式调仓试仓过滤：%s，60日方向效率%.3f低于%s%.3f'
                % (row['code'], eff, threshold_source, efficiency_threshold)
            )
            return False

    return True


def confirmed_can_boost(security, row):
    """强制要求实际阶段已为confirmed；沪深300 OFF 状态禁止对境内风险资产增强加仓。"""
    state = g.position_states.get(security)
    if not (
        state is not None
        and state.get('actual_stage') == 'confirmed'
        and state.get('stage') == 'confirmed'
        and not state.get('actual_boosted', False)
        and not state.get('boosted', False)
        and int(row['rank']) <= BOOST_RANK_LIMIT
    ):
        return False
    is_domestic = bool(g.definition_map.get(security, {}).get('domestic_risk', True))
    if g.market_state == 'OFF' and is_domestic:
        log.info('OFF状态禁止境内加仓：%s，维持确认仓不增强' % security)
        return False
    return stage_profit_cushion_met(
        security,
        row,
        BOOST_ACTIVATION_ATR_MULTIPLE,
        min_gain_pct=BOOST_MIN_GAIN_PCT
    )


def activate_best_boost(securities, scored):
    """每次扫描最多把一个最强已确认仓位提升为增强仓，并返回本次增强名单。"""
    if scored is None or scored.empty:
        return []

    existing_count = 0
    for security in securities:
        state = g.position_states.get(security, {})
        if state.get('boosted', False) or state.get('actual_boosted', False):
            existing_count += 1
    if existing_count >= MAX_BOOSTED_HOLDINGS:
        return []

    metrics = scored.set_index('code')
    eligible = []
    for security in securities:
        if security not in metrics.index:
            continue
        row = metrics.loc[security]
        if confirmed_can_boost(security, row):
            eligible.append((int(row['rank']), security))
    if not eligible:
        return []

    eligible.sort(key=lambda item: (item[0], item[1]))
    _, security = eligible[0]
    row = metrics.loc[security]
    state = g.position_states[security]
    state['boosted'] = True
    log.info(
        '%s增强信号%s：排名=%d，首笔成本=%.3f，当前前收=%.3f，'
        '已满足max(%.1fATR,%.0f%%)利润垫，目标再增加一个15%%仓位单元'
        % (
            STRATEGY_VERSION,
            security,
            int(row['rank']),
            float(state['first_fill_cost']),
            float(row['last_close']),
            BOOST_ACTIVATION_ATR_MULTIPLE,
            BOOST_MIN_GAIN_PCT * 100
        )
    )
    return [security]


def get_volatility_scale(row):
    """波动率缩放系数：仅降风险，不使用杠杆。"""
    volatility = float(row['vol60'])
    scale = min(1.0, TARGET_ASSET_VOLATILITY / max(volatility, 1e-6))
    return max(MIN_VOLATILITY_SCALE, scale)


def get_full_slot_weight(row):
    """计算30%确认仓目标权重。"""
    return RISK_SLOT_WEIGHT * get_volatility_scale(row)


def get_boosted_slot_weight(row):
    """计算45%增强仓目标权重。"""
    return BOOSTED_SLOT_WEIGHT * get_volatility_scale(row)


def finalize_target_weights(risk_target):
    """先约束单宏观大类总权重上限，再限制总风险敞口在98%以内，空余权重归集防御底仓。"""
    target = {}
    for security, weight in risk_target.items():
        if security in DEFENSIVE_ASSETS:
            continue
        clean_weight = max(0.0, float(weight))
        if clean_weight <= 0:
            continue
        target[security] = clean_weight

    group_members = {}
    for security in target:
        group = g.definition_map.get(security, {}).get('macro_group')
        if group:
            group_members.setdefault(group, []).append(security)
    for group, members in group_members.items():
        group_weight = math.fsum(target[s] for s in members)
        if group_weight > MAX_MACRO_GROUP_WEIGHT + 1e-6:
            group_scale = MAX_MACRO_GROUP_WEIGHT / group_weight
            for security in members:
                target[security] *= group_scale
            log.info(
                '宏观大类权重压缩：%s合计权重%.2f%%超过上限%.0f%%，按比例压缩成员=%s'
                % (group, group_weight * 100, MAX_MACRO_GROUP_WEIGHT * 100, members)
            )

    risk_weight = math.fsum(target.values())
    if risk_weight > MAX_TOTAL_EXPOSURE:
        exposure_scale = MAX_TOTAL_EXPOSURE / risk_weight
        for security in list(target.keys()):
            target[security] *= exposure_scale
        risk_weight = MAX_TOTAL_EXPOSURE

    safe_weight = max(0.0, MAX_TOTAL_EXPOSURE - risk_weight)
    if safe_weight > 0:
        target[active_safe_asset()] = safe_weight
    return target


def run_ignition_scan(context, trade_index, scored, returns_map, excluded):
    """在非正式调仓的5日扫描点确认试仓、增强已确认仓，并向空闲槽位加入新点火ETF。"""
    excluded = excluded or set()
    if remaining_exit_positions(context, excluded):
        return
    if scored is None or scored.empty:
        log.info('%s点火扫描：市场状态=%s，无合格候选' % (STRATEGY_VERSION, g.market_state))
        rebalance_defensive_layer(context, '点火扫描无候选：防御底仓维护')
        return

    metrics = scored.set_index('code')
    current_holdings = [
        security for security in risk_holdings(context)
        if security not in excluded
    ]
    confirmed_now = []

    for security in current_holdings:
        if security not in metrics.index:
            continue
        row = metrics.loc[security]
        if starter_can_confirm(security, row):
            confirm_starter_position(security, row)
            confirmed_now.append(security)

    # 因 confirmed_can_boost 校验 actual_stage == 'confirmed'，本轮刚确认的标的不会同日增强。
    boosted_now = activate_best_boost(current_holdings, scored)

    selected_for_correlation = list(current_holdings)
    selected_drivers = {
        g.definition_map[security]['driver']
        for security in current_holdings
        if security in g.definition_map
    }
    selected_macro_groups = {}
    for security in current_holdings:
        if security in g.definition_map:
            group = g.definition_map[security]['macro_group']
            selected_macro_groups[group] = selected_macro_groups.get(group, 0) + 1
    available_slots = max(0, MAX_RISK_HOLDINGS - len(current_holdings))
    efficiency_threshold, _ = get_efficiency_threshold(scored)
    current_data = get_current_data()
    additions = []

    if available_slots > 0:
        for _, row in scored.iterrows():
            security = row['code']
            if security in selected_for_correlation or security in excluded:
                continue
            if g.market_state == 'OFF' and bool(row['domestic_risk']):
                log.info('新增准入拒绝：%s，沪深300 OFF且为境内风险资产' % security)
                continue
            if not is_ignition_candidate(row, efficiency_threshold):
                continue
            definition = g.definition_map[security]
            driver = definition['driver']
            if driver in selected_drivers:
                continue
            macro_group = definition['macro_group']
            if selected_macro_groups.get(macro_group, 0) >= MAX_MACRO_GROUP_HOLDINGS:
                log.info(
                    '宏观大类准入拒绝：%s，%s已达槽位上限%d'
                    % (security, macro_group, MAX_MACRO_GROUP_HOLDINGS)
                )
                continue
            if not entry_chase_filter_passed(security, row, current_data):
                continue
            if not correlation_is_acceptable(
                security,
                selected_for_correlation,
                returns_map
            ):
                continue
            register_starter_position(security, row, trade_index)
            additions.append(security)
            selected_for_correlation.append(security)
            selected_drivers.add(driver)
            selected_macro_groups[macro_group] = (
                selected_macro_groups.get(macro_group, 0) + 1
            )
            if len(additions) >= available_slots:
                break

    if not confirmed_now and not boosted_now and not additions:
        log.info(
            '%s点火扫描：市场状态=%s，持仓=%s，无新增点火、确认或增强'
            % (STRATEGY_VERSION, g.market_state, current_holdings)
        )
        rebalance_defensive_layer(context, '点火扫描无调仓：防御底仓维护')
        return

    target_weights = build_ignition_target_weights(
        context=context,
        scored=scored,
        additions=additions,
        confirmed_now=confirmed_now,
        boosted_now=boosted_now
    )
    before = snapshot_position_stages(context)
    execute_target_portfolio(
        context,
        target_weights,
        '%s局部牛市扫描：确认=%s，增强=%s，点火=%s'
        % (STRATEGY_VERSION, confirmed_now, boosted_now, additions)
    )

    finalize_position_stages(context, before, target_weights)
    detail = []
    for security in additions:
        row = metrics.loc[security]
        detail.append(
            '%s(rank=%d, close=%.3f, high60=%.3f, ER=%.3f)'
            % (
                security,
                int(row['rank']),
                float(row['last_close']),
                float(row['prior_high60']),
                float(row['efficiency60'])
            )
        )
    log.info(
        '%s点火扫描完成：确认=%s，增强=%s，新增=%s，目标权重=%s，点火详情=%s'
        % (
            STRATEGY_VERSION,
            confirmed_now,
            boosted_now,
            additions,
            {
                security: round(weight, 4)
                for security, weight in target_weights.items()
            },
            detail
        )
    )


def build_ignition_target_weights(
    context,
    scored,
    additions,
    confirmed_now,
    boosted_now
):
    """构造周度目标：确认/增强仓位只增不减（受总仓位上限约束），未升级旧仓不动。"""
    metrics = scored.set_index('code')
    total_value = context.portfolio.total_value
    target = {}

    for security in risk_holdings(context):
        position = context.portfolio.positions[security]
        current_weight = (
            float(position.value) / total_value if total_value > 0 else 0.0
        )
        if security in metrics.index:
            if security in boosted_now:
                current_weight = max(
                    current_weight,
                    get_boosted_slot_weight(metrics.loc[security])
                )
            elif security in confirmed_now:
                current_weight = max(
                    current_weight,
                    get_full_slot_weight(metrics.loc[security])
                )
        target[security] = current_weight

    for security in additions:
        if security not in metrics.index:
            continue
        full_weight = get_full_slot_weight(metrics.loc[security])
        target[security] = full_weight * STARTER_WEIGHT_RATIO

    return finalize_target_weights(target)


def select_with_buffer_and_correlation(
    context,
    scored,
    returns_map,
    trade_index,
    excluded=None,
    switched_to_on=False
):
    """保护强势存量仓位，空余槽位按正式调仓强趋势标准与防追高规则择优补位。"""
    if scored is None or scored.empty:
        return []

    excluded = excluded or set()
    rank_map = dict(zip(scored['code'], scored['rank']))
    group_rank_map = dict(zip(scored['code'], scored['group_rank']))
    metrics = scored.set_index('code')
    current_holdings = risk_holdings(context)

    buffered_holdings = []
    for security in current_holdings:
        if security in excluded or security not in rank_map:
            continue
        is_domestic = bool(g.definition_map.get(security, {}).get('domestic_risk', True))
        state = g.position_states.get(security, {})
        entry_idx = state.get('entry_trade_index')
        within_min_hold = (
            entry_idx is not None
            and trade_index is not None
            and (trade_index - entry_idx) < MIN_HOLD_TRADING_DAYS
        )
        keep_by_rank = rank_map[security] <= HOLD_RANK_BUFFER
        keep_by_non_domestic = (
            (not is_domestic)
            and group_rank_map.get(security, 999) <= NON_DOMESTIC_HOLD_RANK_BUFFER
        )
        keep_by_bull_active = bool(state.get('bull_active', False))
        # OFF→ON 池子瞬间扩容时保留既有持仓；已启动局部牛市保护的仓位交由移动止盈与MA60管理退出。
        if (
            keep_by_rank
            or keep_by_non_domestic
            or within_min_hold
            or switched_to_on
            or keep_by_bull_active
        ):
            buffered_holdings.append(security)

    buffered_holdings.sort(key=lambda security: rank_map[security])

    efficiency_threshold, threshold_source = get_efficiency_threshold(scored)
    current_holdings_set = set(current_holdings)
    strong_slot_candidates = [
        row['code']
        for _, row in scored.iterrows()
        if row['code'] not in current_holdings_set
        and is_formal_rebalance_candidate(row, efficiency_threshold, threshold_source)
    ]

    candidates = buffered_holdings + strong_slot_candidates
    current_data = get_current_data()
    selected = []
    selected_drivers = set()
    selected_macro_groups = {}
    for security in candidates:
        if security in selected or security in excluded:
            continue
        definition = g.definition_map[security]
        driver = definition['driver']
        macro_group = definition['macro_group']
        is_new_entry = security not in current_holdings_set
        if driver in selected_drivers:
            continue
        if is_new_entry:
            if selected_macro_groups.get(macro_group, 0) >= MAX_MACRO_GROUP_HOLDINGS:
                log.info(
                    '宏观大类准入拒绝：%s，%s已达槽位上限%d'
                    % (security, macro_group, MAX_MACRO_GROUP_HOLDINGS)
                )
                continue
            if g.market_state == 'OFF' and definition['domestic_risk']:
                log.info('新增准入拒绝：%s，沪深300 OFF且为境内风险资产' % security)
                continue
            if not entry_chase_filter_passed(
                security, metrics.loc[security], current_data
            ):
                continue
            if not correlation_is_acceptable(
                security,
                selected,
                returns_map,
                preserve_on_missing=False
            ):
                continue
        selected.append(security)
        selected_drivers.add(driver)
        selected_macro_groups[macro_group] = (
            selected_macro_groups.get(macro_group, 0) + 1
        )
        if len(selected) >= MAX_RISK_HOLDINGS:
            break

    if len(selected) < MAX_RISK_HOLDINGS:
        log.info(
            '%s弱趋势不补槽位：原持仓缓冲=%s，强趋势候选=%s，'
            '最终选择=%s，空余槽位=%d'
            % (
                STRATEGY_VERSION,
                buffered_holdings,
                strong_slot_candidates,
                selected,
                MAX_RISK_HOLDINGS - len(selected)
            )
        )
    return selected


def calculate_calendar_daily_returns(security_rows, trading_dates):
    """只计算相邻市场交易日收益，缺失或停牌期间的累计变化不当作日收益。"""
    if security_rows.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    rows = security_rows.copy()
    rows['time'] = pd.to_datetime(rows['time'], errors='coerce').dt.normalize()
    rows = rows.dropna(subset=['time']).sort_values('time').drop_duplicates('time', keep='last')
    rows = rows.set_index('time').reindex(trading_dates)
    close = pd.to_numeric(rows['close'], errors='coerce')
    paused = pd.to_numeric(rows['paused'], errors='coerce')
    close = close.where(np.isfinite(close) & (close > 0) & paused.eq(0))
    returns = close / close.shift(1) - 1.0
    return returns.where(np.isfinite(returns)).tail(60).dropna()


def correlation_is_acceptable(candidate, selected, returns_map, preserve_on_missing=False):
    """新增资产缺少40个有效共同日则拒绝；存量不因相关数据缺失清掉。"""
    candidate_returns = returns_map.get(candidate)
    if candidate_returns is not None:
        candidate_returns = candidate_returns.replace([np.inf, -np.inf], np.nan).dropna()
    if candidate_returns is None or len(candidate_returns) < 40:
        log.info(
            '相关性准入：%s，近60日有效日收益不足40，%s'
            % (candidate, '保留已有仓' if preserve_on_missing else '拒绝新增')
        )
        return bool(preserve_on_missing)
    for held in selected:
        held_returns = returns_map.get(held)
        if held_returns is None:
            aligned = pd.DataFrame()
        else:
            aligned = pd.concat(
                [candidate_returns.rename('candidate'), held_returns.rename('held')],
                axis=1,
                join='inner'
            ).replace([np.inf, -np.inf], np.nan).dropna()
        if len(aligned) < 40:
            log.info(
                '相关性准入：%s/%s，共同有效日=%d不足40，%s'
                % (
                    candidate,
                    held,
                    len(aligned),
                    '保留已有仓' if preserve_on_missing else '拒绝新增'
                )
            )
            if preserve_on_missing:
                continue
            return False
        correlation = (
            aligned['candidate'].corr(aligned['held'])
            if aligned['candidate'].nunique() > 1 and aligned['held'].nunique() > 1
            else np.nan
        )
        if not np.isfinite(correlation):
            log.info(
                '相关性准入：%s/%s，共同有效日=%d，相关系数不可计算，%s'
                % (
                    candidate,
                    held,
                    len(aligned),
                    '保留已有仓' if preserve_on_missing else '拒绝新增'
                )
            )
            if preserve_on_missing:
                continue
            return False
        accepted = correlation < MAX_PAIR_CORRELATION
        log.info(
            '相关性准入：%s/%s，共同有效日=%d，相关系数=%.6f，%s'
            % (
                candidate,
                held,
                len(aligned),
                correlation,
                '通过' if accepted else '拒绝'
            )
        )
        if not accepted:
            return False
    return True


def build_target_weights(selected, scored, use_position_stages=False, context=None):
    """按波动率和试仓阶段分配风险槽位，全部空余权重进入当前生效防御底仓。"""
    target = {}
    if scored is None or scored.empty:
        return {active_safe_asset(): MAX_TOTAL_EXPOSURE}

    metrics = scored.set_index('code')
    for security in selected:
        if security not in metrics.index:
            continue
        weight = get_full_slot_weight(metrics.loc[security])
        if use_position_stages:
            state = g.position_states.get(security, {})
            if state.get('stage') == 'starter':
                weight *= STARTER_WEIGHT_RATIO
            elif state.get('boosted', False):
                weight = get_boosted_slot_weight(metrics.loc[security])
            if context is not None:
                position = get_position_or_none(context, security)
                current_weight = (
                    float(position.value) / context.portfolio.total_value
                    if position is not None and context.portfolio.total_value > 0
                    else 0.0
                )
                upgrading = (
                    (state.get('stage') == 'confirmed' and state.get('actual_stage') == 'starter')
                    or (state.get('boosted', False) and not state.get('actual_boosted', False))
                )
                is_domestic = bool(
                    g.definition_map.get(security, {}).get('domestic_risk', True)
                )
                if (
                    g.market_state == 'OFF'
                    and is_domestic
                    and position is not None
                    and weight > current_weight
                ):
                    weight = current_weight
                    log.info('OFF状态禁止境内补仓：%s，维持当前权重' % security)
                elif upgrading:
                    weight = max(weight, current_weight)
                elif (
                    state.get('actual_stage') == 'starter'
                    and position is not None
                    and position.total_amount > 0
                ):
                    if weight > current_weight:
                        weight = current_weight
                        log.info('%s处于试仓阶段且未获确认，本轮不补仓，维持当前权重' % security)
                elif (
                    state.get('actual_stage') == 'confirmed'
                    and state.get('actual_boosted', False) == state.get('boosted', False)
                ):
                    if position is not None and weight * context.portfolio.total_value > position.value:
                        is_boosted = bool(state.get('boosted'))
                        multiple = (
                            BOOST_ACTIVATION_ATR_MULTIPLE
                            if is_boosted
                            else CONFIRM_ATR_MULTIPLE
                        )
                        min_gain_pct = BOOST_MIN_GAIN_PCT if is_boosted else 0.0
                        if not stage_profit_cushion_met(
                            security,
                            metrics.loc[security],
                            multiple,
                            min_gain_pct=min_gain_pct
                        ):
                            weight = current_weight
                            log.info('%s本轮不补仓，未满足加仓利润垫与趋势回撤守卫' % security)
        target[security] = weight

    return finalize_target_weights(target)


# ========================= 单标的与组合风控 =========================

def check_position_risk(context, trigger_time, allow_trend_exit):
    """检查硬止损，并让普通试仓与已确认局部牛市采用不同趋势退出。"""
    exited = set()
    holdings = risk_holdings(context)
    if not holdings:
        return exited

    current_data = get_current_data()
    for security in holdings:
        snapshot = current_data[security]
        state = g.position_states.get(security, {})
        if state.get('exit_reason') and (allow_trend_exit or state.get('morning_retry')):
            exited.add(security)
            reduce_to_amount(context, security, 0, snapshot, state['exit_reason'])
            continue
        if quote_price(snapshot) is None or snapshot.paused:
            continue

        position = context.portfolio.positions[security]
        current_price = snapshot.last_price
        cost_return = (
            current_price / position.avg_cost - 1.0
            if position.avg_cost > 0 else 0.0
        )
        hard_stop = cost_return <= -POSITION_HARD_STOP

        trend_break = False
        trend_reason = None
        if allow_trend_exit:
            try:
                history = get_price(
                    security,
                    count=70,
                    end_date=context.previous_date,
                    frequency='1d',
                    fields=['close', 'high', 'low'],
                    fq='pre'
                )
            except Exception as error:
                log.warn('%s趋势行情不可用，仍执行成本止损：%s' % (security, error))
                history = None
            if history is not None and len(history) >= 61:
                valid = history['close'].notnull() & (history['close'] > 0)
                history = history.loc[valid]
                close = history['close'].astype(float)
                high = history['high'].astype(float).fillna(close)
                low = history['low'].astype(float).fillna(close)
                if len(close) >= 61:
                    last_close = close.iloc[-1]
                    ma20 = close.tail(20).mean()
                    ma60 = close.tail(60).mean()
                    mom10 = last_close / close.iloc[-11] - 1.0
                    mom20 = last_close / close.iloc[-21] - 1.0
                    atr20 = calculate_atr(high, low, close, 20)
                    ordinary_break = (
                        last_close < ma20 * (1.0 - POSITION_MA20_BUFFER)
                        and mom10 < 0
                    )

                    state = g.position_states.get(security)
                    if state is not None and state.get('price_basis_ready', False):
                        previous_high = state.get('highest_close', last_close)
                        if pd.isnull(previous_high):
                            previous_high = last_close
                        state['highest_close'] = max(
                            float(previous_high),
                            float(last_close)
                        )

                    bull_active = False
                    if (
                        state is not None
                        and state.get('actual_stage') == 'confirmed'
                        and state.get('price_basis_ready', False)
                    ):
                        if state.get('bull_active', False):
                            bull_active = True
                        else:
                            entry_close = state.get('first_fill_cost', np.nan)
                            avg_cost = (
                                float(position.avg_cost)
                                if position.avg_cost > 0 else np.nan
                            )
                            cost_basis = (
                                max(avg_cost, float(entry_close))
                                if pd.notnull(avg_cost) and pd.notnull(entry_close)
                                else (avg_cost if pd.notnull(avg_cost) else entry_close)
                            )
                            entry_atr = state.get('entry_atr', np.nan)
                            highest_close = state.get('highest_close', last_close)
                            if (
                                pd.notnull(cost_basis)
                                and cost_basis > 0
                                and pd.notnull(entry_atr)
                                and entry_atr > 0
                                and highest_close >= (
                                    cost_basis
                                    + BULL_ACTIVATION_ATR_MULTIPLE * entry_atr
                                )
                            ):
                                bull_active = True
                                state['bull_active'] = True
                                log.info(
                                    '%s局部牛市保护启动%s：综合成本=%.3f（首笔=%.3f），'
                                    '最高前收=%.3f，入场ATR=%.3f'
                                    % (
                                        STRATEGY_VERSION,
                                        security,
                                        float(cost_basis),
                                        float(entry_close) if pd.notnull(entry_close) else float(cost_basis),
                                        float(highest_close),
                                        float(entry_atr)
                                    )
                                )

                    if bull_active and pd.notnull(atr20) and atr20 > 0:
                        highest_close = float(state['highest_close'])
                        trailing_line, _ = calculate_bull_trailing_line(
                            highest_close, atr20
                        )
                        deep_trailing_line = (
                            trailing_line - BULL_DEEP_TRAILING_EXTRA_ATR * atr20
                        )
                        trailing_deep_break = last_close < deep_trailing_line
                        trailing_momentum_break = (
                            last_close < trailing_line and mom10 < 0
                        )
                        trailing_break = (
                            trailing_deep_break or trailing_momentum_break
                        )
                        structural_break = (
                            last_close < ma60 * (1.0 - POSITION_MA20_BUFFER)
                            and mom20 < 0
                        )
                        trend_break = trailing_break or structural_break
                        if trailing_deep_break:
                            trend_reason = (
                                '确认牛市深度击穿移动保护线（低出%.1fATR），'
                                '最高=%.3f，保护线=%.3f，深度线=%.3f'
                                % (
                                    BULL_DEEP_TRAILING_EXTRA_ATR,
                                    highest_close,
                                    trailing_line,
                                    deep_trailing_line
                                )
                            )
                        elif trailing_momentum_break:
                            trend_reason = (
                                '确认牛市跌破移动保护线（max(%.1fATR,%.0f%%)且10日动量为负），'
                                '最高=%.3f，保护线=%.3f'
                                % (
                                    BULL_TRAILING_ATR_MULTIPLE,
                                    BULL_TRAILING_MIN_PCT * 100,
                                    highest_close,
                                    trailing_line
                                )
                            )
                        elif structural_break:
                            trend_reason = '确认牛市跌破MA60缓冲且20日动量为负'
                    else:
                        trend_break = ordinary_break
                        if ordinary_break:
                            trend_reason = '前收盘跌破MA20缓冲且10日动量为负'

        if not (hard_stop or trend_break):
            continue

        exited.add(security)
        reason = (
            '成本收益%.2f%%达到硬止损' % (cost_return * 100)
            if hard_stop else trend_reason
        )
        state = g.position_states[security]
        state['stage'] = 'exiting'
        state['exit_reason'] = reason
        state['morning_retry'] = hard_stop
        log.warn(
            '%s %s触发退出：%s，当前价=%.3f'
            % (trigger_time, security, reason, current_price)
        )
        reduce_to_amount(context, security, 0, snapshot, reason)
    return exited


def check_portfolio_drawdown_stop(context, trade_index):
    """检查14:35组合净值高水位回撤，触发后转入货币ETF并设置冷静期。"""
    nav = context.portfolio.total_value
    holdings = risk_holdings(context)

    if not holdings:
        g.portfolio_high = nav
        return False

    g.portfolio_high = max(g.portfolio_high, nav)
    if g.portfolio_high <= 0:
        return False

    drawdown = nav / g.portfolio_high - 1.0
    if drawdown > -PORTFOLIO_DRAWDOWN_STOP:
        return False

    peak = g.portfolio_high
    g.portfolio_lock_until = trade_index + PORTFOLIO_STOP_COOLDOWN
    g.portfolio_high = nav
    for security in holdings:
        state = g.position_states[security]
        state['stage'] = 'exiting'
        state['exit_reason'] = '组合回撤退出'
        state['morning_retry'] = False
    g.initial_rebalance_pending = False
    g.exited_today.update(holdings)
    log.warn(
        '组合止损：14:35高点=%.2f，当前净值=%.2f，回撤=%.2f%%，目标货币ETF，冷静%d个交易日'
        % (peak, nav, -drawdown * 100, PORTFOLIO_STOP_COOLDOWN)
    )
    execute_target_portfolio(
        context,
        {SAFE_ASSET: MAX_TOTAL_EXPOSURE},
        '组合回撤硬止损'
    )
    return True


# ========================= 委托执行 =========================

def execute_target_portfolio(context, target_weights, reason):
    """以实际持仓、可用资金和整手执行，防御底仓（货币/十年国债ETF）承接剩余资金。"""
    data = get_current_data()
    nav = float(context.portfolio.total_value)
    if nav <= 0:
        return
    weights = {
        s: max(0.0, float(w))
        for s, w in target_weights.items()
        if np.isfinite(w) and w > 0
    }
    weight_sum = math.fsum(weights.values())
    if weight_sum > MAX_TOTAL_EXPOSURE:
        weights = {
            s: w * MAX_TOTAL_EXPOSURE / weight_sum
            for s, w in weights.items()
        }

    pending_before = pending_order_securities()
    if pending_before:
        log.warn('存在未完成委托，暂停风险新增，继续独立必要减仓，原因=%s' % reason)

    reserve = nav * (1.0 - MAX_TOTAL_EXPOSURE)
    codes = sorted(
        (set(risk_holdings(context)) | set(weights)) - set(DEFENSIVE_ASSETS)
    )
    targets = {}
    blocked = False
    for security in codes:
        snap = data[security]
        price = quote_price(snap)
        current = held_amount(context, security)
        if price is None:
            if current > 0:
                blocked = True
            trade_is_blocked(security, snap, False)
            continue
        target = target_share_count(current, nav * weights.get(security, 0.0), price)
        targets[security] = target
        reduction = current - target
        if reduction <= 0:
            continue
        if target > 0 and reduction * price < max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE):
            targets[security] = current
            continue
        if not reduce_to_amount(context, security, target, snap, reason):
            blocked = True

    if blocked:
        return

    pending_now = pending_order_securities()
    buys = []
    if not pending_before and not pending_now:
        for security in sorted(targets):
            current = held_amount(context, security)
            quantity = round_down_lots(max(0, targets[security] - current))
            price = quote_price(data[security])
            if quantity <= 0 or price is None:
                continue
            if quantity * price < max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE):
                continue
            if not trade_is_blocked(security, data[security], True):
                buys.append((security, quantity))

    target_safe = active_safe_asset()
    for sec in DEFENSIVE_ASSETS:
        if weights.get(sec, 0.0) > 0:
            target_safe = sec
            break

    # 优先清仓非目标防御资产（例如 511880 <-> 511260 底仓切换或组合止损回撤至纯货基）。
    for sec in DEFENSIVE_ASSETS:
        if sec == target_safe:
            continue
        if held_amount(context, sec) > 0:
            snap = data[sec]
            if quote_price(snap) is not None:
                reduce_to_amount(context, sec, 0, snap, reason + '：防御底仓切换')

    target_safe_sold = False
    if not buys:
        snap = data[target_safe]
        price = quote_price(snap)
        current = held_amount(context, target_safe)
        if price is not None:
            target = round_down_lots(nav * weights.get(target_safe, 0.0) / price)
            quantity = (
                current if target == 0
                else round_down_lots(max(0, current - target))
            )
            if quantity > 0 and (
                target == 0
                or quantity * price >= max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE)
            ):
                target_safe_sold = True
                reduce_to_amount(
                    context,
                    target_safe,
                    0 if target == 0 else current - quantity,
                    snap,
                    reason + '：防御仓位调整'
                )

    required = math.fsum(estimated_buy_cost(q, quote_price(data[s])) for s, q in buys)
    shortage = required + reserve - float(context.portfolio.available_cash)
    if buys and shortage > 0.01 and target_safe not in pending_order_securities():
        snap = data[target_safe]
        price = quote_price(snap)
        if price is not None and not trade_is_blocked(target_safe, snap, False):
            sell_price = price * (1.0 - SLIPPAGE_RATE / 2.0)
            raw = max(
                (shortage + MIN_COMMISSION) / sell_price,
                shortage / (sell_price * (1.0 - COMMISSION_RATE))
            )
            needed = int(np.ceil(raw / ETF_LOT_SIZE)) * ETF_LOT_SIZE
            quantity = min(needed, round_down_lots(sellable_amount(context, target_safe)))
            if quantity > 0:
                before = held_amount(context, target_safe)
                submit_share_order(
                    context, target_safe, -quantity, before - quantity, reason + '：释放现金'
                )
                target_safe_sold = True

    if pending_order_securities():
        return

    for security, requested in buys:
        price = quote_price(data[security])
        cash = max(0.0, float(context.portfolio.available_cash) - reserve)
        room = max(0.0, nav * MAX_TOTAL_EXPOSURE - invested_value(context))
        quantity = affordable_buy_amount(min(cash, room), price, requested)
        if quantity * price < max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE):
            log.info(
                '%s现金不足本轮最小交易，目标=%d，实际=%d，差额=%d'
                % (security, targets[security], held_amount(context, security), requested)
            )
            continue
        submit_share_order(context, security, quantity, targets[security], reason)
        if security in pending_order_securities():
            return

    if target_safe_sold or pending_order_securities():
        return

    snap = data[target_safe]
    price = quote_price(snap)
    if price is None or trade_is_blocked(target_safe, snap, True):
        return
    cash = max(0.0, float(context.portfolio.available_cash) - reserve)
    room = max(0.0, nav * MAX_TOTAL_EXPOSURE - invested_value(context))
    safe_target = round_down_lots(nav * weights.get(target_safe, 0.0) / price)
    safe_gap = round_down_lots(max(0, safe_target - held_amount(context, target_safe)))
    quantity = affordable_buy_amount(min(cash, room), price, safe_gap)
    if quantity * price >= max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE):
        submit_share_order(
            context,
            target_safe,
            quantity,
            held_amount(context, target_safe) + quantity,
            reason + '：闲置资金'
        )


def rebalance_defensive_layer(context, reason):
    """不动风险资产，仅执行非激活防御底仓清仓切换及闲置现金归集至当前生效防御标的。"""
    if pending_order_securities():
        return
    nav = float(context.portfolio.total_value)
    if nav <= 0:
        return
    data = get_current_data()
    target_safe = active_safe_asset()

    for sec in DEFENSIVE_ASSETS:
        if sec == target_safe:
            continue
        if held_amount(context, sec) > 0:
            snap = data[sec]
            if quote_price(snap) is not None:
                reduce_to_amount(context, sec, 0, snap, reason + '：防御底仓切换')

    if pending_order_securities():
        return

    snap = data[target_safe]
    price = quote_price(snap)
    if price is None or trade_is_blocked(target_safe, snap, True):
        return
    reserve = nav * (1.0 - MAX_TOTAL_EXPOSURE)
    cash = max(0.0, float(context.portfolio.available_cash) - reserve)
    room = max(0.0, nav * MAX_TOTAL_EXPOSURE - invested_value(context))
    quantity = affordable_buy_amount(min(cash, room), price)
    if quantity * price >= max(MIN_ORDER_VALUE, price * ETF_LOT_SIZE):
        submit_share_order(
            context,
            target_safe,
            quantity,
            held_amount(context, target_safe) + quantity,
            reason
        )


def sweep_idle_cash_to_safe_asset(context, reason):
    """兼容入口：将闲置现金归集至当前生效防御底仓。"""
    rebalance_defensive_layer(context, reason)


def reduce_to_amount(context, security, target, snapshot, reason):
    """提交一次必要减仓并检查真实余量；清仓可供单标的止损复用。"""
    current = held_amount(context, security)
    if current <= target:
        return True
    if security in pending_order_securities():
        log.warn('%s已有未完成委托，等待真实减仓结果' % security)
        return False
    if trade_is_blocked(security, snapshot, False):
        return False
    quantity = min(current - target, sellable_amount(context, security))
    if target > 0:
        quantity = round_down_lots(quantity)
    if quantity > 0:
        submit_share_order(context, security, -quantity, target, reason)
    actual = held_amount(context, security)
    if actual > target and (target == 0 or actual - target >= ETF_LOT_SIZE):
        log.warn(
            '%s必要减仓未完成，目标=%d，实际=%d，暂停风险新增'
            % (security, target, actual)
        )
        return False
    return True


def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def quote_price(snapshot):
    price = finite_number(getattr(snapshot, 'last_price', None))
    return price if price is not None and price > 0 else None


def round_down_lots(quantity):
    return max(0, int(np.floor((quantity + 1e-8) / ETF_LOT_SIZE)) * ETF_LOT_SIZE)


def target_share_count(current, target_value, price):
    """清仓直接返回零，其他目标将买卖差额向下取整手。"""
    if target_value <= 0:
        return 0
    gap = target_value / price - current
    delta = round_down_lots(abs(gap))
    return int(current) + (delta if gap >= 0 else -delta)


def get_position_or_none(context, security):
    """安全读取持仓对象，避免聚宽 positions 缺失键时刷屏 WARNING。"""
    if security in context.portfolio.positions:
        return context.portfolio.positions[security]
    return None


def risk_holdings(context):
    return [
        code for code, position in context.portfolio.positions.items()
        if code not in DEFENSIVE_ASSETS and position.total_amount > 0
    ]


def remaining_exit_positions(context, excluded):
    """仅列出已触发退出、且账户里仍有实际份额的标的。"""
    return {
        code: int(position.total_amount)
        for code, position in context.portfolio.positions.items()
        if code in excluded and position.total_amount > 0
    }


def held_amount(context, security):
    position = get_position_or_none(context, security)
    return int(position.total_amount) if position is not None else 0


def sellable_amount(context, security):
    position = get_position_or_none(context, security)
    return max(0, int(position.closeable_amount)) if position is not None else 0


def pending_order_securities():
    return {item.security for item in get_open_orders().values()}


def invested_value(context):
    return math.fsum(float(p.value) for p in context.portfolio.positions.values())


def estimated_buy_cost(quantity, price):
    value = quantity * price * (1.0 + SLIPPAGE_RATE / 2.0)
    return value + max(MIN_COMMISSION, value * COMMISSION_RATE) if quantity > 0 else 0.0


def affordable_buy_amount(budget, price, maximum=None):
    buy_price = price * (1.0 + SLIPPAGE_RATE / 2.0)
    quantity = round_down_lots(
        max(
            0.0,
            min(budget - MIN_COMMISSION, budget / (1.0 + COMMISSION_RATE))
        ) / buy_price
    )
    return min(quantity, round_down_lots(maximum)) if maximum is not None else quantity


def trade_is_blocked(security, snapshot, buying):
    last = getattr(snapshot, 'last_price', None)
    low = getattr(snapshot, 'low_limit', None)
    high = getattr(snapshot, 'high_limit', None)
    detail = '现价=%s，跌停价=%s，涨停价=%s' % (last, low, high)
    if getattr(snapshot, 'paused', False):
        log.warn('%s停牌，%s' % (security, detail))
        return True
    price = quote_price(snapshot)
    limit = high if buying else low
    if price is None or limit is None or pd.isnull(limit):
        log.warn('%s行情无效（现价或限价缺失），%s' % (security, detail))
        return True
    if not buying and price <= limit:
        log.warn('%s现价不高于跌停价，%s' % (security, detail))
        return True
    if buying and price >= limit:
        log.warn('%s现价不低于涨停价，%s' % (security, detail))
        return True
    return False


def submit_share_order(context, security, quantity, target, reason):
    before = held_amount(context, security)
    result = order(security, int(quantity))
    after = held_amount(context, security)
    log.info(
        '调仓%s：目标=%d，委托=%+d，实际=%d，成交变化=%+d，差额=%+d，'
        '可用现金=%.2f，原因=%s，委托=%s'
        % (
            security,
            target,
            quantity,
            after,
            after - before,
            target - after,
            context.portfolio.available_cash,
            reason,
            '已提交' if result is not None else '未生成'
        )
    )
    return result


def log_rebalance_summary(scored, selected, target_weights, reasons):
    """输出紧凑的调仓审计信息。"""
    reason_text = '/'.join(reasons) if reasons else '正式调仓'
    if scored is None or scored.empty:
        log.info(
            '%s调仓：原因=%s，市场状态=%s，无合格风险资产，目标=%s'
            % (STRATEGY_VERSION, reason_text, g.market_state, target_weights)
        )
        return

    display_columns = [
        'code', 'name', 'rank', 'score', 'mom20', 'mom60',
        'mom120', 'vol60', 'trend_quality', 'efficiency60',
        'prior_high60'
    ]
    log.info(
        '%s调仓：原因=%s，市场状态=%s，选择=%s，实际阶段=%s，'
        '目标权重=%s\n候选前8名：\n%s'
        % (
            STRATEGY_VERSION,
            reason_text,
            g.market_state,
            selected,
            {
                security: (
                    'boosted'
                    if g.position_states.get(security, {}).get('actual_boosted', False)
                    else g.position_states.get(security, {}).get('actual_stage')
                )
                for security in selected
            },
            {
                security: round(weight, 4)
                for security, weight in target_weights.items()
            },
            scored[display_columns].head(8).to_string(index=False)
        )
    )


# ========================= 候选资产定义 =========================

def asset(code, name, bucket, driver, domestic_risk, macro_group):
    """创建一条候选ETF定义，集中管理经济主题、宏观大类和A股风险属性。"""
    return {
        'code': code,
        'name': name,
        'bucket': bucket,
        'driver': driver,
        'domestic_risk': domestic_risk,
        'macro_group': macro_group,
    }


def get_asset_definitions():
    """返回跨市场 A 股场内 ETF 候选表；同 bucket 优选流动性代表，同 driver 在截面内仅留最强代表。"""
    return [
        # -------------------- A股宽基（大小盘两极 + 成长代表） --------------------
        asset('510300.XSHG', '沪深300ETF', '沪深300', 'A股大盘', True, 'A股权益'),
        asset('512100.XSHG', '中证1000ETF', '中证1000', 'A股小盘', True, 'A股权益'),
        asset('159915.XSHE', '创业板ETF', 'A股成长宽基', 'A股成长', True, 'A股权益'),

        # -------------------- 科技与高端制造 --------------------
        asset('512480.XSHG', '半导体ETF', '半导体', '科技成长', True, 'A股权益'),
        asset('159995.XSHE', '芯片ETF', '半导体', '科技成长', True, 'A股权益'),
        asset('159819.XSHE', '人工智能ETF', '人工智能', '科技成长', True, 'A股权益'),
        asset('515880.XSHG', '通信ETF', '通信', '科技成长', True, 'A股权益'),
        asset('159869.XSHE', '游戏ETF', '游戏传媒', '科技成长', True, 'A股权益'),
        asset('512980.XSHG', '传媒ETF', '游戏传媒', '科技成长', True, 'A股权益'),
        asset('512660.XSHG', '军工ETF', '军工', '高端制造', True, 'A股权益'),
        asset('562500.XSHG', '机器人ETF', '机器人', '高端制造', True, 'A股权益'),

        # -------------------- 新能源（保留车+光双主线，同 driver 截面自动择优） --------------------
        asset('516160.XSHG', '新能源ETF', '新能源', '新能源', True, 'A股权益'),
        asset('515030.XSHG', '新能源汽车ETF', '新能源汽车', '新能源', True, 'A股权益'),
        asset('515790.XSHG', '光伏ETF', '光伏', '新能源', True, 'A股权益'),

        # -------------------- 金融、消费与医药（纯趋势弹性，剔除低波公用事业） --------------------
        asset('512800.XSHG', '银行ETF', '银行', '金融', True, 'A股权益'),
        asset('512880.XSHG', '证券ETF', '证券', '金融', True, 'A股权益'),
        asset('159928.XSHE', '消费ETF', '消费', '消费', True, 'A股权益'),
        asset('512010.XSHG', '医药ETF', '医药', '医药', True, 'A股权益'),
        asset('159992.XSHE', '创新药ETF', '创新药', '医药', True, 'A股权益'),

        # -------------------- 港股（宽基+科技双轨，跨市场同源因子对齐） --------------------
        # 剔除低波港股通红利(513530)，避免低波标的凭小 ATR 抢占唯一增强槽位；
        # 香港证券与A股金融统一归入“金融”，港股创新药与A股医药统一归入“医药”，防跨市场同源叠加。
        asset('510900.XSHG', '恒生中国企业ETF', '港股宽基', '港股宽基', False, '港股权益'),
        asset('513180.XSHG', '恒生科技ETF', '港股科技', '港股成长', False, '港股权益'),
        asset('513090.XSHG', '香港证券ETF', '港股证券', '金融', False, '港股权益'),
        asset('513120.XSHG', '港股创新药ETF', '港股创新药', '医药', False, '港股权益'),

        # -------------------- 海外市场（A股场内高流动性美股宽基QDII） --------------------
        # 纳指沪深双标的缓解单只QDII溢价与限购，同属“美股”驱动避免叠加。
        asset('513100.XSHG', '纳指ETF', '纳斯达克', '美股', False, '海外权益'),
        asset('159941.XSHE', '纳指ETF深市', '纳斯达克', '美股', False, '海外权益'),
        asset('513500.XSHG', '标普500ETF', '标普500', '美股', False, '海外权益'),

        # -------------------- 大宗商品与资源（股期同源统一管理 + 独立农产品正交因子） --------------------
        # 有色股期统一归入“有色金属”，煤/化/油气统一归入“能源化工”，保留豆粕作为独立农产品正交因子。
        asset('512400.XSHG', '有色金属ETF', '有色金属', '有色金属', True, '大宗商品'),
        asset('159980.XSHE', '有色ETF大成', '有色期货', '有色金属', False, '大宗商品'),
        asset('515220.XSHG', '煤炭ETF', '煤炭', '能源化工', True, '大宗商品'),
        asset('159870.XSHE', '化工ETF', '化工', '能源化工', True, '大宗商品'),
        asset('561360.XSHG', '石油ETF', '油气', '能源化工', True, '大宗商品'),
        asset('518880.XSHG', '黄金ETF', '黄金', '黄金', False, '大宗商品'),
        asset('159985.XSHE', '豆粕ETF', '豆粕期货', '农产品期货', False, '大宗商品'),

        # 注：利率债（10年国债 511260 已接入防御底仓层，30年国债 511090 暂不纳入风险槽位）
        # 与高波风险动量槽位彻底物理隔离，不参与横截面排名与槽位竞争。
    ]
