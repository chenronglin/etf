import datetime
import math

import numpy as np
import pandas as pd
from jqdata import *


# ============================================================
# 行业与跨资产 ETF 轮动策略 V5.2
#
# 本版彻底废弃旧 V5 的宏观概率模型，重新以“价格包容一切”为核心：
#
# 1. 所有选品与排名信号只使用 context.previous_date 及更早的完整日线。
#    盘中价格仅用于成本止损和委托可执行性判断，不进入横截面排名。
# 2. 继承 V4 的严格数据时点、沪深300状态回放、固定绝对调仓日历、
#    排名缓冲、相关性去重、组合回撤保护和当日退出标的不回补。
# 3. 吸收参考策略的优点：覆盖A股行业、港股、海外、黄金和转债等多类ETF，
#    同一投资主题每天只保留成交额最大的代表产品，并加入趋势质量评分。
# 4. 删除参考策略中容易过拟合的双滤波器、RSI状态切换、绝对价格斜率阈值、
#    盘中成交量线性外推和大量开关；保留少量有明确经济含义的参数。
# 5. 最多使用三个固定风险槽位，每个基础权重30%。没有足够合格机会时，
#    空余仓位进入货币ETF，而不是把剩余风险资产被动放大到满仓。
# 6. 沪深300 OFF 状态只禁止新增A股高风险资产；海外、黄金等仍按自身价格趋势
#    决定是否持有，避免把“A股偏弱”错误解释成“全球所有资产都应空仓”。
# 7. V5.2不改变V5的核心候选池与20日正式调仓，只在固定5日扫描点寻找
#    “近期高点突破且方向效率较高”的新点火机会。点火只使用15%试仓，
#    下一次扫描仍保持领先并出现正向跟随时，才恢复到原有30%完整槽位。
# 8. 已确认且至少走出一个ATR浮盈的局部牛市，使用价格高点ATR移动保护；
#    尚未证明自己的试仓继续沿用原MA20快速退出，形成亏损快、盈利慢的非对称结构。
# 9. V5.2只验证一个低自由度改进：试仓必须从点火价走出一个入场ATR后，
#    才能提高到完整槽位。这个门槛直接复用既有的牛市保护启动门槛，不增加
#    新参数，使“加到完整仓位”和“确认趋势已进入可保护阶段”采用同一价格证据。
#
# 研究纪律：
# - 回测区间和初始资金由聚宽工作台控制，代码不读取回测结束日期。
# - 优化时应优先比较完整周期、回撤、换手和持仓路径，不追逐单次最高收益。
# - 固定调仓相位仍应在独立研究中做全部相位检验，不能只保留最优相位。
# ============================================================


# ========================= 环境与交易参数 =========================

# 沪深300指数同时作为回测基准和A股风险状态参照。使用指数而非沪深300ETF，
# 可以避免基金自身跟踪误差、折溢价和上市日期影响市场状态判断。
BENCHMARK = '000300.XSHG'

# 10:00只检查盘中成本硬止损；14:35处理组合回撤、前收盘趋势退出和正式调仓。
MORNING_RISK_TIME = '10:00'
DECISION_TIME = '14:35'

# 使用绝对交易日序号固定调仓日，避免回测开始日期改变整个调仓序列。
CALENDAR_ANCHOR_DATE = datetime.date(2005, 1, 4)
REBALANCE_INTERVAL = 20
REBALANCE_PHASE = 10

# V5.2的点火扫描采用固定绝对5日节奏，且正式20日调仓日天然也是扫描日。
# 这种设计只把“是否有新局部牛市”检查得更及时，不把整个组合改成高频轮换。
IGNITION_SCAN_INTERVAL = 5
IGNITION_SCAN_PHASE = REBALANCE_PHASE % IGNITION_SCAN_INTERVAL

# 最多三个风险槽位，每个槽位基础权重30%，组合目标总仓位为98%。
# 未被风险资产占用的目标权重由货币ETF承接，保留2%现金处理佣金与价格波动。
MAX_RISK_HOLDINGS = 3
RISK_SLOT_WEIGHT = 0.30
MAX_TOTAL_EXPOSURE = 0.98
SAFE_ASSET = '511880.XSHG'

# 新趋势第一次出现时只使用半个风险槽位；只有下一次固定扫描仍排名靠前，
# 且从点火收盘走出一个入场ATR后才补足完整槽位。确认门槛直接复用下方既有的
# BULL_ACTIVATION_ATR_MULTIPLE，不额外引入一个只为改善历史曲线服务的参数。
STARTER_WEIGHT_RATIO = 0.50
CONFIRM_RANK_LIMIT = 5

# 周度点火只考虑横截面前三名，并要求收盘突破此前60日最高收盘价。
# 方向效率不使用优化后的固定阈值，而要求不低于当次合格池中位数。
IGNITION_RANK_LIMIT = 3
IGNITION_BREAKOUT_LOOKBACK = 60

# 为了更贴近实盘，基金佣金和价格滑点都显式计入；最小调仓金额同时受到
# 固定金额和一手市值约束，避免最低佣金吞噬小额再平衡收益。
COMMISSION_RATE = 0.0002
SLIPPAGE_RATE = 0.0002
MIN_ORDER_VALUE = 3000.0
ETF_LOT_SIZE = 100


# ========================= 数据与信号参数 =========================

# 需要121个收盘价计算120日动量；额外请求29条用于处理停牌、缺失值和对齐。
PRICE_HISTORY_COUNT = 150
MIN_REQUIRED_BARS = 121

# ETF至少上市120个市场交易日，并具有最近60日成交额记录后才允许参与排名。
# 该门槛比参考策略的约25日显著严格，同时比V4的250日更快容纳新出现的资产类别。
MIN_LIST_TRADING_DAYS = 120
LIQUIDITY_LOOKBACK = 60
MIN_MEDIAN_MONEY = 3.0e7

# 趋势评分由20/60/120日动量、60日风险调整动量和60日对数价格回归R²组成。
# R²只占10%且不设置硬门槛，避免轻微统计差异造成候选池断崖式变化。
MOMENTUM_WEIGHTS = {
    'mom20_rank': 0.30,
    'mom60_rank': 0.30,
    'mom120_rank': 0.20,
    'risk_adjusted_rank': 0.10,
    'trend_quality_rank': 0.10,
}

# 百分位排名只能回答“谁相对更好”，无法判断唯一候选本身是否具有可交易趋势。
# 使用明显低于参考策略0.4的宽松R²底线，只剔除接近随机游走的伪趋势。
MIN_TREND_QUALITY = 0.15

# 原持仓仍处于前五名时优先参与最终相关性筛选，以减少第一名和第二名之间
# 微小分数变化造成的无意义换手；最终仍必须满足全部绝对趋势条件。
HOLD_RANK_BUFFER = 5
MAX_PAIR_CORRELATION = 0.85

# 单资产年化波动率超过28%后按比例缩小对应30%风险槽位，剩余权重进入货币ETF。
# 该规则只会降风险，不会因低波动而使用杠杆或放大到超过基础槽位。
TARGET_ASSET_VOLATILITY = 0.28
MIN_VOLATILITY_SCALE = 0.60


# ========================= 风险控制参数 =========================

# 沪深300连续两次低于MA60下方0.5%后转为OFF；连续两次站上MA60上方0.5%，
# 且MA60高于五日前均线后恢复ON。初始化回放500个有效状态观测。
MARKET_MA_DAYS = 60
MARKET_BUFFER = 0.005
MARKET_CONFIRM_DAYS = 2
MARKET_SWITCH_COOLDOWN = 2
MARKET_REPLAY_OBSERVATIONS = 500

# 单标的成本亏损达到8%时盘中退出；前收盘跌破MA20下方0.5%且10日动量为负时，
# 在14:35执行趋势退出。风险退出后不在同一天重新买回。
POSITION_HARD_STOP = 0.08
POSITION_MA20_BUFFER = 0.005

# 已确认局部牛市先至少走出一个入场ATR浮盈，之后才从普通MA20退出切换为
# 最高收盘价减2.5个ATR的移动保护；MA60结构破坏仍作为更慢但明确的最终退出。
BULL_ACTIVATION_ATR_MULTIPLE = 1.0
BULL_TRAILING_ATR_MULTIPLE = 2.5

# 组合从策略维护的14:35净值高点回撤8%后，全部转入货币ETF并冷静5个交易日。
# 货币ETF不参与组合高水位止损，避免现金管理工具造成重复锁定。
PORTFOLIO_DRAWDOWN_STOP = 0.08
PORTFOLIO_STOP_COOLDOWN = 5


# ========================= 初始化 =========================

def initialize(context):
    """配置聚宽环境、ETF元数据、市场状态和每日任务。"""
    set_benchmark(BENCHMARK)
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    # 基金交易不收印花税；佣金与滑点均采用双边万分之二的保守假设。
    set_order_cost(
        OrderCost(
            open_tax=0,
            close_tax=0,
            open_commission=COMMISSION_RATE,
            close_commission=COMMISSION_RATE,
            close_today_commission=0,
            min_commission=5
        ),
        type='fund'
    )
    set_slippage(PriceRelatedSlippage(SLIPPAGE_RATE), type='fund')

    # 候选表保存稳定的经济含义分组。多个代码属于同一主题时，评分日只使用
    # 最近60日成交额中位数最高的一只，避免重复ETF挤占组合名额。
    g.asset_definitions = get_asset_definitions()
    g.universe = [item['code'] for item in g.asset_definitions]
    g.definition_map = {
        item['code']: item for item in g.asset_definitions
    }

    # 上市和终止日期只缓存静态证券属性；每个历史截面仍会与as_of_date比较，
    # 尚未上市或当时已经终止的产品不会进入候选池。
    g.security_dates = {}
    for security in g.universe + [SAFE_ASSET]:
        info = get_security_info(security)
        if info is None:
            continue
        g.security_dates[security] = {
            'start_date': normalize_date(info.start_date),
            'end_date': normalize_date(info.end_date),
        }

    # 市场状态默认从OFF开始，再通过历史回放恢复到启动日前的真实状态。
    g.market_state = 'OFF'
    g.market_on_streak = 0
    g.market_off_streak = 0
    g.market_cooldown_until = -1
    g.last_market_signal_date = None

    current_trade_index = get_absolute_trade_index(context.current_dt.date())
    if current_trade_index is None:
        current_trade_index = -1
    initialize_market_state(context, current_trade_index)

    # 组合高水位只在14:35更新；启动后的第一次14:35会立即建立目标组合，
    # 不要求回测起点恰好命中固定20日调仓相位。
    g.portfolio_high = context.portfolio.total_value
    g.portfolio_lock_until = -1
    g.initial_rebalance_pending = True

    # 早盘和下午的退出集合跨任务共享，确保当日刚止损的ETF不会在下午买回。
    g.audit_date = None
    g.exited_today = set()

    # 每个风险持仓都维护独立的局部牛市阶段。回测启动通常没有旧持仓；实盘策略
    # 重启时若发现平台已有持仓，后续同步函数会把它登记为“已确认旧持仓”，
    # 但在缺少可靠入场ATR之前仍使用原MA20退出，不会凭空放宽风险控制。
    g.position_states = {}
    g.last_candidate_scan_date = None

    run_daily(morning_risk_manage, time=MORNING_RISK_TIME)
    run_daily(daily_manage, time=DECISION_TIME)

    log.info(
        'V5.2初始化完成：候选ETF=%d，只使用前收盘排名；市场状态=%s，'
        '正式调仓=%d日，点火扫描=%d日，试仓/完整槽位=%.0f%%/%.0f%%'
        % (
            len(g.universe),
            g.market_state,
            REBALANCE_INTERVAL,
            IGNITION_SCAN_INTERVAL,
            RISK_SLOT_WEIGHT * STARTER_WEIGHT_RATIO * 100,
            RISK_SLOT_WEIGHT * 100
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

    # 组合级止损优先级最高。一旦触发，当日立即转入货币ETF并结束其他决策。
    if check_portfolio_drawdown_stop(context, trade_index):
        return

    # 锁定期内每日重复校准防御目标，可处理前一日因停牌或委托失败留下的风险仓位。
    if trade_index < g.portfolio_lock_until:
        execute_target_portfolio(
            context,
            {SAFE_ASSET: MAX_TOTAL_EXPOSURE},
            '组合回撤锁定期，仅持有货币ETF'
        )
        return

    # 锁定期刚结束时立即允许重新选品，不额外等待下一个固定调仓日。
    lock_just_released = (
        g.portfolio_lock_until >= 0
        and trade_index >= g.portfolio_lock_until
    )
    if lock_just_released:
        g.portfolio_lock_until = -1
        g.portfolio_high = context.portfolio.total_value

    # 市场状态信号只消费一次前收盘数据；同一日早晚重复调用也不会累计两次。
    market_switched = update_market_state(context, trade_index)

    # 下午允许使用前一交易日完整日线检查MA20趋势退出。
    exited = check_position_risk(
        context=context,
        trigger_time=DECISION_TIME,
        allow_trend_exit=True
    )
    g.exited_today.update(exited)

    # 初始化、固定20日调仓、市场状态切换和组合锁定解除仍执行V5原有的
    # 全组合重排；其余固定5日扫描点只允许确认试仓或填补空闲风险槽位，
    # 不因为短期名次变化卖出已有持仓。
    full_rebalance_due = (
        g.initial_rebalance_pending
        or is_fixed_rebalance_day(trade_index)
        or market_switched
        or lock_just_released
    )
    ignition_scan_due = is_ignition_scan_day(trade_index)
    if not (full_rebalance_due or ignition_scan_due):
        return

    scored, returns_map = calculate_ranked_candidates(
        context.previous_date
    )
    g.last_candidate_scan_date = normalize_date(context.previous_date)
    update_rank_streaks(scored)

    # 非正式调仓日只运行局部牛市点火/确认逻辑。该分支不会主动替换已有风险资产，
    # 因而不会把5日扫描异化成高换手的周度轮动。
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
        excluded=g.exited_today
    )
    update_selected_position_stages(
        context=context,
        selected=selected,
        scored=scored,
        trade_index=trade_index
    )
    target_weights = build_target_weights(
        selected=selected,
        scored=scored,
        use_position_stages=True
    )

    reasons = []
    if g.initial_rebalance_pending:
        reasons.append('启动后首次建仓')
    if is_fixed_rebalance_day(trade_index):
        reasons.append('命中固定调仓日')
    if market_switched:
        reasons.append('沪深300风险状态切换')
    if lock_just_released:
        reasons.append('组合锁定期结束')

    execute_target_portfolio(
        context,
        target_weights,
        '/'.join(reasons) if reasons else '正式调仓'
    )
    log_rebalance_summary(scored, selected, target_weights, reasons)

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
    return (
        (trade_index - REBALANCE_PHASE) % REBALANCE_INTERVAL == 0
    )


def is_ignition_scan_day(trade_index):
    """判断当前绝对交易日序号是否命中固定5日局部牛市扫描。"""
    if trade_index is None or trade_index < IGNITION_SCAN_PHASE:
        return False
    return (
        (trade_index - IGNITION_SCAN_PHASE) % IGNITION_SCAN_INTERVAL == 0
    )


# ========================= 沪深300风险状态机 =========================

def initialize_market_state(context, current_trade_index):
    """回放启动日前历史行情，恢复连续确认和剩余冷静期状态。"""
    count = MARKET_REPLAY_OBSERVATIONS + MARKET_MA_DAYS + 5
    history = get_price(
        BENCHMARK,
        count=count,
        end_date=context.previous_date,
        frequency='1d',
        fields=['close']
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

    cooldown_remaining = max(
        0,
        local_cooldown_until - local_index
    )
    g.market_state = state
    g.market_on_streak = on_streak
    g.market_off_streak = off_streak
    g.market_cooldown_until = (
        current_trade_index + cooldown_remaining
    )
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
        fields=['close']
    )
    if history is None or len(history) < MARKET_MA_DAYS + 5:
        return None

    close = history['close'].astype(float).dropna()
    if len(close) < MARKET_MA_DAYS + 5:
        return None

    return {
        'close': close.iloc[-1],
        'ma60': close.tail(MARKET_MA_DAYS).mean(),
        'ma60_five_days_ago': close.iloc[
            -(MARKET_MA_DAYS + 5):-5
        ].mean(),
    }


def update_market_state(context, trade_index):
    """按前收盘信号更新A股风险状态，并返回本日是否发生状态切换。"""
    signal_date = normalize_date(context.previous_date)
    if signal_date == g.last_market_signal_date:
        return False

    snapshot = get_market_snapshot(context.previous_date)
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
        g.market_off_streak = (
            g.market_off_streak + 1 if off_condition else 0
        )
        if g.market_off_streak >= MARKET_CONFIRM_DAYS:
            g.market_state = 'OFF'
            g.market_off_streak = 0
            g.market_cooldown_until = max(
                g.market_cooldown_until,
                trade_index + MARKET_SWITCH_COOLDOWN
            )
    else:
        g.market_off_streak = 0
        g.market_on_streak = (
            g.market_on_streak + 1 if on_condition else 0
        )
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


# ========================= ETF横截面评分 =========================

def calculate_ranked_candidates(as_of_date):
    """在历史截面筛选同主题流动性代表，并计算价格趋势综合排名。"""
    as_of_date = normalize_date(as_of_date)
    empty = pd.DataFrame()
    returns_map = {}

    # 全市场统一使用同一个最早允许上市日，避免逐只调用交易日历。
    eligibility_days = get_trade_days(
        end_date=as_of_date,
        count=MIN_LIST_TRADING_DAYS
    )
    if eligibility_days is None or len(eligibility_days) < MIN_LIST_TRADING_DAYS:
        return empty, returns_map
    oldest_allowed_start = normalize_date(eligibility_days[0])

    raw = get_price(
        g.universe,
        count=PRICE_HISTORY_COUNT,
        end_date=as_of_date,
        frequency='1d',
        fields=['close', 'high', 'low', 'money', 'paused'],
        panel=False
    )
    if raw is None or raw.empty or 'code' not in raw.columns:
        log.warn('无法批量取得ETF历史行情，本次目标退回货币ETF')
        return empty, returns_map

    records = []
    all_returns = {}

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
        if bool(security_rows['paused'].iloc[-1]):
            continue

        valid = (
            security_rows['close'].notnull()
            & (security_rows['close'] > 0)
        )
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

        # 货币ETF不在风险候选池，因此所有候选统一执行正常流动性门槛。
        if metrics['money60'] < MIN_MEDIAN_MONEY:
            continue

        record = {
            'code': security,
            'name': definition['name'],
            'bucket': definition['bucket'],
            'driver': definition['driver'],
            'domestic_risk': definition['domestic_risk'],
        }
        record.update(metrics)
        records.append(record)
        all_returns[security] = close.pct_change().dropna().tail(60)

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame, returns_map

    # 同一经济主题只保留成交额中位数最高的ETF。这个选择完全基于历史流动性，
    # 不根据未来收益或当前排名人为挑选基金公司。
    frame = frame.sort_values(
        ['bucket', 'money60'],
        ascending=[True, False]
    ).drop_duplicates('bucket', keep='first')

    # 沪深300为OFF时，只关闭明确依赖A股风险偏好的资产；港股、海外、黄金和
    # 可转债仍必须通过自身趋势过滤，不能仅凭资产标签自动获得仓位。
    if g.market_state == 'OFF':
        frame = frame[~frame['domestic_risk']]

    # 绝对趋势要求价格同时站上MA20和MA60，20/60日动量为正，且120日动量
    # 不低于-3%。最后一个宽容区用于避免一条旧数据把刚完成中期反转的资产拒之门外。
    frame = frame[
        (frame['last_close'] > frame['ma20'])
        & (frame['last_close'] > frame['ma60'])
        & (frame['mom20'] > 0)
        & (frame['mom60'] > 0)
        & (frame['mom120'] > -0.03)
        & (frame['trend_quality'] >= MIN_TREND_QUALITY)
    ].copy()
    if frame.empty:
        return frame, returns_map

    frame['mom20_rank'] = frame['mom20'].rank(pct=True)
    frame['mom60_rank'] = frame['mom60'].rank(pct=True)
    frame['mom120_rank'] = frame['mom120'].rank(pct=True)
    frame['risk_adjusted_rank'] = frame['risk_adjusted'].rank(pct=True)
    frame['trend_quality_rank'] = frame['trend_quality'].rank(pct=True)

    frame['score'] = 0.0
    for column, weight in MOMENTUM_WEIGHTS.items():
        frame['score'] += frame[column] * weight

    frame = frame.sort_values(
        ['score', 'mom60', 'mom20'],
        ascending=False
    ).reset_index(drop=True)
    frame['rank'] = np.arange(1, len(frame) + 1)

    for security in frame['code']:
        if security in all_returns:
            returns_map[security] = all_returns[security]
    return frame, returns_map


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

    # 点火只承认“当前完整收盘突破此前60日最高收盘”的结构。最高价不使用当日
    # 盘中数据，避免把尚未收盘的冲高误判为已经完成的价格突破。
    prior_high60 = close.iloc[
        -(IGNITION_BREAKOUT_LOOKBACK + 1):-1
    ].max()

    # Kaufman方向效率只作为点火确认的横截面辅助，不参与原V5综合得分。
    # 分子是60日净移动，分母是逐日绝对移动总和；越接近1表示上涨路径越直接。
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

    # 风险调整动量只用于横截面排序，不直接决定目标杠杆；极低波动率设置下限，
    # 防止接近静止的异常价格序列产生无穷大的分数。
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
    """按完整日线计算经典真实波幅均值，供仓位确认与移动保护共同使用。"""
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
    """返回60日对数价格线性趋势的R²，采用一致的普通最小二乘定义。"""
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


# ========================= 选取与目标权重 =========================

def synchronize_position_states(context):
    """让内存中的阶段状态与平台真实持仓同步，兼容委托失败和实盘重启。"""
    actual_holdings = {
        security for security in context.portfolio.positions
        if security != SAFE_ASSET
        and context.portfolio.positions[security].total_amount > 0
    }

    # 已经完全卖出的标的删除状态；若昨日买单失败，也会在这里自动清理预登记状态。
    for security in list(g.position_states.keys()):
        if security not in actual_holdings:
            del g.position_states[security]

    # 策略实盘重启时平台可能已经存在风险持仓。由于无法可靠恢复历史点火ATR，
    # 将其标记为已确认但关闭ATR牛市保护，继续使用原V5的MA20退出更安全。
    for security in actual_holdings:
        if security in g.position_states:
            continue
        position = context.portfolio.positions[security]
        reference_price = (
            float(position.avg_cost) if position.avg_cost > 0 else np.nan
        )
        g.position_states[security] = {
            'stage': 'confirmed',
            'entry_trade_index': None,
            'entry_signal_close': reference_price,
            'entry_atr': np.nan,
            'highest_close': reference_price,
            'rank_streak': 0,
            'bull_active': False,
        }
        log.info('%s登记为实盘重启旧持仓，沿用普通MA20退出' % security)


def update_rank_streaks(scored):
    """在每次固定扫描时更新持仓连续处于前五名的次数。"""
    rank_map = {}
    if scored is not None and not scored.empty:
        rank_map = dict(zip(scored['code'], scored['rank']))

    for security, state in g.position_states.items():
        rank_value = rank_map.get(security)
        if rank_value is not None and rank_value <= CONFIRM_RANK_LIMIT:
            state['rank_streak'] = state.get('rank_streak', 0) + 1
        else:
            state['rank_streak'] = 0


def register_starter_position(security, row, trade_index):
    """按点火截面的前收盘价和ATR登记15%试仓，供后续确认与保护使用。"""
    entry_close = float(row['last_close'])
    entry_atr = float(row['atr20'])
    g.position_states[security] = {
        'stage': 'starter',
        'entry_trade_index': trade_index,
        'entry_signal_close': entry_close,
        'entry_atr': entry_atr,
        'highest_close': entry_close,
        'rank_streak': 1,
        'bull_active': False,
    }


def starter_can_confirm(security, row):
    """确认试仓仍保持领先且已走出一个入场ATR，防止过早放大假突破。"""
    state = g.position_states.get(security)
    if state is None or state.get('stage') != 'starter':
        return False

    rank_value = int(row['rank'])
    last_close = float(row['last_close'])
    entry_close = float(state.get('entry_signal_close', np.nan))
    entry_atr = float(state.get('entry_atr', np.nan))
    return (
        state.get('rank_streak', 0) >= 2
        and rank_value <= CONFIRM_RANK_LIMIT
        and pd.notnull(entry_close)
        and pd.notnull(entry_atr)
        and entry_atr > 0
        and last_close >= (
            entry_close
            + BULL_ACTIVATION_ATR_MULTIPLE * entry_atr
        )
    )


def confirm_starter_position(security, row):
    """把已经获得价格和排名双重确认的试仓升级为完整风险槽位。"""
    state = g.position_states[security]
    state['stage'] = 'confirmed'
    state['highest_close'] = max(
        float(state.get('highest_close', row['last_close'])),
        float(row['last_close'])
    )
    log.info(
        'V5.2确认局部牛市%s：排名=%d，点火收盘=%.3f，当前前收=%.3f，'
        '已走出%.1f个入场ATR，目标由试仓提高到完整槽位'
        % (
            security,
            int(row['rank']),
            float(state['entry_signal_close']),
            float(row['last_close']),
            BULL_ACTIVATION_ATR_MULTIPLE
        )
    )


def update_selected_position_stages(context, selected, scored, trade_index):
    """正式调仓时保留已确认持仓，新入选标的一律先登记为半仓试仓。"""
    if scored is None or scored.empty:
        return
    metrics = scored.set_index('code')
    actual_holdings = {
        security for security in context.portfolio.positions
        if security != SAFE_ASSET
    }

    for security in selected:
        if security not in metrics.index:
            continue
        row = metrics.loc[security]
        state = g.position_states.get(security)
        if state is None:
            if security in actual_holdings:
                # 正常情况下同步函数已经登记旧持仓；这里是委托状态异常时的保护兜底。
                position = context.portfolio.positions[security]
                reference_price = float(position.avg_cost)
                g.position_states[security] = {
                    'stage': 'confirmed',
                    'entry_trade_index': None,
                    'entry_signal_close': reference_price,
                    'entry_atr': np.nan,
                    'highest_close': reference_price,
                    'rank_streak': 1,
                    'bull_active': False,
                }
            else:
                register_starter_position(security, row, trade_index)
                log.info(
                    'V5.2正式调仓新试仓%s：排名=%d，突破参考=%.3f，ATR20=%.3f'
                    % (
                        security,
                        int(row['rank']),
                        float(row['prior_high60']),
                        float(row['atr20'])
                    )
                )
        elif starter_can_confirm(security, row):
            confirm_starter_position(security, row)


def is_ignition_candidate(row, efficiency_median):
    """判断合格候选是否同时具备前列排名、60日突破和较高方向效率。"""
    return (
        int(row['rank']) <= IGNITION_RANK_LIMIT
        and float(row['last_close']) >= float(row['prior_high60'])
        and float(row['efficiency60']) >= efficiency_median
    )


def get_full_slot_weight(row):
    """沿用V5波动率缩放规则计算单只ETF的完整风险槽位。"""
    volatility = float(row['vol60'])
    scale = min(
        1.0,
        TARGET_ASSET_VOLATILITY / max(volatility, 1e-6)
    )
    scale = max(MIN_VOLATILITY_SCALE, scale)
    return RISK_SLOT_WEIGHT * scale


def run_ignition_scan(context, trade_index, scored, returns_map, excluded):
    """在非正式调仓的5日扫描点确认试仓，并只向空闲槽位加入新点火ETF。"""
    excluded = excluded or set()
    if scored is None or scored.empty:
        log.info('V5.2点火扫描：市场状态=%s，无合格候选' % g.market_state)
        return

    metrics = scored.set_index('code')
    current_holdings = [
        security for security in context.portfolio.positions
        if security != SAFE_ASSET and security not in excluded
    ]
    confirmed_now = []

    # 先确认已有试仓。只有本次仍在前五且从点火价走出一个入场ATR，才允许
    # 补到30%。尚未走出足够利润垫的标的继续保持半仓，不会被强制卖出。
    for security in current_holdings:
        if security not in metrics.index:
            continue
        row = metrics.loc[security]
        if starter_can_confirm(security, row):
            confirm_starter_position(security, row)
            confirmed_now.append(security)

    selected_for_correlation = list(current_holdings)
    selected_drivers = {
        g.definition_map[security]['driver']
        for security in current_holdings
        if security in g.definition_map
    }
    available_slots = max(
        0,
        MAX_RISK_HOLDINGS - len(current_holdings)
    )
    efficiency_median = float(scored['efficiency60'].median())
    additions = []

    # 周度扫描不替换持仓，只在确有空闲槽位时按排名顺序加入局部牛市点火者。
    if available_slots > 0:
        for _, row in scored.iterrows():
            security = row['code']
            if security in selected_for_correlation or security in excluded:
                continue
            if not is_ignition_candidate(row, efficiency_median):
                continue
            driver = g.definition_map[security]['driver']
            if driver in selected_drivers:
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
            if len(additions) >= available_slots:
                break

    if not confirmed_now and not additions:
        log.info(
            'V5.2点火扫描：市场状态=%s，持仓=%s，无新增点火或试仓确认'
            % (g.market_state, current_holdings)
        )
        return

    # 未发生阶段变化的旧持仓保持当前市值，避免5日扫描带来无意义的再平衡；
    # 只有刚确认的试仓调整到完整槽位，新点火者建立半个槽位。
    target_weights = build_ignition_target_weights(
        context=context,
        scored=scored,
        additions=additions,
        confirmed_now=confirmed_now
    )
    execute_target_portfolio(
        context,
        target_weights,
        'V5.2局部牛市扫描：确认=%s，点火=%s'
        % (confirmed_now, additions)
    )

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
        'V5.2点火扫描完成：确认=%s，新增=%s，目标权重=%s，点火详情=%s'
        % (
            confirmed_now,
            additions,
            {
                security: round(weight, 4)
                for security, weight in target_weights.items()
            },
            detail
        )
    )


def build_ignition_target_weights(context, scored, additions, confirmed_now):
    """构造周度扫描目标：旧仓不动、确认仓补足、新点火半仓、余量进货币ETF。"""
    metrics = scored.set_index('code')
    total_value = context.portfolio.total_value
    target = {}

    for security in context.portfolio.positions:
        if security == SAFE_ASSET:
            continue
        current_value = context.portfolio.positions[security].value
        current_weight = (
            current_value / total_value if total_value > 0 else 0.0
        )
        if security in confirmed_now and security in metrics.index:
            current_weight = get_full_slot_weight(metrics.loc[security])
        target[security] = current_weight

    for security in additions:
        if security not in metrics.index:
            continue
        full_weight = get_full_slot_weight(metrics.loc[security])
        target[security] = full_weight * STARTER_WEIGHT_RATIO

    # 聚宽研究环境可能注入同名sum接口，不能依赖Python内置sum处理dict_values；
    # 使用显式浮点累加，保证回测和实盘运行环境行为一致。
    risk_weight = 0.0
    for weight in target.values():
        risk_weight += float(weight)
    safe_weight = max(0.0, MAX_TOTAL_EXPOSURE - risk_weight)
    if safe_weight > 0:
        target[SAFE_ASSET] = safe_weight
    return target

def select_with_buffer_and_correlation(
    context,
    scored,
    returns_map,
    excluded=None
):
    """优先检查前五名原持仓，再按排名选出最多三只低相关风险资产。"""
    if scored is None or scored.empty:
        return []

    excluded = excluded or set()
    rank_map = dict(zip(scored['code'], scored['rank']))
    current_holdings = [
        security for security in context.portfolio.positions
        if security != SAFE_ASSET
    ]
    buffered_holdings = sorted(
        [
            security for security in current_holdings
            if security in rank_map
            and rank_map[security] <= HOLD_RANK_BUFFER
            and security not in excluded
        ],
        key=lambda security: rank_map[security]
    )

    candidates = buffered_holdings + scored['code'].tolist()
    selected = []
    selected_drivers = set()
    for security in candidates:
        if security in selected or security in excluded:
            continue
        # 相关系数会受最近60日短样本影响。同属一个经济驱动的ETF即使样本相关性
        # 暂时低于阈值，也不应同时占用多个风险槽位，例如有色与稀有金属、
        # 半导体与人工智能。该约束提升组合的真实经济分散度。
        driver = g.definition_map[security]['driver']
        if driver in selected_drivers:
            continue
        if correlation_is_acceptable(security, selected, returns_map):
            selected.append(security)
            selected_drivers.add(driver)
        if len(selected) >= MAX_RISK_HOLDINGS:
            break
    return selected


def correlation_is_acceptable(candidate, selected, returns_map):
    """检查候选与全部已选资产最近60日收益相关性是否低于上限。"""
    for held in selected:
        if candidate not in returns_map or held not in returns_map:
            continue
        aligned = pd.concat(
            [returns_map[candidate], returns_map[held]],
            axis=1,
            join='inner'
        ).dropna()
        if len(aligned) < 40:
            continue
        correlation = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
        if (
            pd.notnull(correlation)
            and correlation >= MAX_PAIR_CORRELATION
        ):
            return False
    return True


def build_target_weights(selected, scored, use_position_stages=False):
    """按波动率和试仓阶段分配风险槽位，全部空余权重进入货币ETF。"""
    target = {}
    if scored is None or scored.empty:
        return {SAFE_ASSET: MAX_TOTAL_EXPOSURE}

    metrics = scored.set_index('code')
    risk_weight = 0.0
    for security in selected:
        if security not in metrics.index:
            continue
        weight = get_full_slot_weight(metrics.loc[security])
        if use_position_stages:
            state = g.position_states.get(security, {})
            if state.get('stage') == 'starter':
                weight *= STARTER_WEIGHT_RATIO
        target[security] = weight
        risk_weight += weight

    safe_weight = max(0.0, MAX_TOTAL_EXPOSURE - risk_weight)
    if safe_weight > 0:
        target[SAFE_ASSET] = safe_weight
    return target


# ========================= 单标的与组合风控 =========================

def check_position_risk(context, trigger_time, allow_trend_exit):
    """检查硬止损，并让普通试仓与已确认局部牛市采用不同趋势退出。"""
    exited = set()
    holdings = [
        security for security in context.portfolio.positions
        if security != SAFE_ASSET
    ]
    if not holdings:
        return exited

    current_data = get_current_data()
    for security in holdings:
        snapshot = current_data[security]
        if snapshot.paused or pd.isnull(snapshot.last_price):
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
        last_close = None
        ma20 = None
        ma60 = None
        mom10 = None
        mom20 = None
        if allow_trend_exit:
            history = get_price(
                security,
                count=70,
                end_date=context.previous_date,
                frequency='1d',
                fields=['close', 'high', 'low']
            )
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
                    if state is not None:
                        previous_high = state.get('highest_close', last_close)
                        if pd.isnull(previous_high):
                            previous_high = last_close
                        state['highest_close'] = max(
                            float(previous_high),
                            float(last_close)
                        )

                    # 只有“已确认+从点火价至少上涨一个入场ATR”的持仓才启用较慢的
                    # 高点保护。旧实盘持仓或尚未证明自己的试仓继续执行普通MA20退出。
                    bull_active = False
                    if state is not None and state.get('stage') == 'confirmed':
                        entry_close = state.get('entry_signal_close', np.nan)
                        entry_atr = state.get('entry_atr', np.nan)
                        highest_close = state.get('highest_close', last_close)
                        if (
                            pd.notnull(entry_close)
                            and pd.notnull(entry_atr)
                            and entry_atr > 0
                            and highest_close >= (
                                entry_close
                                + BULL_ACTIVATION_ATR_MULTIPLE * entry_atr
                            )
                        ):
                            bull_active = True
                            if not state.get('bull_active', False):
                                state['bull_active'] = True
                                log.info(
                                    'V5.2局部牛市保护启动%s：点火价=%.3f，'
                                    '最高前收=%.3f，入场ATR=%.3f'
                                    % (
                                        security,
                                        float(entry_close),
                                        float(highest_close),
                                        float(entry_atr)
                                    )
                                )

                    if bull_active and pd.notnull(atr20) and atr20 > 0:
                        highest_close = float(state['highest_close'])
                        trailing_line = (
                            highest_close
                            - BULL_TRAILING_ATR_MULTIPLE * atr20
                        )
                        trailing_break = (
                            last_close < trailing_line and mom10 < 0
                        )
                        structural_break = (
                            last_close
                            < ma60 * (1.0 - POSITION_MA20_BUFFER)
                            and mom20 < 0
                        )
                        trend_break = trailing_break or structural_break
                        if trailing_break:
                            trend_reason = (
                                '确认牛市跌破最高前收减%.1fATR，最高=%.3f，'
                                '保护线=%.3f'
                                % (
                                    BULL_TRAILING_ATR_MULTIPLE,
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

        # 先登记退出再尝试下单，即使跌停无法成交，也禁止同日重新进入目标组合。
        exited.add(security)
        if security in g.position_states:
            g.position_states[security]['stage'] = 'exiting'
        if snapshot.last_price <= snapshot.low_limit:
            log.warn(
                '%s %s触发风险退出但当前跌停，暂时无法卖出'
                % (trigger_time, security)
            )
            continue

        reason = (
            '成本收益%.2f%%达到硬止损' % (cost_return * 100)
            if hard_stop
            else trend_reason
        )
        order = order_target(security, 0)
        log.warn(
            '%s 卖出%s，原因=%s，当前价=%.3f，委托=%s'
            % (
                trigger_time,
                security,
                reason,
                current_price,
                '已提交' if order is not None else '未生成'
            )
        )
    return exited


def check_portfolio_drawdown_stop(context, trade_index):
    """检查14:35组合净值高水位回撤，触发后转入货币ETF并设置冷静期。"""
    nav = context.portfolio.total_value
    risk_holdings = [
        security for security in context.portfolio.positions
        if security != SAFE_ASSET
    ]

    # 没有风险资产时旧高水位不再具有风险意义，直接从当前净值重新开始。
    if not risk_holdings:
        g.portfolio_high = nav
        return False

    g.portfolio_high = max(g.portfolio_high, nav)
    if g.portfolio_high <= 0:
        return False

    drawdown = nav / g.portfolio_high - 1.0
    if drawdown > -PORTFOLIO_DRAWDOWN_STOP:
        return False

    g.portfolio_lock_until = trade_index + PORTFOLIO_STOP_COOLDOWN
    g.portfolio_high = nav
    g.initial_rebalance_pending = False
    g.exited_today.update(risk_holdings)
    log.warn(
        '组合从14:35净值高点回撤%.2f%%，转入货币ETF并冷静%d个交易日'
        % (-drawdown * 100, PORTFOLIO_STOP_COOLDOWN)
    )
    execute_target_portfolio(
        context,
        {SAFE_ASSET: MAX_TOTAL_EXPOSURE},
        '组合回撤硬止损'
    )
    return True


# ========================= 委托执行 =========================

def execute_target_portfolio(context, target_weights, reason):
    """先处理全部减仓，再在没有受阻卖单时按目标权重加仓。"""
    target_weights = {
        security: max(0.0, float(weight))
        for security, weight in target_weights.items()
        if weight > 0
    }
    current_data = get_current_data()
    total_value = context.portfolio.total_value
    positions = context.portfolio.positions
    current_holdings = list(positions.keys())
    sell_blocked = False

    reductions = []
    increases = []
    all_codes = set(current_holdings) | set(target_weights.keys())
    for security in all_codes:
        current_value = (
            positions[security].value if security in positions else 0.0
        )
        target_value = total_value * target_weights.get(security, 0.0)
        if current_value > target_value:
            reductions.append((security, current_value, target_value))
        elif target_value > current_value:
            increases.append((security, current_value, target_value))

    # 减仓受阻时禁止所有新增仓位，避免理论仓位已下降而实际风险仍然叠加。
    for security, current_value, target_value in reductions:
        snapshot = current_data[security]
        if snapshot.paused or snapshot.last_price <= snapshot.low_limit:
            sell_blocked = True
            log.warn('%s减仓受阻，暂停本轮全部新增仓位' % security)
            continue
        submit_target_value(
            security,
            target_value,
            current_value,
            snapshot,
            reason
        )

    for security, current_value, target_value in increases:
        snapshot = current_data[security]
        if snapshot.paused or snapshot.last_price >= snapshot.high_limit:
            log.warn('%s停牌或涨停，跳过本轮新增仓位' % security)
            continue
        if sell_blocked:
            log.warn('%s因存在受阻卖单，跳过本轮新增仓位' % security)
            continue
        submit_target_value(
            security,
            target_value,
            current_value,
            snapshot,
            reason
        )


def submit_target_value(
    security,
    target_value,
    current_value,
    snapshot,
    reason
):
    """仅在市值差额足够覆盖固定金额和一手市值时提交目标市值委托。"""
    last_price = snapshot.last_price
    if pd.isnull(last_price) or last_price <= 0:
        return False

    value_gap = abs(target_value - current_value)
    effective_minimum = max(
        MIN_ORDER_VALUE,
        last_price * ETF_LOT_SIZE
    )
    if value_gap < effective_minimum:
        return False

    order = order_target_value(security, target_value)
    log.info(
        '调仓%s：当前市值=%.2f，目标市值=%.2f，原因=%s，委托=%s'
        % (
            security,
            current_value,
            target_value,
            reason,
            '已提交' if order is not None else '未生成'
        )
    )
    return order is not None


def log_rebalance_summary(scored, selected, target_weights, reasons):
    """输出紧凑的调仓审计信息，便于聚宽日志核对信号与实际目标。"""
    reason_text = '/'.join(reasons) if reasons else '正式调仓'
    if scored is None or scored.empty:
        log.info(
            'V5.2调仓：原因=%s，市场状态=%s，无合格风险资产，目标=%s'
            % (reason_text, g.market_state, target_weights)
        )
        return

    display_columns = [
        'code', 'name', 'rank', 'score', 'mom20', 'mom60',
        'mom120', 'vol60', 'trend_quality', 'efficiency60',
        'prior_high60'
    ]
    log.info(
        'V5.2调仓：原因=%s，市场状态=%s，选择=%s，阶段=%s，'
        '目标权重=%s\n候选前8名：\n%s'
        % (
            reason_text,
            g.market_state,
            selected,
            {
                security: g.position_states.get(
                    security, {}
                ).get('stage', 'unknown')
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

def asset(code, name, bucket, driver, domestic_risk):
    """创建一条候选ETF定义，集中管理经济主题和A股风险属性。"""
    return {
        'code': code,
        'name': name,
        'bucket': bucket,
        'driver': driver,
        'domestic_risk': domestic_risk,
    }


def get_asset_definitions():
    """返回跨市场ETF候选表；同一bucket在每个截面只保留最流动的代表。"""
    return [
        # -------------------- A股宽基 --------------------
        asset('510300.XSHG', '沪深300ETF', '沪深300', 'A股大盘', True),
        asset('159919.XSHE', '沪深300ETF深市', '沪深300', 'A股大盘', True),
        asset('510500.XSHG', '中证500ETF', '中证500', 'A股中盘', True),
        asset('159922.XSHE', '中证500ETF深市', '中证500', 'A股中盘', True),
        asset('512100.XSHG', '中证1000ETF', '中证1000', 'A股小盘', True),
        asset('159915.XSHE', '创业板ETF', '创业板', 'A股成长', True),
        asset('159949.XSHE', '创业板50ETF', '创业板50', 'A股成长', True),
        asset('588000.XSHG', '科创50ETF', '科创50', 'A股成长', True),
        asset('588080.XSHG', '科创板50ETF', '科创50', 'A股成长', True),

        # -------------------- 科技与高端制造 --------------------
        asset('512480.XSHG', '半导体ETF', '半导体', '科技成长', True),
        asset('159995.XSHE', '芯片ETF', '半导体', '科技成长', True),
        asset('159819.XSHE', '人工智能ETF', '人工智能', '科技成长', True),
        asset('515980.XSHG', '人工智能ETF沪市', '人工智能', '科技成长', True),
        asset('515880.XSHG', '通信ETF', '通信', '科技成长', True),
        asset('159869.XSHE', '游戏ETF', '游戏传媒', '科技成长', True),
        asset('512980.XSHG', '传媒ETF', '游戏传媒', '科技成长', True),
        asset('512660.XSHG', '军工ETF', '军工', '高端制造', True),
        asset('512710.XSHG', '军工龙头ETF', '军工', '高端制造', True),
        asset('562500.XSHG', '机器人ETF', '机器人', '高端制造', True),

        # -------------------- 新能源与周期资源 --------------------
        asset('516160.XSHG', '新能源ETF', '新能源', '新能源', True),
        asset('515030.XSHG', '新能源汽车ETF', '新能源汽车', '新能源', True),
        asset('515790.XSHG', '光伏ETF', '光伏', '新能源', True),
        asset('159755.XSHE', '电池ETF', '电池', '新能源', True),
        asset('512400.XSHG', '有色金属ETF', '有色金属', '周期资源', True),
        asset('562800.XSHG', '稀有金属ETF', '稀有金属', '周期资源', True),
        asset('515220.XSHG', '煤炭ETF', '煤炭', '周期资源', True),
        asset('159870.XSHE', '化工ETF', '化工', '周期资源', True),

        # -------------------- 金融、消费、医药与防御行业 --------------------
        asset('512800.XSHG', '银行ETF', '银行', '金融', True),
        asset('512880.XSHG', '证券ETF', '证券', '金融', True),
        asset('512200.XSHG', '房地产ETF', '房地产', '地产', True),
        asset('512690.XSHG', '酒ETF', '酒', '消费', True),
        asset('159928.XSHE', '消费ETF', '消费', '消费', True),
        asset('159865.XSHE', '养殖ETF', '养殖', '农业消费', True),
        asset('512010.XSHG', '医药ETF', '医药', '医药', True),
        asset('512170.XSHG', '医疗ETF', '医疗', '医药', True),
        asset('159992.XSHE', '创新药ETF', '创新药', '医药', True),
        asset('510880.XSHG', '红利ETF', '红利', 'A股防御', True),
        asset('512890.XSHG', '红利低波ETF', '红利低波', 'A股防御', True),
        asset('159611.XSHE', '电力ETF', '电力', 'A股防御', True),

        # -------------------- 港股 --------------------
        asset('510900.XSHG', '恒生中国企业ETF', '港股宽基', '港股', False),
        asset('513180.XSHG', '恒生科技ETF', '港股科技', '港股成长', False),
        asset('513090.XSHG', '香港证券ETF', '港股证券', '港股金融', False),
        asset('513120.XSHG', '港股创新药ETF', '港股创新药', '港股医药', False),

        # -------------------- 海外成熟市场 --------------------
        asset('513100.XSHG', '纳指ETF', '纳斯达克', '美国成长', False),
        asset('159941.XSHE', '纳指ETF深市', '纳斯达克', '美国成长', False),
        asset('513500.XSHG', '标普500ETF', '标普500', '美国大盘', False),
        asset('513520.XSHG', '日经ETF', '日本股票', '日本股票', False),
        asset('513030.XSHG', '德国ETF', '德国股票', '欧洲股票', False),

        # -------------------- 商品与可转债 --------------------
        asset('518880.XSHG', '黄金ETF', '黄金', '黄金', False),
        asset('159934.XSHE', '黄金ETF深市', '黄金', '黄金', False),
        asset('511380.XSHG', '可转债ETF', '可转债', '可转债', False),
    ]
