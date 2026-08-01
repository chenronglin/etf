import datetime
import math

import numpy as np
import pandas as pd
from jqdata import *


# ============================================================
# 行业与跨资产 ETF 轮动策略 V5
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

# 最多三个风险槽位，每个槽位基础权重30%，组合目标总仓位为98%。
# 未被风险资产占用的目标权重由货币ETF承接，保留2%现金处理佣金与价格波动。
MAX_RISK_HOLDINGS = 3
RISK_SLOT_WEIGHT = 0.30
MAX_TOTAL_EXPOSURE = 0.98
SAFE_ASSET = '511880.XSHG'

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

    run_daily(morning_risk_manage, time=MORNING_RISK_TIME)
    run_daily(daily_manage, time=DECISION_TIME)

    log.info(
        'V5初始化完成：候选ETF=%d，只使用前收盘排名；市场状态=%s，'
        '固定调仓间隔=%d，单风险槽位=%.0f%%'
        % (
            len(g.universe),
            g.market_state,
            REBALANCE_INTERVAL,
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

    # 只有初始化、固定调仓、市场状态切换或组合锁定解除才重新进行横截面排名。
    due = (
        g.initial_rebalance_pending
        or is_fixed_rebalance_day(trade_index)
        or market_switched
        or lock_just_released
    )
    if not due:
        return

    scored, returns_map = calculate_ranked_candidates(
        context.previous_date
    )
    selected = select_with_buffer_and_correlation(
        context=context,
        scored=scored,
        returns_map=returns_map,
        excluded=g.exited_today
    )
    target_weights = build_target_weights(selected, scored)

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
    g.exited_today = set()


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
        fields=['close', 'money', 'paused'],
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
        money = security_rows['money'].astype(float).fillna(0)
        metrics = calculate_price_metrics(close, money)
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


def calculate_price_metrics(close, money):
    """计算单只ETF的趋势、波动率、流动性和无前视趋势质量。"""
    if len(close) < MIN_REQUIRED_BARS:
        return None

    close = close.tail(PRICE_HISTORY_COUNT)
    money = money.reindex(close.index).fillna(0)
    last_close = close.iloc[-1]
    mom20 = last_close / close.iloc[-21] - 1.0
    mom60 = last_close / close.iloc[-61] - 1.0
    mom120 = last_close / close.iloc[-121] - 1.0
    ma20 = close.tail(20).mean()
    ma60 = close.tail(60).mean()

    daily_returns = close.pct_change().dropna()
    vol60 = daily_returns.tail(60).std(ddof=1) * math.sqrt(252)
    money60 = money.tail(LIQUIDITY_LOOKBACK).median()
    if pd.isnull(vol60) or vol60 <= 0 or pd.isnull(money60):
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
        'vol60': vol60,
        'money60': money60,
        'risk_adjusted': risk_adjusted,
        'trend_quality': trend_quality,
    }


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


def build_target_weights(selected, scored):
    """为风险资产分配波动率缩放槽位，并把全部空余权重交给货币ETF。"""
    target = {}
    if scored is None or scored.empty:
        return {SAFE_ASSET: MAX_TOTAL_EXPOSURE}

    metrics = scored.set_index('code')
    risk_weight = 0.0
    for security in selected:
        if security not in metrics.index:
            continue
        volatility = float(metrics.loc[security, 'vol60'])
        scale = min(
            1.0,
            TARGET_ASSET_VOLATILITY / max(volatility, 1e-6)
        )
        scale = max(MIN_VOLATILITY_SCALE, scale)
        weight = RISK_SLOT_WEIGHT * scale
        target[security] = weight
        risk_weight += weight

    safe_weight = max(0.0, MAX_TOTAL_EXPOSURE - risk_weight)
    if safe_weight > 0:
        target[SAFE_ASSET] = safe_weight
    return target


# ========================= 单标的与组合风控 =========================

def check_position_risk(context, trigger_time, allow_trend_exit):
    """检查风险资产的盘中成本止损，并按开关检查前收盘MA20趋势退出。"""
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
        last_close = None
        ma20 = None
        mom10 = None
        if allow_trend_exit:
            history = get_price(
                security,
                count=25,
                end_date=context.previous_date,
                frequency='1d',
                fields=['close']
            )
            if history is not None and len(history) >= 21:
                close = history['close'].astype(float).dropna()
                if len(close) >= 21:
                    last_close = close.iloc[-1]
                    ma20 = close.tail(20).mean()
                    mom10 = last_close / close.iloc[-11] - 1.0
                    trend_break = (
                        last_close < ma20 * (1.0 - POSITION_MA20_BUFFER)
                        and mom10 < 0
                    )

        if not (hard_stop or trend_break):
            continue

        # 先登记退出再尝试下单，即使跌停无法成交，也禁止同日重新进入目标组合。
        exited.add(security)
        if snapshot.last_price <= snapshot.low_limit:
            log.warn(
                '%s %s触发风险退出但当前跌停，暂时无法卖出'
                % (trigger_time, security)
            )
            continue

        reason = (
            '成本收益%.2f%%达到硬止损' % (cost_return * 100)
            if hard_stop
            else '前收盘跌破MA20缓冲且10日动量为负'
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
            'V5调仓：原因=%s，市场状态=%s，无合格风险资产，目标=%s'
            % (reason_text, g.market_state, target_weights)
        )
        return

    display_columns = [
        'code', 'name', 'rank', 'score', 'mom20', 'mom60',
        'mom120', 'vol60', 'money60', 'trend_quality'
    ]
    log.info(
        'V5调仓：原因=%s，市场状态=%s，选择=%s，目标权重=%s\n候选前8名：\n%s'
        % (
            reason_text,
            g.market_state,
            selected,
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
