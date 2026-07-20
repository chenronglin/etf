import datetime
import math

import numpy as np
import pandas as pd
from jqdata import *


# ============================================================
# 行业 ETF 轮动策略 V1
#
# 本版本以 etf_rotation_strategy.py 的核心交易逻辑为基准，只针对回测起点
# 敏感性做两项尽可能小的修复，避免再次把策略改造成另一套逻辑：
#
# 1. 固定调仓日历
#    原策略从回测第一天开始累计十五个交易日，回测起点相差一天会让以后所有
#    调仓日期都相差一天。本版本从固定的市场交易日锚点计算绝对交易日序号，
#    同一个自然交易日在所有回测中始终具有相同调仓相位。
#
# 2. 重建初始大盘状态
#    原策略每次启动都把 market_state 强制设置为 OFF，忽略回测开始前已经形成的
#    MA60 状态。本版本在初始化时回放历史行情，恢复 ON/OFF、连续确认和冷静期，
#    防止仅仅因为回测从某一天开始就额外空仓若干天。
#
# 除以上两项外，核心逻辑恢复为原策略：
# - 只集中持有当前三只强势 ETF，每只目标权重约 30%。
# - 使用原来的 20/60 日动量和风险调整动量打分。
# - 新开仓必须同时通过 MA20、MA60、20 日和 60 日绝对趋势过滤。
# - 保留排名前五缓冲、全组合相关性去重和不足三只时留现金。
# - 保留沪深300 MA60 缓冲区、连续确认、风险冷静期和恢复后强制选股。
# - 保留组合 8% 回撤保护、单标的 8% 成本止损和 MA20 趋势退出。
# - 信号只使用 context.previous_date，当天行情只用于交易可执行性判断。
#
# 研究提示：固定相位消除的是“由回测首日人为产生的调仓漂移”，并不能保证任意
# 入市日期收益相同。应分别把 REBALANCE_PHASE 设置为 0 至 14，比较十五种固定
# 相位的收益分布；不能只选择历史收益最高的相位用于实盘。
# ============================================================


# ========================= 基础参数 =========================

MAX_HOLD = 3
REBALANCE_INTERVAL = 15

# 绝对交易日锚点必须是一个真实的 A 股交易日。2005-01-04 是该年首个交易日，
# 使用足够早的锚点可以覆盖当前行业 ETF 策略通常使用的全部回测区间。
CALENDAR_ANCHOR_DATE = datetime.date(2005, 1, 4)

# 固定调仓相位可以设置为 0 至 14。默认使用 0；做稳健性研究时应逐一回测全部相位。
REBALANCE_PHASE = 0

INDEX_BENCHMARK = '000300.XSHG'
TRADE_TIME = '9:31'

# 三只 ETF 各占约 30%，理论总风险仓位为 90%，保留约 10% 现金。
TARGET_EXPOSURE = 0.90

# ETF 上市年限与流动性门槛沿用原策略，避免把新上市和成交不足的品种纳入轮动。
MIN_LIST_TRADING_DAYS = 250
MIN_60D_MEDIAN_MONEY = 1.0e8

# 大盘风险状态沿用原策略的 MA60 缓冲、连续确认和冷静期参数。
MARKET_MA_DAYS = 60
MARKET_BUFFER = 0.005
RISK_OFF_CONFIRM_DAYS = 2
RISK_ON_CONFIRM_DAYS = 2
RISK_COOLDOWN_DAYS = 2

# 初始化时回放较长历史，以便状态机从统一的历史起点逐步收敛。
# 五百个有效状态观测约等于两年，通常足以覆盖多个 ON/OFF 切换周期。
MARKET_STATE_REPLAY_OBSERVATIONS = 500

# 组合与单标的风控完全恢复原策略参数。
PORTFOLIO_DRAWDOWN_STOP = 0.08
PORTFOLIO_STOP_COOLDOWN = 5
POSITION_HARD_STOP = 0.08

# 已持仓仍在前五名时允许继续持有；三只最终持仓之间执行全组合相关性约束。
HOLD_RANK_BUFFER = 5
MAX_PAIR_CORR = 0.85


# ========================= 初始化 =========================

def initialize(context):
    """初始化交易环境，并从历史行情恢复大盘风险状态。"""
    set_benchmark(INDEX_BENCHMARK)
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    # 为了让新旧策略可以在同一口径下比较，这里恢复原策略的基金交易成本设置，
    # 不额外引入新版本曾使用的 0.10% 滑点和 10:00 成交时间。
    # 完成策略结构对比后，应再单独进行滑点压力测试，避免混淆逻辑收益与交易成本。
    set_order_cost(
        OrderCost(
            open_tax=0,
            close_tax=0,
            open_commission=0.0002,
            close_commission=0.0002,
            close_today_commission=0,
            min_commission=5
        ),
        type='fund'
    )

    g.etf_pool = get_industry_etfs()
    g.nav_high = context.portfolio.total_value

    # 这些变量会在历史状态回放函数中被覆盖。先设置安全默认值，确保数据不足时
    # 策略保持 OFF，而不是在无法判断市场状态时直接开仓。
    g.market_state = 'OFF'
    g.risk_off_streak = 0
    g.risk_on_streak = 0
    g.cooldown_until_index = -1
    g.last_market_signal_date = None

    current_trade_index = get_absolute_trade_index(context.current_dt.date())
    if current_trade_index is None:
        current_trade_index = -1

    initialize_market_state(context, current_trade_index)

    # 如果历史回放表明策略在启动日前已经处于 ON，首次交易日需要立即建立组合，
    # 否则仍可能因为距离下一个固定调仓日尚有十几天而产生新的起点空仓偏差。
    g.initial_rebalance_pending = (g.market_state == 'ON')

    run_daily(daily_manage, time=TRADE_TIME)

    log.info(
        '策略 V1 初始化完成：ETF池=%d，固定相位=%d，大盘初始状态=%s，交易时间=%s'
        % (
            len(g.etf_pool),
            REBALANCE_PHASE,
            g.market_state,
            TRADE_TIME
        )
    )


# ========================= 每日总入口 =========================

def daily_manage(context):
    """按原策略顺序执行组合止损、大盘状态、单标的退出和到期调仓。"""
    absolute_trade_index = get_absolute_trade_index(
        context.current_dt.date()
    )
    if absolute_trade_index is None:
        log.warn('无法取得固定交易日序号，本日不执行交易')
        return

    # 组合级回撤保护优先级最高。触发后当天直接结束，不再更新市场状态或买入。
    if check_portfolio_drawdown_stop(context, absolute_trade_index):
        return

    # 大盘状态更新只使用前一交易日的沪深300数据。初始化已经处理过首日的
    # previous_date，因此函数内部会跳过重复信号，避免同一个收盘条件累计两次。
    switched_on = update_market_state(
        context,
        absolute_trade_index
    )

    if (
        g.market_state == 'OFF'
        or absolute_trade_index < g.cooldown_until_index
    ):
        clear_all_positions(context, '大盘风险状态为 OFF 或处于冷静期')
        g.initial_rebalance_pending = False
        return

    # 单标的风险退出每天执行，不需要等待十五日固定调仓日。
    exited = check_position_risk(context)

    # 固定调仓日不再依赖回测第一天。大盘刚恢复 ON 或历史回放后首次启动时，
    # 仍然立即选股，以免风险状态已经允许持仓却长期空仓。
    due = (
        switched_on
        or g.initial_rebalance_pending
        or is_fixed_rebalance_day(absolute_trade_index)
    )
    if not due:
        return

    scores, returns_map = calc_scores(
        context.previous_date,
        g.etf_pool
    )

    if scores.empty:
        clear_all_positions(
            context,
            '没有 ETF 同时通过绝对趋势与流动性过滤'
        )
        g.initial_rebalance_pending = False
        return

    # 本日刚触发单标的退出的 ETF 不允许立即买回；其余持仓继续使用原来的
    # 前五名排名缓冲，并在最终三只持仓层面执行相关性去重。
    selected = select_with_buffer_and_correlation(
        context,
        scores,
        returns_map,
        exited
    )

    execute_trade(context, selected)
    g.initial_rebalance_pending = False

    show_cols = ['etf', 'mom20', 'mom60', 'vol20', 'money60', 'score']
    log.info(
        '本次候选前8名：\n%s'
        % scores[show_cols].head(8).to_string(index=False)
    )


# ========================= 固定交易日历 =========================

def normalize_date(value):
    """把聚宽可能返回的 date、datetime 或 Timestamp 统一转换为 date。"""
    if value is None or pd.isnull(value):
        return None
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    return pd.Timestamp(value).date()


def get_absolute_trade_index(trade_date):
    """返回指定日期相对固定锚点的绝对交易日序号。"""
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


def is_fixed_rebalance_day(absolute_trade_index):
    """判断当前绝对交易日是否属于配置的十五日固定调仓相位。"""
    if absolute_trade_index is None or absolute_trade_index < REBALANCE_PHASE:
        return False
    return (
        (absolute_trade_index - REBALANCE_PHASE) % REBALANCE_INTERVAL == 0
    )


# ========================= 初始大盘状态回放 =========================

def initialize_market_state(context, current_trade_index):
    """回放历史沪深300收盘数据，恢复原MA60状态机在启动日前的状态。"""
    count = (
        MARKET_STATE_REPLAY_OBSERVATIONS
        + MARKET_MA_DAYS
        + 5
    )
    hist = get_price(
        INDEX_BENCHMARK,
        count=count,
        end_date=context.previous_date,
        frequency='1d',
        fields=['close']
    )

    if hist is None or len(hist) < MARKET_MA_DAYS + 5:
        log.warn('初始化大盘历史数据不足，风险状态保持 OFF')
        g.last_market_signal_date = normalize_date(context.previous_date)
        return

    close = hist['close'].astype(float)
    if close.isnull().any():
        close = close.dropna()
    if len(close) < MARKET_MA_DAYS + 5:
        log.warn('初始化大盘有效收盘数据不足，风险状态保持 OFF')
        g.last_market_signal_date = normalize_date(context.previous_date)
        return

    state = 'OFF'
    risk_off_streak = 0
    risk_on_streak = 0
    local_cooldown_until = -1
    local_index = -1

    # i 表示当前被回放的信号日。计算 MA60 五日前数值时，使用截至 i-5 的
    # 六十个收盘价，与实时 get_market_snapshot 的切片定义保持一致。
    for i in range(MARKET_MA_DAYS + 4, len(close)):
        local_index += 1
        last_close = close.iloc[i]
        ma60 = close.iloc[i - MARKET_MA_DAYS + 1:i + 1].mean()
        ma60_5d_ago = close.iloc[
            i - MARKET_MA_DAYS - 4:i - 4
        ].mean()

        risk_off_condition = (
            last_close < ma60 * (1.0 - MARKET_BUFFER)
        )
        risk_on_condition = (
            last_close > ma60 * (1.0 + MARKET_BUFFER)
            and ma60 > ma60_5d_ago
        )

        if state == 'ON':
            risk_on_streak = 0
            if risk_off_condition:
                risk_off_streak += 1
            else:
                risk_off_streak = 0

            if risk_off_streak >= RISK_OFF_CONFIRM_DAYS:
                state = 'OFF'
                local_cooldown_until = max(
                    local_cooldown_until,
                    local_index + RISK_COOLDOWN_DAYS
                )
                risk_off_streak = 0
        else:
            risk_off_streak = 0
            if risk_on_condition:
                risk_on_streak += 1
            else:
                risk_on_streak = 0

            if (
                risk_on_streak >= RISK_ON_CONFIRM_DAYS
                and local_index >= local_cooldown_until
            ):
                state = 'ON'
                risk_on_streak = 0

    # 历史回放的最后一个信号会在策略首个交易日开盘时生效，因此把尚未结束的
    # 冷静期按剩余交易日映射到当前绝对交易日序号。
    cooldown_remaining = max(
        0,
        local_cooldown_until - local_index
    )

    g.market_state = state
    g.risk_off_streak = risk_off_streak
    g.risk_on_streak = risk_on_streak
    g.cooldown_until_index = current_trade_index + cooldown_remaining
    g.last_market_signal_date = normalize_date(context.previous_date)

    log.info(
        '历史大盘状态恢复完成：状态=%s，OFF连续=%d，ON连续=%d，冷静剩余=%d日'
        % (
            g.market_state,
            g.risk_off_streak,
            g.risk_on_streak,
            cooldown_remaining
        )
    )


# ========================= 组合级回撤保护 =========================

def check_portfolio_drawdown_stop(context, absolute_trade_index):
    """检查组合从本轮净值高点的回撤，达到8%时清仓并进入冷静期。"""
    nav = context.portfolio.total_value
    g.nav_high = max(g.nav_high, nav)

    if g.nav_high <= 0:
        return False

    drawdown = nav / g.nav_high - 1.0

    if drawdown <= -PORTFOLIO_DRAWDOWN_STOP:
        log.warn(
            '组合从净值高点回撤 %.2f%%，触发组合硬止损，冷静 %d 个交易日'
            % (-drawdown * 100, PORTFOLIO_STOP_COOLDOWN)
        )
        clear_all_positions(context, '组合回撤硬止损')
        g.market_state = 'OFF'
        g.risk_off_streak = 0
        g.risk_on_streak = 0
        g.cooldown_until_index = (
            absolute_trade_index + PORTFOLIO_STOP_COOLDOWN
        )
        g.initial_rebalance_pending = False

        # 止损后从当前净值重新建立高水位，避免旧高点让恢复后的组合立即再次止损。
        g.nav_high = nav
        return True

    return False


# ========================= 大盘风险状态机 =========================

def get_market_snapshot(context):
    """读取截至前一交易日的沪深300收盘价、MA60及五日前MA60。"""
    count = MARKET_MA_DAYS + 10
    hist = get_price(
        INDEX_BENCHMARK,
        count=count,
        end_date=context.previous_date,
        frequency='1d',
        fields=['close']
    )

    if hist is None or len(hist) < MARKET_MA_DAYS + 5:
        return None

    close = hist['close'].astype(float)
    last_close = close.iloc[-1]
    ma60 = close.tail(MARKET_MA_DAYS).mean()
    ma60_5d_ago = close.iloc[
        -(MARKET_MA_DAYS + 5):-5
    ].mean()

    return {
        'close': last_close,
        'ma60': ma60,
        'ma60_5d_ago': ma60_5d_ago,
    }


def update_market_state(context, absolute_trade_index):
    """按原策略缓冲区和连续确认规则更新大盘ON/OFF状态。"""
    signal_date = normalize_date(context.previous_date)

    # 初始化回放已经处理了首个 previous_date，同一个收盘信号不能重复累计确认天数。
    if signal_date == g.last_market_signal_date:
        return False

    snapshot = get_market_snapshot(context)
    g.last_market_signal_date = signal_date

    if snapshot is None:
        log.warn('大盘数据不足，维持原风险状态：%s' % g.market_state)
        return False

    last_close = snapshot['close']
    ma60 = snapshot['ma60']
    ma60_5d_ago = snapshot['ma60_5d_ago']

    risk_off_condition = last_close < ma60 * (1.0 - MARKET_BUFFER)
    risk_on_condition = (
        last_close > ma60 * (1.0 + MARKET_BUFFER)
        and ma60 > ma60_5d_ago
    )

    switched_on = False

    if g.market_state == 'ON':
        g.risk_on_streak = 0
        if risk_off_condition:
            g.risk_off_streak += 1
        else:
            g.risk_off_streak = 0

        if g.risk_off_streak >= RISK_OFF_CONFIRM_DAYS:
            g.market_state = 'OFF'
            g.cooldown_until_index = max(
                g.cooldown_until_index,
                absolute_trade_index + RISK_COOLDOWN_DAYS
            )
            g.risk_off_streak = 0
            log.warn(
                '沪深300连续确认跌破 MA60 缓冲区，风险状态切换为 OFF；'
                'close=%.3f, ma60=%.3f'
                % (last_close, ma60)
            )
    else:
        g.risk_off_streak = 0
        if risk_on_condition:
            g.risk_on_streak += 1
        else:
            g.risk_on_streak = 0

        if (
            g.risk_on_streak >= RISK_ON_CONFIRM_DAYS
            and absolute_trade_index >= g.cooldown_until_index
        ):
            g.market_state = 'ON'
            g.risk_on_streak = 0
            g.nav_high = context.portfolio.total_value
            switched_on = True
            log.info(
                '沪深300连续确认站回 MA60 且均线向上，风险状态恢复为 ON；'
                'close=%.3f, ma60=%.3f'
                % (last_close, ma60)
            )

    return switched_on


# ========================= 单标的每日风险退出 =========================

def check_position_risk(context):
    """执行原策略的成本硬止损和MA20短趋势退出，并返回本日退出标的。"""
    exited = set()
    holdings = list(context.portfolio.positions.keys())
    if not holdings:
        return exited

    current_data = get_current_data()

    for etf in holdings:
        hist = get_price(
            etf,
            count=25,
            end_date=context.previous_date,
            frequency='1d',
            fields=['close']
        )

        if hist is None or len(hist) < 21:
            continue

        close = hist['close'].astype(float)
        last_close = close.iloc[-1]
        ma20 = close.tail(20).mean()
        mom10 = last_close / close.iloc[-11] - 1.0

        position = context.portfolio.positions[etf]
        cost_return = (
            last_close / position.avg_cost - 1.0
            if position.avg_cost > 0 else 0
        )

        hard_stop = cost_return <= -POSITION_HARD_STOP
        trend_break = last_close < ma20 * 0.995 and mom10 < 0

        if not (hard_stop or trend_break):
            continue

        # 先登记退出决定，即使当天因停牌或跌停无法成交，也不允许固定调仓逻辑
        # 在同一个交易日把这只 ETF 重新纳入目标组合。
        exited.add(etf)

        data = current_data[etf]
        if data.paused or data.last_price <= data.low_limit:
            log.warn('%s 触发退出，但当前停牌或跌停，未能下单' % etf)
            continue

        reason = (
            '成本硬止损 %.2f%%' % (cost_return * 100)
            if hard_stop
            else '跌破 MA20 且 10 日动量转负'
        )
        order_target(etf, 0)
        log.warn('%s 单标的退出：%s' % (etf, reason))

    return exited


# ========================= ETF 打分 =========================

def calc_scores(as_of_date, etfs):
    """按原策略在指定历史截面计算ETF趋势、动量、波动和横截面分数。"""
    as_of_date = normalize_date(as_of_date)
    records = []
    returns_map = {}

    trade_days = get_trade_days(
        end_date=as_of_date,
        count=MIN_LIST_TRADING_DAYS
    )
    if trade_days is None or len(trade_days) < MIN_LIST_TRADING_DAYS:
        return pd.DataFrame(), returns_map

    oldest_allowed_date = normalize_date(trade_days[0])

    for etf in etfs:
        info = get_security_info(etf)
        if info is None:
            continue

        start_date = normalize_date(info.start_date)
        end_date = normalize_date(info.end_date)
        if start_date is None or start_date > oldest_allowed_date:
            continue
        if end_date is not None and end_date < as_of_date:
            continue

        price = get_price(
            etf,
            count=121,
            end_date=as_of_date,
            frequency='1d',
            fields=['close', 'money', 'paused']
        )

        if price is None or len(price) < 121:
            continue
        if bool(price['paused'].iloc[-1]):
            continue

        close = price['close'].astype(float)
        money = price['money'].astype(float)

        if close.isnull().any() or close.iloc[-1] <= 0:
            continue

        last_close = close.iloc[-1]
        mom20 = last_close / close.iloc[-21] - 1.0
        mom60 = last_close / close.iloc[-61] - 1.0
        ma20 = close.tail(20).mean()
        ma60 = close.tail(60).mean()

        daily_returns = close.pct_change().dropna()
        vol20 = daily_returns.tail(20).std(ddof=1) * math.sqrt(252)
        money60 = money.tail(60).median()

        if pd.isnull(vol20) or pd.isnull(money60):
            continue

        # 恢复原策略的严格绝对趋势过滤。短、中期趋势必须同时为正，避免
        # “先选中短期已经转弱的ETF、再把其权重缩成零并留下空槽”的逻辑冲突。
        trend_ok = (
            last_close > ma20
            and last_close > ma60
            and mom20 > 0
            and mom60 > 0
        )

        if not trend_ok or money60 < MIN_60D_MEDIAN_MONEY:
            continue

        risk_adjusted_mom = mom20 / max(vol20, 1e-6)

        records.append({
            'etf': etf,
            'mom20': mom20,
            'mom60': mom60,
            'vol20': vol20,
            'money60': money60,
            'risk_adj': risk_adjusted_mom,
        })
        returns_map[etf] = daily_returns.tail(60)

    scores = pd.DataFrame(records)
    if scores.empty:
        return scores, returns_map

    # 完全恢复原策略的短中期动量权重，不再加入120日动量和60日风险调整项。
    scores['mom20_q'] = scores['mom20'].rank(pct=True)
    scores['mom60_q'] = scores['mom60'].rank(pct=True)
    scores['risk_q'] = scores['risk_adj'].rank(pct=True)

    scores['score'] = (
        0.45 * scores['mom20_q']
        + 0.35 * scores['mom60_q']
        + 0.20 * scores['risk_q']
    )

    scores = scores.sort_values(
        ['score', 'mom20', 'mom60'],
        ascending=False
    ).reset_index(drop=True)
    scores['rank'] = np.arange(1, len(scores) + 1)
    return scores, returns_map


# ========================= 排名缓冲与相关性去重 =========================

def correlation_ok(candidate, selected, returns_map):
    """检查候选ETF与全部已选ETF的六十日收益相关性。"""
    for held in selected:
        if candidate not in returns_map or held not in returns_map:
            continue

        pair = pd.concat(
            [returns_map[candidate], returns_map[held]],
            axis=1,
            join='inner'
        ).dropna()

        if len(pair) < 40:
            continue

        corr = pair.iloc[:, 0].corr(pair.iloc[:, 1])
        if pd.notnull(corr) and corr >= MAX_PAIR_CORR:
            return False

    return True


def select_with_buffer_and_correlation(
    context,
    scores,
    returns_map,
    exclude=None
):
    """保留仍在前五名的原持仓，并从当前排名中补足最多三只低相关ETF。"""
    exclude = exclude or set()
    current_holdings = list(context.portfolio.positions.keys())
    rank_map = dict(zip(scores['etf'], scores['rank']))

    keep = [
        etf for etf in current_holdings
        if etf in rank_map
        and rank_map[etf] <= HOLD_RANK_BUFFER
        and etf not in exclude
    ]
    keep = sorted(keep, key=lambda etf: rank_map[etf])

    candidates = keep + scores['etf'].tolist()
    selected = []

    for etf in candidates:
        if etf in selected or etf in exclude:
            continue
        if correlation_ok(etf, selected, returns_map):
            selected.append(etf)
        if len(selected) >= MAX_HOLD:
            break

    return selected


# ========================= 交易执行 =========================

def execute_trade(context, selected):
    """按原策略固定槽位权重，先卖出和减仓，再执行买入与加仓。"""
    selected = list(dict.fromkeys(selected))[:MAX_HOLD]

    current_data = get_current_data()
    current_holdings = list(context.portfolio.positions.keys())
    sell_blocked = False

    # 先卖出不在目标中的ETF。若旧持仓因停牌或跌停无法退出，本轮禁止扩大
    # 其余标的仓位，避免实际总风险超过理论上限。
    for etf in current_holdings:
        if etf in selected:
            continue

        data = current_data[etf]
        if data.paused or data.last_price <= data.low_limit:
            sell_blocked = True
            log.warn('%s 应卖出，但停牌或跌停，禁止新增仓位' % etf)
            continue

        order_target(etf, 0)

    # 三个固定槽位各占总净值30%。合格标的不足三只时，不把空槽权重重新分配，
    # 从而让组合在可选趋势不足时自然提高现金比例。
    per_slot_weight = TARGET_EXPOSURE / MAX_HOLD
    per_slot_value = context.portfolio.total_value * per_slot_weight
    positions = context.portfolio.positions

    reduce_list = []
    increase_list = []
    for etf in selected:
        current_value = positions[etf].value if etf in positions else 0
        if current_value > per_slot_value:
            reduce_list.append(etf)
        else:
            increase_list.append(etf)

    # 第一趟只做减仓以释放现金。停牌和跌停标的无法执行减仓，只能保留原仓位。
    for etf in reduce_list:
        data = current_data[etf]
        if data.paused:
            log.warn('%s 停牌，无法调整仓位' % etf)
            continue
        if data.last_price <= data.low_limit:
            log.warn('%s 跌停，无法减仓' % etf)
            continue
        order_target_value(etf, per_slot_value)

    # 第二趟执行买入和加仓。存在无法卖出的旧持仓时停止新增风险；涨停或停牌
    # 标的也不下无效买单，等待后续交易日重新处理。
    for etf in increase_list:
        data = current_data[etf]
        if data.paused:
            log.warn('%s 停牌，无法调整仓位' % etf)
            continue
        if data.last_price >= data.high_limit:
            log.warn('%s 涨停，无法买入或加仓' % etf)
            continue
        if sell_blocked:
            log.warn(
                '%s 因存在无法卖出的旧持仓，暂不买入或加仓'
                % etf
            )
            continue
        order_target_value(etf, per_slot_value)

    target_exposure = len(selected) * per_slot_weight
    log.info(
        '调仓目标=%s，合格数量=%d，单只目标仓位=%.1f%%，'
        '总目标仓位=%.1f%%，理论现金比例=%.1f%%'
        % (
            selected,
            len(selected),
            per_slot_weight * 100,
            target_exposure * 100,
            (1.0 - target_exposure) * 100
        )
    )


def clear_all_positions(context, reason):
    """清空所有可交易持仓；停牌或跌停标的保留并在后续交易日继续尝试。"""
    holdings = list(context.portfolio.positions.keys())
    if not holdings:
        return

    current_data = get_current_data()
    log.warn('执行清仓：%s；当前持仓=%s' % (reason, holdings))

    for etf in holdings:
        data = current_data[etf]
        if data.paused or data.last_price <= data.low_limit:
            log.warn('%s 无法立即卖出：停牌或跌停' % etf)
            continue
        order_target(etf, 0)


# ========================= 固定候选 ETF 池 =========================

def get_industry_etfs():
    """返回与原策略一致的候选ETF池，上市年限和历史流动性在评分时过滤。"""
    return [
        # -------------------- 科技成长 --------------------
        '512480.XSHG',  # 半导体 ETF
        '512660.XSHG',  # 军工 ETF
        '562500.XSHG',  # 机器人 ETF
        '159819.XSHE',  # 人工智能/算力 ETF
        '159732.XSHE',  # 消费电子 ETF
        '515880.XSHG',  # 通信设备 ETF
        '159869.XSHE',  # 游戏 ETF
        '512980.XSHG',  # 传媒 ETF
        '513180.XSHG',  # 恒生科技 ETF

        # -------------------- 高端制造与新能源 --------------------
        '560280.XSHG',  # 工程机械 ETF
        '515030.XSHG',  # 新能源车 ETF
        '515790.XSHG',  # 光伏 ETF
        '159326.XSHE',  # 电网设备 ETF

        # -------------------- 周期资源与商品 --------------------
        '512400.XSHG',  # 有色金属 ETF
        '562800.XSHG',  # 稀有金属 ETF
        '515220.XSHG',  # 煤炭 ETF
        '159870.XSHE',  # 化工 ETF
        '518880.XSHG',  # 黄金 ETF

        # -------------------- 金融地产 --------------------
        '512800.XSHG',  # 银行 ETF
        '512880.XSHG',  # 券商 ETF
        '512200.XSHG',  # 房地产 ETF

        # -------------------- 消费农业 --------------------
        '512690.XSHG',  # 白酒 ETF
        '159928.XSHE',  # 消费 ETF
        '159865.XSHE',  # 畜牧养殖 ETF
        '159766.XSHE',  # 旅游 ETF

        # -------------------- 医疗医药 --------------------
        '512170.XSHG',  # A股医疗 ETF
        '159570.XSHE',  # 港股通创新药 ETF

        # -------------------- 防御与风格 --------------------
        '159611.XSHE',  # 电力 ETF
        '159201.XSHE',  # 自由现金流 ETF
    ]
