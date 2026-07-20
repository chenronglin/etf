import math
import numpy as np
import pandas as pd
from jqdata import *

# ============================================================
# 行业 ETF 轮动策略
# 核心原则：
# 1. 所有选池、趋势、动量信号只使用 context.previous_date
# 2. 成交时间只影响成交价格，不参与选股
# 3. 大盘风控采用“缓冲区 + 连续确认”，减少 60 日线附近反复清仓/买回
# 4. 只持有绝对趋势为正的 ETF；不足 3 只时保留现金
# 5. 成交额仅作为流动性门槛，不再把放量直接当成上涨信号
# 6. 增加持仓排名缓冲、相关性去重和组合级回撤保护
# ============================================================

# ================= 基础参数 =================
MAX_HOLD = 3
REBALANCE_INTERVAL = 15
INDEX_BENCHMARK = '000300.XSHG'
TRADE_TIME = '9:31'

# 目标总仓位：三只 ETF 各约 30%，保留约 10% 现金
TARGET_EXPOSURE = 0.90

# ETF 入池与流动性要求
MIN_LIST_TRADING_DAYS = 250
MIN_60D_MEDIAN_MONEY = 1.0e8

# 大盘风险状态：缓冲区与连续确认
MARKET_MA_DAYS = 60
MARKET_BUFFER = 0.005          # 距 MA60 上下 0.5% 视为噪声区
RISK_OFF_CONFIRM_DAYS = 2      # 清仓确认天数
RISK_ON_CONFIRM_DAYS = 2       # 恢复确认天数
RISK_COOLDOWN_DAYS = 2         # 恢复后冷静期，避免旧高点导致立即再次触发

# 组合与单标的紧急风控
PORTFOLIO_DRAWDOWN_STOP = 0.08  # 组合净值从高点回撤 触发组合级硬止损
PORTFOLIO_STOP_COOLDOWN = 5     # 组合级硬止损后冷静期，避免旧高点导致立即再次触发
POSITION_HARD_STOP = 0.08       # 单标的成本回撤 触发硬止损

# 排名缓冲与相关性约束
HOLD_RANK_BUFFER = 5           # 已持仓仍在前 5 名且趋势有效，可继续持有
MAX_PAIR_CORR = 0.85           # 最大允许的两只 ETF 60 日收益相关系数，超过则不同时持有

# ================= 初始化 =================
def initialize(context):
    set_benchmark(INDEX_BENCHMARK)
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    # ETF 交易成本必须按 fund 类型设置；费率请替换为自己的真实券商费率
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

    g.trade_day_index = 0
    g.last_rebalance_index = -REBALANCE_INTERVAL
    g.market_state = 'OFF'  # 初始先观察，满足连续恢复条件后再开仓
    g.risk_off_streak = 0
    g.risk_on_streak = 0
    g.cooldown_until_index = -1
    g.nav_high = context.portfolio.total_value
    g.etf_pool = get_industry_etfs()

    run_daily(daily_manage, time=TRADE_TIME)

    log.info(
        '策略 V2 初始化完成：ETF池=%d，只用前一交易日信号，交易时间=%s'
        % (len(g.etf_pool), TRADE_TIME)
    )


# ================= 每日总入口 =================
def daily_manage(context):
    g.trade_day_index += 1

    # 1. 组合级硬止损优先
    if check_portfolio_drawdown_stop(context):
        return

    # 2. 更新大盘风险状态
    switched_on = update_market_state(context)

    if g.market_state == 'OFF' or g.trade_day_index < g.cooldown_until_index:
        clear_all_positions(context, '大盘风险状态为 OFF 或处于冷静期')
        return

    # 3. 单标的紧急退出：不等待固定调仓周期
    exited = check_position_risk(context)

    # 4. 到期调仓；风险状态刚恢复时强制重新选 ETF
    due = (
        switched_on
        or g.trade_day_index - g.last_rebalance_index >= REBALANCE_INTERVAL
    )
    if not due:
        return

    scores, returns_map = calc_scores(context, g.etf_pool)

    if scores.empty:
        clear_all_positions(context, '没有 ETF 同时通过绝对趋势与流动性过滤')
        g.last_rebalance_index = g.trade_day_index
        return

    # 传入本 bar 已强制退出的标的，避免同一天把刚止损的 ETF 原价买回
    selected = select_with_buffer_and_correlation(
        context, scores, returns_map, exited
    )

    execute_trade(context, selected)
    g.last_rebalance_index = g.trade_day_index

    show_cols = ['etf', 'mom20', 'mom60', 'vol20', 'money60', 'score']
    log.info(
        '本次候选前8名：\n%s'
        % scores[show_cols].head(8).to_string(index=False)
    )


# ================= 组合级回撤保护 =================
def check_portfolio_drawdown_stop(context):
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
            g.trade_day_index + PORTFOLIO_STOP_COOLDOWN
        )
        # 防止旧高点导致恢复后立即再次触发
        g.nav_high = nav
        return True

    return False


# ================= 大盘风险状态机 =================
def get_market_snapshot(context):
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
    ma60_5d_ago = close.iloc[-(MARKET_MA_DAYS + 5):-5].mean()

    return {
        'close': last_close,
        'ma60': ma60,
        'ma60_5d_ago': ma60_5d_ago,
    }


def update_market_state(context):
    snapshot = get_market_snapshot(context)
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
                g.trade_day_index + RISK_COOLDOWN_DAYS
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
            and g.trade_day_index >= g.cooldown_until_index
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


# ================= 单标的每日风险退出 =================
def check_position_risk(context):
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

        # 一旦决定退出就记录下来；即使因停牌/跌停当天无法成交，
        # 也不允许后续调仓在同一天把它重新买回。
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


# ================= ETF 打分 =================
def calc_scores(context, etfs):
    records = []
    returns_map = {}

    trade_days = get_trade_days(
        end_date=context.previous_date,
        count=MIN_LIST_TRADING_DAYS
    )
    oldest_allowed_date = trade_days[0]

    for etf in etfs:
        info = get_security_info(etf)
        if info is None or info.start_date > oldest_allowed_date:
            continue

        price = get_price(
            etf,
            count=121,
            end_date=context.previous_date,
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

        # 核心改动：不再永远买“相对最强但绝对仍下跌”的 ETF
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

    df = pd.DataFrame(records)
    if df.empty:
        return df, returns_map

    # 成交量不再占 40% 权重；改成中短期动量 + 风险调整动量
    df['mom20_q'] = df['mom20'].rank(pct=True)
    df['mom60_q'] = df['mom60'].rank(pct=True)
    df['risk_q'] = df['risk_adj'].rank(pct=True)

    df['score'] = (
        0.45 * df['mom20_q']
        + 0.35 * df['mom60_q']
        + 0.20 * df['risk_q']
    )

    df = df.sort_values(
        ['score', 'mom20', 'mom60'],
        ascending=False
    ).reset_index(drop=True)

    df['rank'] = np.arange(1, len(df) + 1)
    return df, returns_map


# ================= 排名缓冲与相关性去重 =================
def correlation_ok(candidate, selected, returns_map):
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


def select_with_buffer_and_correlation(context, scores, returns_map, exclude=None):
    exclude = exclude or set()
    current_holdings = list(context.portfolio.positions.keys())
    rank_map = dict(zip(scores['etf'], scores['rank']))

    # 已持仓若仍在前 5 名，优先保留，避免第 3/4 名微小波动导致频繁换手；
    # 但本 bar 刚触发退出的标的不再保留。
    keep = [
        etf for etf in current_holdings
        if etf in rank_map
        and rank_map[etf] <= HOLD_RANK_BUFFER
        and etf not in exclude
    ]
    keep = sorted(keep, key=lambda x: rank_map[x])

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


# ================= 交易执行 =================
def execute_trade(context, selected):
    # 对目标列表去重，并再次限制最大持仓数量。
    # 即使上游选股函数未来发生调整，也不会因重复标的或超额标的破坏仓位上限。
    selected = list(dict.fromkeys(selected))[:MAX_HOLD]

    current_data = get_current_data()
    current_holdings = list(context.portfolio.positions.keys())
    sell_blocked = False

    # 先卖出不在目标名单中的 ETF，并记录是否存在无法退出的旧持仓。
    # 若旧持仓因停牌或跌停无法卖出，后续禁止买入或加仓，避免组合总仓位失控。
    for etf in current_holdings:
        if etf in selected:
            continue

        data = current_data[etf]
        if data.paused or data.last_price <= data.low_limit:
            sell_blocked = True
            log.warn('%s 应卖出，但停牌或跌停，禁止新增仓位' % etf)
            continue

        order_target(etf, 0)

    # 固定仓位槽：TARGET_EXPOSURE=90%、MAX_HOLD=3 时，
    # 每只 ETF 的目标仓位固定为组合净值的 30%。当合格标的不足三只时，
    # 不把空余槽位分配给其他标的，而是保留对应现金以主动降低风险敞口。
    per_slot_weight = TARGET_EXPOSURE / MAX_HOLD
    per_slot_value = context.portfolio.total_value * per_slot_weight
    positions = context.portfolio.positions

    # 使用当前持仓市值判断调仓方向，并把“减仓”与“加仓”分成两趟：
    # 先卖出释放现金，再买入，避免二者混在同一循环时因现金不足导致买单被截断。
    reduce_list = []
    increase_list = []
    for etf in selected:
        current_value = positions[etf].value if etf in positions else 0
        if current_value > per_slot_value:
            reduce_list.append(etf)
        else:
            increase_list.append(etf)

    # 第一趟：减仓（卖出，释放现金）。跌停通常无法卖出，跳过。
    for etf in reduce_list:
        data = current_data[etf]
        if data.paused:
            log.warn('%s 停牌，无法调整仓位' % etf)
            continue
        if data.last_price <= data.low_limit:
            log.warn('%s 跌停，无法减仓' % etf)
            continue
        order_target_value(etf, per_slot_value)

    # 第二趟：加仓/买入（现金已尽量释放）。涨停无法买入；
    # 且存在无法卖出的旧持仓时，不再扩大新的风险敞口。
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

    # 理论总目标仓位由实际目标数量决定：0/1/2/3 只分别对应
    # 0%/30%/60%/90% 仓位；受停牌、涨跌停等因素影响，实际仓位可能偏离该值。
    target_exposure = len(selected) * per_slot_weight
    log.info(
        '调仓目标=%s，合格数量=%d，'
        '单只目标仓位=%.1f%%，总目标仓位=%.1f%%，'
        '理论现金比例=%.1f%%'
        % (
            selected,
            len(selected),
            per_slot_weight * 100,
            target_exposure * 100,
            (1.0 - target_exposure) * 100
        )
    )


def clear_all_positions(context, reason):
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


# ================= 固定 ETF 池 =================
# 该池应在每季度开始前按“上市满250交易日、规模、成交额、费率、
# 跟踪稳定性”审核并固化；季度中不要根据行情临时增删。
def get_industry_etfs():
    return [
        # ================= 科技成长 =================
        '512480.XSHG',  # 半导体
        '512660.XSHG',  # 军工
        '562500.XSHG',  # 机器人
        '159819.XSHE',  # 人工智能/算力
        '159732.XSHE',  # 消费电子
        '515880.XSHG',  # 通信设备
        '159869.XSHE',  # 游戏
        '512980.XSHG',  # 传媒
        '513180.XSHG',  # 恒生科技

        # ================= 高端制造/新能源 =================
        '560280.XSHG',  # 工程机械
        '515030.XSHG',  # 新能源车
        '515790.XSHG',  # 光伏
        '159326.XSHE',  # 电网设备

        # ================= 周期资源/商品 =================
        '512400.XSHG',  # 有色金属
        '562800.XSHG',  # 稀有金属
        '515220.XSHG',  # 煤炭
        '159870.XSHE',  # 化工
        # '159981.XSHE',  # 能源化工期货
        '518880.XSHG',  # 黄金，替换159996家电

        # ================= 金融地产 =================
        '512800.XSHG',  # 银行
        '512880.XSHG',  # 券商
        '512200.XSHG',  # 房地产

        # ================= 消费农业 =================
        '512690.XSHG',  # 白酒
        '159928.XSHE',  # 消费
        '159865.XSHE',  # 畜牧养殖
        '159766.XSHE',  # 旅游

        # ================= 医疗医药 =================
        '512170.XSHG',  # A股医疗
        '159570.XSHE',  # 港股通创新药，注意是XSHE

        # ================= 防御/风格 =================
        '159611.XSHE',  # 电力
        '159201.XSHE',  # 自由现金流
    ]
