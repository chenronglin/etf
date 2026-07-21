"""通过 AkShare 获取 ETF 行情，并生成日、周、月 K 线图片。"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

# 服务器或定时任务通常没有图形桌面，因此必须在导入 pyplot/mplfinance 前使用
# 非交互式后端。这样保存图片时不会依赖本机窗口系统。
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
import akshare as ak
from curl_cffi.requests import Session
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter


SHANGHAI_TIMEZONE = ZoneInfo("Asia/Shanghai")

# 主图均线颜色固定下来，便于在日、周、月三张图之间快速比较。
MA_COLORS = {
    5: "#2563EB",
    10: "#D946EF",
    20: "#6B7280",
    30: "#9F1239",
    60: "#15803D",
}


@dataclass(frozen=True)
class PeriodConfig:
    """描述一种 K 线周期的本地聚合规则和绘图范围。"""

    file_name: str
    resample_rule: str | None
    display_name: str
    display_years: int
    required_years: int
    date_format: str


# 展示范围特意比最低要求多一年：日线约 2 年、周线约 4 年、月线约 6 年，
# 从而明确满足日线 1 年以上、周线 3 年以上、月线 5 年以上的要求。周线以
# 周五为周期边界，月线以自然月为周期边界，实际索引使用周期内最后交易日。
PERIODS = (
    PeriodConfig("d.png", None, "日", 2, 1, "%Y-%m-%d"),
    PeriodConfig("w.png", "W-FRI", "周", 4, 3, "%Y-%m"),
    PeriodConfig("m.png", "ME", "月", 6, 5, "%Y-%m"),
)

# 新浪日行情接口一次返回完整历史。截取最近 12 年既能覆盖月线 6 年展示区间，
# 也为月线 MA60 额外保留约 6 年预热数据，同时避免处理无关的过早历史。
DATA_LOOKBACK_YEARS = 12

# fund_etf_hist_sina 返回小写英文列名；后续绘图统一使用 mplfinance 常见字段名。
SINA_COLUMN_MAPPING = {
    "date": "Date",
    "open": "Open",
    "close": "Close",
    "high": "High",
    "low": "Low",
    "volume": "Volume",
}


def parse_arguments() -> argparse.Namespace:
    """解析命令行参数，只接受一个六位基金代码。"""

    parser = argparse.ArgumentParser(
        description="获取指定 ETF 的行情，并在 lines 目录生成日、周、月 K 线图。"
    )
    parser.add_argument("code", help="六位基金代码，例如：510300")
    return parser.parse_args()


def validate_code(code: str) -> str:
    """校验基金代码，避免把无效内容拼进网络请求。"""

    normalized_code = code.strip()
    if not re.fullmatch(r"\d{6}", normalized_code):
        raise ValueError("基金代码必须是六位数字，例如：510300")
    return normalized_code


def get_sina_symbol(code: str) -> str:
    """把六位证券代码转换为新浪接口要求的带市场前缀代码。"""

    # 沪市 ETF 通常以 5 开头；同时兼容沪市股票及其他沪市证券代码。其余常见
    # ETF 和股票代码按深市处理，与程序原先的沪深市场判断规则保持一致。
    market_prefix = "sh" if code.startswith(("5", "6", "9")) else "sz"
    return f"{market_prefix}{code}"


def add_derived_market_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """根据 OHLCV 补齐原新浪接口未提供的辅助行情字段。"""

    result = frame.copy()
    previous_close = result["Close"].shift(1).replace(0, pd.NA)
    result["Amount"] = float("nan")
    result["Amplitude"] = (result["High"] - result["Low"]) / previous_close * 100
    result["PctChange"] = result["Close"].pct_change(fill_method=None) * 100
    result["Change"] = result["Close"].diff()
    result["Turnover"] = float("nan")
    return result


def fetch_daily_kline_data(
    direct_session: Session,
    code: str,
    retry_count: int = 3,
) -> tuple[str, pd.DataFrame]:
    """通过 AkShare 新浪接口获取 ETF 日行情并转换为统一格式。"""

    # 额外增加 7 天用于覆盖闰年与日期边界；接口本身返回完整历史，日期截取在
    # 成功解析后本地完成，因此不会改变 AkShare 的请求参数和解码流程。
    lookback_days = int(DATA_LOOKBACK_YEARS * 365.25) + 7
    begin_date = datetime.now(SHANGHAI_TIMEZONE) - timedelta(days=lookback_days)
    sina_symbol = get_sina_symbol(code)

    raw_frame: pd.DataFrame | None = None
    last_error: Exception | None = None
    for attempt in range(1, retry_count + 1):
        try:
            # fund_etf_hist_sina 内部没有暴露 Session 参数。这里仅在单次调用
            # 期间注入可用的 Chrome 指纹直连会话，让 AkShare 继续负责请求地址、
            # JavaScript 解码和 DataFrame 构造；离开 with 后补丁会立即还原。
            with patch(
                "akshare.fund.fund_etf_sina.requests.get", direct_session.get
            ):
                raw_frame = ak.fund_etf_hist_sina(symbol=sina_symbol)
            break
        except Exception as error:
            # AkShare 对底层 requests、JSON 解析和字段异常没有统一的公开异常
            # 基类，因此只在第三方库调用边界捕获 Exception，并保留最后一次原因。
            last_error = error
            if attempt < retry_count:
                time.sleep(attempt * 1.5)

    if raw_frame is None:
        raise RuntimeError(
            f"AkShare 新浪接口获取基金 {code} 日K线失败：{last_error}"
        ) from last_error
    if raw_frame.empty:
        raise RuntimeError(f"AkShare 新浪接口未返回基金 {code} 的日K线数据")

    missing_columns = set(SINA_COLUMN_MAPPING).difference(raw_frame.columns)
    if missing_columns:
        missing_text = "、".join(sorted(missing_columns))
        raise RuntimeError(f"AkShare 新浪日K线数据缺少字段：{missing_text}")

    frame = raw_frame[list(SINA_COLUMN_MAPPING)].rename(
        columns=SINA_COLUMN_MAPPING
    )
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    numeric_columns = [column for column in frame.columns if column != "Date"]
    frame[numeric_columns] = frame[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    # 日期或 OHLCV 任一字段为空时，该行无法参与技术指标计算和 K 线绘制。
    frame = frame.dropna(
        subset=["Date", "Open", "Close", "High", "Low", "Volume"]
    ).set_index("Date")
    frame = frame.sort_index().loc[~frame.index.duplicated(keep="last")]
    frame = frame.loc[frame.index >= pd.Timestamp(begin_date.date())]
    if frame.empty:
        raise RuntimeError(f"基金 {code} 的新浪日K线数据无法解析")

    # fund_etf_hist_sina 不返回基金名称。这里使用代码作为稳定回退，避免仅为名称
    # 再调用实时行情接口，从而增加一次与图表生成无关的网络失败风险。
    return code, add_derived_market_columns(frame)


def aggregate_period_frame(
    daily_frame: pd.DataFrame, period: PeriodConfig
) -> pd.DataFrame:
    """把 AkShare 日行情按交易周或自然月聚合为标准 OHLCV。"""

    if period.resample_rule is None:
        return daily_frame.copy()

    source = daily_frame.copy()
    source["ActualDate"] = source.index
    aggregated = source.resample(period.resample_rule).agg(
        ActualDate=("ActualDate", "last"),
        Open=("Open", "first"),
        Close=("Close", "last"),
        High=("High", "max"),
        Low=("Low", "min"),
        Volume=("Volume", "sum"),
    )

    # resample 生成的是周五或月末标签；改用该周期最后实际交易日，避免节假日
    # 或未结束月份在图上显示未来日期。空周期没有 ActualDate，需要直接丢弃。
    aggregated = aggregated.dropna(
        subset=["ActualDate", "Open", "Close", "High", "Low", "Volume"]
    ).set_index("ActualDate")
    aggregated.index.name = "Date"
    return add_derived_market_columns(aggregated)


def select_display_range(frame: pd.DataFrame, period: PeriodConfig) -> pd.DataFrame:
    """从接口返回的数据中截取该周期计划展示的最近若干年。"""

    latest_date = frame.index.max()
    start_date = latest_date - pd.DateOffset(years=period.display_years)
    selected = frame.loc[frame.index >= start_date].copy()

    if selected.empty:
        raise RuntimeError(f"没有可用于绘制{period.display_name}K线的数据")
    return selected


def add_technical_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """计算五条均线、成交量均线以及标准 MACD(12, 26, 9)。"""

    result = frame.copy()

    # 均线全部使用收盘价；min_periods 等于窗口长度，避免样本不足时画出误导性均线。
    for window in MA_COLORS:
        result[f"MA{window}"] = result["Close"].rolling(
            window=window, min_periods=window
        ).mean()

    # 成交量区域额外绘制 5 期、10 期均量线，便于判断近期量能变化。
    result["VOL_MA5"] = result["Volume"].rolling(window=5, min_periods=5).mean()
    result["VOL_MA10"] = result["Volume"].rolling(window=10, min_periods=10).mean()

    # MACD 采用国内行情软件常见定义：DIF=EMA12-EMA26，DEA=DIF 的 EMA9，
    # 柱状图为 2*(DIF-DEA)。adjust=False 对应递推式指数移动平均。
    ema12 = result["Close"].ewm(span=12, adjust=False).mean()
    ema26 = result["Close"].ewm(span=26, adjust=False).mean()
    result["DIF"] = ema12 - ema26
    result["DEA"] = result["DIF"].ewm(span=9, adjust=False).mean()
    result["MACD"] = 2 * (result["DIF"] - result["DEA"])
    return result


def font_supports_required_chinese(font_path: Path) -> bool:
    """检查字体文件是否包含本图使用的核心中文字符。

    仅通过字体名称判断并不可靠：Matplotlib 找不到指定字体时会静默回退到
    DejaVu Sans，而该字体不包含中文。直接检查字符映射可以在绘图前排除这种情况。
    """

    required_characters = "基金名称代码当前价格时间均线指标不复权新浪日周月成交量含期万亿元"
    try:
        character_map = FT2Font(str(font_path)).get_charmap()
    except (OSError, RuntimeError):
        return False
    return all(ord(character) in character_map for character in required_characters)


def configure_chinese_font() -> tuple[str, Path]:
    """直接选择并验证中文字体文件，避免按字体家族和字重进行二次匹配。"""

    # 常见系统字体的固定路径用作字体缓存未收录时的后备方案。macOS 上优先使用
    # 简体中文黑体；后续路径兼容 Windows 和常见 Linux 发行版。直接使用文件路径
    # 可以避免 PingFang 只有 300 字重时，findfont 查询 normal 字重产生警告。
    path_candidates = [
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
        Path("/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf"),
    ]

    # 固定路径之外，再从 Matplotlib 发现的系统字体文件中筛选常见中文字体。
    # findSystemFonts 只枚举文件，不会执行字体家族或字重匹配，因此不会产生
    # “Failed to find font weight normal” 警告。
    chinese_font_keywords = (
        "pingfang",
        "hiragino",
        "stheiti",
        "simhei",
        "msyh",
        "notosanscjk",
        "sourcehansans",
        "arialunicode",
        "songti",
    )
    for system_font in font_manager.findSystemFonts():
        normalized_name = Path(system_font).name.lower().replace(" ", "")
        if any(keyword in normalized_name for keyword in chinese_font_keywords):
            path_candidates.append(Path(system_font))

    checked_paths: set[Path] = set()
    for font_path in path_candidates:
        if font_path in checked_paths or not font_path.is_file():
            continue
        checked_paths.add(font_path)
        if not font_supports_required_chinese(font_path):
            continue

        # 从已经验证过的字体文件直接读取名称，仅用于日志显示；绘图时仍始终使用
        # font_path，不再让 Matplotlib 根据家族名和字重重新查找字体。
        selected_family = FT2Font(str(font_path)).family_name
        matplotlib.rcParams["axes.unicode_minus"] = False
        return selected_family, font_path

    raise RuntimeError(
        "没有找到包含简体中文字符的字体。请安装 PingFang SC、微软雅黑、"
        "思源黑体或 Noto Sans CJK SC 后重试。"
    )


def format_volume(value: float, _position: int) -> str:
    """把成交量坐标格式化为便于阅读的万/亿单位。"""

    absolute_value = abs(value)
    if absolute_value >= 100_000_000:
        return f"{value / 100_000_000:.1f}亿"
    if absolute_value >= 10_000:
        return f"{value / 10_000:.0f}万"
    return f"{value:.0f}"


def make_chart_style() -> dict[str, Any]:
    """创建接近参考图的白底、红涨绿跌行情样式。"""

    market_colors = mpf.make_marketcolors(
        up="#E53935",
        down="#16A34A",
        edge="inherit",
        wick="inherit",
        volume="inherit",
    )
    return mpf.make_mpf_style(
        marketcolors=market_colors,
        facecolor="#FFFFFF",
        figcolor="#FFFFFF",
        gridcolor="#D1D5DB",
        gridstyle="--",
        y_on_right=False,
        rc={
            # 中文字体在保存前通过具体字体文件绑定到全部 Text 对象，这里不再设置
            # 字体家族，避免 Matplotlib 对 PingFang 的 normal 字重进行二次匹配。
            "axes.unicode_minus": False,
            "axes.grid": True,
            "axes.grid.axis": "both",
            "axes.edgecolor": "#D1D5DB",
            "xtick.color": "#4B5563",
            "ytick.color": "#4B5563",
        },
    )


def bind_font_file_to_figure(figure: Any, font_path: Path) -> None:
    """把图中所有文字直接绑定到中文字体文件，阻止字体名称匹配失败后回退。

    这里复制每个文字对象原有的 FontProperties 后只替换字体文件，因此标题字号、
    粗细以及图例字号都会保持不变。
    """

    for text_object in figure.findobj(match=Text):
        properties = text_object.get_fontproperties().copy()
        properties.set_file(str(font_path))
        text_object.set_fontproperties(properties)


def build_additional_plots(frame: pd.DataFrame) -> list[Any]:
    """构造均线、成交量均线和 MACD 附加图层。"""

    additional_plots: list[Any] = []

    for window, color in MA_COLORS.items():
        column = f"MA{window}"
        if frame[column].notna().any():
            additional_plots.append(
                mpf.make_addplot(
                    frame[column], panel=0, color=color, width=1.1
                )
            )

    if frame["VOL_MA5"].notna().any():
        additional_plots.append(
            mpf.make_addplot(
                frame["VOL_MA5"], panel=1, color="#D946EF", width=1.0
            )
        )
    if frame["VOL_MA10"].notna().any():
        additional_plots.append(
            mpf.make_addplot(
                frame["VOL_MA10"], panel=1, color="#6B7280", width=1.0
            )
        )

    # 正 MACD 柱使用红色、负 MACD 柱使用绿色，保持与 K 线涨跌色一致。
    histogram_colors = [
        "#E53935" if value >= 0 else "#16A34A" for value in frame["MACD"]
    ]
    additional_plots.extend(
        [
            mpf.make_addplot(
                frame["MACD"],
                type="bar",
                panel=2,
                color=histogram_colors,
                width=0.7,
                alpha=0.75,
            ),
            mpf.make_addplot(
                frame["DIF"], panel=2, color="#1E3A8A", width=1.1
            ),
            mpf.make_addplot(
                frame["DEA"], panel=2, color="#D946EF", width=1.1
            ),
        ]
    )
    return additional_plots


def latest_indicator_text(frame: pd.DataFrame) -> str:
    """生成图片顶部的最新均线数值说明。"""

    latest = frame.iloc[-1]
    values: list[str] = []
    for window in MA_COLORS:
        value = latest[f"MA{window}"]
        text = "--" if pd.isna(value) else f"{value:.3f}"
        values.append(f"MA{window}：{text}")
    return "    ".join(values)


def add_chart_legends(axes: list[Any]) -> None:
    """为三个面板添加独立图例，颜色与实际曲线保持一致。"""

    main_axis, volume_axis, macd_axis = axes[0], axes[2], axes[4]

    main_handles = [
        Line2D([0], [0], color=color, lw=1.5, label=f"MA{window}")
        for window, color in MA_COLORS.items()
    ]
    main_axis.legend(
        handles=main_handles,
        loc="upper left",
        ncol=5,
        frameon=False,
        fontsize=9,
    )

    volume_axis.legend(
        handles=[
            Line2D([0], [0], color="#D946EF", lw=1.5, label="VOL MA5"),
            Line2D([0], [0], color="#6B7280", lw=1.5, label="VOL MA10"),
        ],
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    macd_axis.legend(
        handles=[
            Line2D([0], [0], color="#1E3A8A", lw=1.5, label="DIF"),
            Line2D([0], [0], color="#D946EF", lw=1.5, label="DEA"),
        ],
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=8,
    )


def render_chart(
    code: str,
    fund_name: str,
    frame: pd.DataFrame,
    period: PeriodConfig,
    output_path: Path,
    font_path: Path,
) -> None:
    """使用已经计算好技术指标的展示区间数据生成图片。

    技术指标必须在完整历史数据上提前计算，不能在此处对展示区间重新计算；
    否则日、周、月图起始位置的 MA 和 MACD 都会缺少预热所需的历史 K 线。
    """

    # 显式检查指标列，防止后续维护时误把尚未计算指标的原始数据传入绘图函数，
    # 再次引入“先截取展示区间、后计算均线”的问题。
    required_indicator_columns = {f"MA{window}" for window in MA_COLORS}
    required_indicator_columns.update(
        {"VOL_MA5", "VOL_MA10", "DIF", "DEA", "MACD"}
    )
    missing_columns = required_indicator_columns.difference(frame.columns)
    if missing_columns:
        missing_text = "、".join(sorted(missing_columns))
        raise RuntimeError(f"绘图数据缺少技术指标列：{missing_text}")

    chart_data = frame
    latest = chart_data.iloc[-1]
    latest_date = chart_data.index[-1].strftime("%Y-%m-%d")

    figure, axes = mpf.plot(
        chart_data,
        type="candle",
        style=make_chart_style(),
        addplot=build_additional_plots(chart_data),
        volume=True,
        volume_panel=1,
        panel_ratios=(6, 2, 2),
        figsize=(16, 9),
        returnfig=True,
        datetime_format=period.date_format,
        xrotation=0,
        ylabel="价格",
        ylabel_lower="成交量",
        show_nontrading=False,
        warn_too_much_data=1200,
    )

    try:
        # mplfinance 为每个面板创建主、副两个坐标轴，因此主图、成交量、MACD
        # 的主坐标轴依次位于 0、2、4。这里统一设置标签和辅助格式。
        main_axis, volume_axis, macd_axis = axes[0], axes[2], axes[4]
        main_axis.set_ylabel("价格（元）")
        volume_axis.set_ylabel("VOL")
        volume_axis.yaxis.set_major_formatter(FuncFormatter(format_volume))
        macd_axis.set_ylabel("MACD")
        macd_axis.axhline(0, color="#9CA3AF", linewidth=0.7)
        add_chart_legends(axes)

        # 顶部信息区明确列出需求中的 ETF 名称、代码、价格、时间、均线和指标。
        # 不再额外显示红色大标题，避免基金名称和周期信息重复；同时将信息区与
        # 子图整体上移，充分利用删除标题后释放的垂直空间。
        figure.subplots_adjust(
            left=0.07, right=0.97, top=0.86, bottom=0.08, hspace=0.08
        )
        figure.text(
            0.07,
            0.965,
            (
                f"ETF名称：{fund_name}    代码：{code}    "
                f"当前价格：{latest['Close']:.3f}    时间：{latest_date}    "
                f"周期：{period.display_name}K（新浪不复权）"
            ),
            ha="left",
            va="center",
            fontsize=11,
            color="#111827",
        )
        figure.text(
            0.07,
            0.935,
            f"均线：{latest_indicator_text(chart_data)}",
            ha="left",
            va="center",
            fontsize=10,
            color="#374151",
        )
        figure.text(
            0.07,
            0.905,
            "指标：MACD(12, 26, 9)    VOL（含 5 期、10 期均量线）",
            ha="left",
            va="center",
            fontsize=10,
            color="#374151",
        )

        # 文本全部创建完成后再绑定具体字体文件。这一步覆盖标题、坐标标签、刻度、
        # 图例以及 Formatter 动态生成的“万/亿”刻度文字，是消除缺字警告的最终保障。
        bind_font_file_to_figure(figure, font_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    finally:
        # 无论保存成功与否都释放 Figure，防止批量生成三张图时持续占用内存。
        plt.close(figure)


def print_coverage_warning(
    frame: pd.DataFrame, period: PeriodConfig, code: str
) -> None:
    """基金成立时间不足最低年限时提示用户，但仍绘制全部可用数据。"""

    coverage_days = (frame.index.max() - frame.index.min()).days
    required_days = int(period.required_years * 365.25)
    if coverage_days < required_days:
        print(
            (
                f"警告：基金 {code} 可用的{period.display_name}K线历史约 "
                f"{coverage_days / 365.25:.1f} 年，少于要求的 "
                f"{period.required_years} 年；将使用全部可用数据绘图。"
            ),
            file=sys.stderr,
        )


def main() -> int:
    """程序入口：依次生成日线 d.png、周线 w.png、月线 m.png。"""

    args = parse_arguments()

    try:
        code = validate_code(args.code)
        selected_font, selected_font_path = configure_chinese_font()
        current_date = datetime.now(SHANGHAI_TIMEZONE).strftime("%Y%m%d")
        output_directory = Path(__file__).resolve().parent / "lines" / current_date / code

        print(f"使用中文字体：{selected_font}（{selected_font_path}）")

        # 东方财富路径的两轮端到端测试分别确认：系统代理会断开连接，标准
        # requests 直连也会被远端主动关闭。该专用会话禁用环境代理并模拟
        # Chrome，只作为 AkShare 新浪行情函数的底层传输层使用。
        with Session(
            impersonate="chrome", timeout=20, trust_env=False
        ) as direct_session:
            fund_name, daily_frame = fetch_daily_kline_data(direct_session, code)

        for period in PERIODS:
            complete_frame = aggregate_period_frame(daily_frame, period)

            # 日、周、月三个周期都先用带预热区间数据计算 MA、成交量均线和
            # MACD，再截取各自的图形展示区间。这样既保留 2/4/6 年的清晰
            # 展示范围，又让首个可见点也能使用展示区间之前的数据。
            calculation_frame = add_technical_indicators(complete_frame)
            display_frame = select_display_range(calculation_frame, period)
            print_coverage_warning(display_frame, period, code)

            output_path = output_directory / period.file_name
            render_chart(
                code,
                fund_name,
                display_frame,
                period,
                output_path,
                selected_font_path,
            )
            print(
                f"已生成{period.display_name}K线：{output_path} "
                f"（{display_frame.index.min():%Y-%m-%d} 至 "
                f"{display_frame.index.max():%Y-%m-%d}；"
                f"指标使用 {len(calculation_frame)} 根含预热区间K线计算）"
            )

        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f"生成 K 线图失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
