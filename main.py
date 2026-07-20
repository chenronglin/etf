"""从东方财富获取 ETF 行情，并生成日、周、月 K 线图片。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

# 服务器或定时任务通常没有图形桌面，因此必须在导入 pyplot/mplfinance 前使用
# 非交互式后端。这样保存图片时不会依赖本机窗口系统。
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter


# 东方财富历史 K 线接口及固定令牌。令牌是该公开接口的必填参数。
API_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
API_TOKEN = "fa5fd1943c7b386f172d6893dbfba10b"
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
    """描述一种 K 线周期的接口参数和绘图范围。"""

    file_name: str
    klt: int
    display_name: str
    display_years: int
    required_years: int
    date_format: str


# 展示范围特意比最低要求多一年：日线约 2 年、周线约 4 年、月线约 6 年，
# 从而明确满足日线 1 年以上、周线 3 年以上、月线 5 年以上的要求。
PERIODS = (
    PeriodConfig("d.png", 101, "日", 2, 1, "%Y-%m-%d"),
    PeriodConfig("w.png", 102, "周", 4, 3, "%Y-%m"),
    PeriodConfig("m.png", 103, "月", 6, 5, "%Y-%m"),
)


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


def get_market_id(code: str) -> str:
    """根据证券代码判断东方财富接口所需的市场编号。

    ETF 常见规则为：5 开头在上海证券交易所，1 开头在深圳证券交易所。
    这里同时兼容其他沪深证券代码，便于接口在更多代码上正常工作。
    """

    if code.startswith(("5", "6", "9")):
        return "1"
    if code.startswith(("0", "1", "2", "3", "4", "8")):
        return "0"
    raise ValueError(f"无法识别基金代码 {code} 所属的沪深市场")


def build_request_url(code: str, klt: int) -> str:
    """按照指定字段和前复权方式构造不抽样的完整行情请求地址。

    东方财富的 smplmt 参数并不是单纯截取最近若干条：当完整历史超过该数量时，
    服务端会在整个时间范围内抽样。历史较长的 ETF 因此会把日线压缩成近似周线，
    严重改变 K 线形态。这里改用 lmt 获取完整历史，再由本地代码截取展示范围。
    """

    query = {
        "secid": f"{get_market_id(code)}.{code}",
        "ut": API_TOKEN,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": str(klt),
        "fqt": "1",
        "beg": "0",
        "end": "20500101",
        "lmt": "1000000",
    }
    return f"{API_URL}?{urlencode(query)}"


def request_json(url: str, retry_count: int = 3) -> dict[str, Any]:
    """请求并解析 JSON；对偶发的网络错误进行有限次数重试。"""

    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            ),
            "Referer": "https://quote.eastmoney.com/",
            "Accept": "application/json,text/plain,*/*",
        },
    )

    last_error: Exception | None = None
    for attempt in range(1, retry_count + 1):
        try:
            with urlopen(request, timeout=20) as response:
                # 接口返回 UTF-8 JSON；显式解码可避免不同系统默认编码造成问题。
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
            last_error = error
            if attempt < retry_count:
                # 只在失败时短暂退避，降低连续请求给服务端带来的压力。
                time.sleep(attempt * 1.5)

    raise RuntimeError(f"请求东方财富行情接口失败：{last_error}") from last_error


def fetch_kline_data(code: str, period: PeriodConfig) -> tuple[str, pd.DataFrame]:
    """获取一个周期的数据，并转换为 mplfinance 所需的 DataFrame。"""

    response_data = request_json(build_request_url(code, period.klt))
    if response_data.get("rc") != 0:
        raise RuntimeError(
            f"东方财富接口返回异常，周期={period.display_name}，"
            f"rc={response_data.get('rc')}，message={response_data.get('message', '')}"
        )

    payload = response_data.get("data")
    if not isinstance(payload, dict):
        raise RuntimeError(f"未查询到基金 {code} 的{period.display_name}K线数据")

    raw_klines = payload.get("klines")
    if not isinstance(raw_klines, list) or not raw_klines:
        raise RuntimeError(f"基金 {code} 没有可用的{period.display_name}K线数据")

    records: list[dict[str, Any]] = []
    for raw_kline in raw_klines:
        fields = str(raw_kline).split(",")
        if len(fields) < 11:
            # 单条脏数据不应导致整张图失败，字段不足时跳过并继续处理其余记录。
            continue

        try:
            records.append(
                {
                    "Date": pd.to_datetime(fields[0], format="%Y-%m-%d"),
                    "Open": float(fields[1]),
                    "Close": float(fields[2]),
                    "High": float(fields[3]),
                    "Low": float(fields[4]),
                    "Volume": float(fields[5]),
                    "Amount": float(fields[6]),
                    "Amplitude": float(fields[7]),
                    "PctChange": float(fields[8]),
                    "Change": float(fields[9]),
                    "Turnover": float(fields[10]),
                }
            )
        except (TypeError, ValueError):
            # 个别字段为 "-" 或无法转换为数字时，该条记录无法用于绘图，直接忽略。
            continue

    if not records:
        raise RuntimeError(f"基金 {code} 的{period.display_name}K线数据无法解析")

    frame = pd.DataFrame.from_records(records).set_index("Date")
    frame = frame.sort_index().loc[~frame.index.duplicated(keep="last")]
    fund_name = str(payload.get("name") or code)
    return fund_name, frame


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

    required_characters = "基金名称代码当前价格时间均线指标前复权日周月成交量含期万亿元"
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
                f"周期：{period.display_name}K（前复权）"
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
        for period in PERIODS:
            fund_name, complete_frame = fetch_kline_data(code, period)

            # 日、周、月三个周期都先用接口返回的全部未抽样历史数据
            # 计算 MA、成交量均线和 MACD，再截取各自的图形展示区间。这样既保留
            # 2/4/6 年的清晰展示范围，又让首个可见点也能使用展示区间之前的数据。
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
                f"指标使用 {len(calculation_frame)} 根完整历史K线计算）"
            )

        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f"生成 K 线图失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
