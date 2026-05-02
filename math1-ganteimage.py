# -*- coding: utf-8 -*-
"""
绘制问题一典型车辆配送时间轴甘特图（25辆）

需求要点：
1) 从 Excel 的“路线规划”工作表读取数据
2) 按“车辆编号”升序，选取前 25 个唯一车辆
3) 横向甘特图（barh），横轴为时间，纵轴为车辆编号
4) 颜色按车辆类型区分：新能源车(蓝) / 燃油车(红)
5) 处理跨天时间（返回时间 < 出发时间）
6) 保存 PNG（DPI >= 300）
"""

import re
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# 使用微软中文字体，避免中文乱码（Windows 常见可用字体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# =========================
# 可按需修改的参数
# =========================
EXCEL_PATH = r"C:\Users\又是一年风起时\OneDrive\文档\比赛\A题：城市绿色物流配送调度\问题一结果.xlsx"
SHEET_NAME = "路线规划"
OUTPUT_NAME = "典型车辆配送时间轴甘特图.png"
TOP_N_VEHICLES = 25

# 配色
COLOR_NEW_ENERGY = "#2E86C1"  # 新能源车
COLOR_FUEL = "#E74C3C"        # 燃油车


def natural_sort_key(value: Any) -> List[Any]:
    """
    自然排序键：
    - 若车辆编号包含数字（如 V2, V10），按数字自然顺序排序
    - 其余部分按不区分大小写字符串排序
    """
    text = str(value)
    parts = re.split(r"(\d+)", text)
    key: List[Any] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.lower())
    return key


def normalize_vehicle_type(vtype: Any) -> str:
    """
    统一识别车辆类型为“新能源车”或“燃油车”。
    未识别时默认归为燃油车（红色），并在图例中沿用“燃油车”颜色。
    """
    text = str(vtype).strip().lower()

    # 常见新能源关键词
    new_energy_keywords = ["新能源", "电", "ev", "bev", "phev"]
    if any(k in text for k in new_energy_keywords):
        return "新能源车"
    return "燃油车"


def build_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    将“出发时间”“返回时间”（HH:MM 字符串）转换为 datetime。
    使用同一基准日期，若返回时间早于出发时间，则视为跨天返回并 +1 天。
    """
    base_date = pd.Timestamp("2026-01-01")

    dep = pd.to_datetime(df["出发时间"].astype(str), format="%H:%M", errors="coerce")
    ret = pd.to_datetime(df["返回时间"].astype(str), format="%H:%M", errors="coerce")

    # 锚定到同一天
    df["start_dt"] = base_date + (dep - dep.dt.normalize())
    df["end_dt"] = base_date + (ret - ret.dt.normalize())

    # 跨天处理：返回早于出发，说明是次日返回
    cross_day_mask = df["end_dt"] < df["start_dt"]
    df.loc[cross_day_mask, "end_dt"] = df.loc[cross_day_mask, "end_dt"] + pd.Timedelta(days=1)

    return df


def main() -> None:
    excel_file = Path(EXCEL_PATH)
    if not excel_file.exists():
        raise FileNotFoundError(f"未找到 Excel 文件：{excel_file}")

    # 读取数据
    df = pd.read_excel(excel_file, sheet_name=SHEET_NAME)

    # 车型列兼容：优先“车辆类型”，若不存在则使用“车辆型号”
    vehicle_type_col = "车辆类型" if "车辆类型" in df.columns else ("车辆型号" if "车辆型号" in df.columns else None)

    required_cols = ["车辆编号", "出发时间", "返回时间"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing or vehicle_type_col is None:
        missing_info = missing.copy()
        if vehicle_type_col is None:
            missing_info.append("车辆类型/车辆型号")
        raise ValueError(f"缺少必要列：{missing_info}。当前列为：{list(df.columns)}")

    # 清理关键列
    df = df.dropna(subset=["车辆编号", "出发时间", "返回时间"]).copy()
    df["车辆编号"] = df["车辆编号"].astype(str).str.strip()
    df["车辆类型"] = df[vehicle_type_col].apply(normalize_vehicle_type)

    # 选取前 25 个唯一车辆编号（升序）
    unique_vehicles = sorted(df["车辆编号"].unique(), key=natural_sort_key)
    typical_vehicles = unique_vehicles[:TOP_N_VEHICLES]

    # 过滤典型车辆数据
    plot_df = df[df["车辆编号"].isin(typical_vehicles)].copy()
    if plot_df.empty:
        raise ValueError("筛选后没有可绘图数据，请检查‘路线规划’工作表内容。")

    # 时间转换与跨天处理
    plot_df = build_datetime_columns(plot_df)
    plot_df = plot_df.dropna(subset=["start_dt", "end_dt"]).copy()
    if plot_df.empty:
        raise ValueError("时间解析失败：请确认‘出发时间/返回时间’格式为 HH:MM。")

    # 车辆编号到 y 轴位置映射（按典型车辆顺序）
    y_map: Dict[str, int] = {vid: i for i, vid in enumerate(typical_vehicles)}
    plot_df["y"] = plot_df["车辆编号"].map(y_map)

    # 绘图
    fig, ax = plt.subplots(figsize=(14, 10))

    for _, row in plot_df.iterrows():
        color = COLOR_NEW_ENERGY if row["车辆类型"] == "新能源车" else COLOR_FUEL
        ax.barh(
            y=row["y"],
            width=row["end_dt"] - row["start_dt"],
            left=row["start_dt"],
            height=0.68,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            alpha=0.95,
        )

    # y 轴：每行一辆车
    ax.set_yticks(list(y_map.values()))
    ax.set_yticklabels(list(y_map.keys()))
    ax.invert_yaxis()  # 使最小编号在上方，符合常见表格阅读习惯

    # x 轴：时间格式化，自动避免密集重叠
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # 标题与坐标轴
    ax.set_title("问题一典型车辆配送时间轴甘特图（25辆）", fontsize=14, pad=12)
    ax.set_xlabel("时间（时:分）", fontsize=11)
    ax.set_ylabel("车辆编号", fontsize=11)

    # 仅横轴细网格线
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)

    # 图例（手工创建，避免重复）
    legend_handles = [
        plt.Line2D([0], [0], color=COLOR_NEW_ENERGY, lw=8, label="新能源车"),
        plt.Line2D([0], [0], color=COLOR_FUEL, lw=8, label="燃油车"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False)

    fig.tight_layout()

    output_path = excel_file.parent / OUTPUT_NAME
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"甘特图已保存：{output_path}")


if __name__ == "__main__":
    main()
