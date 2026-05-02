# -*- coding: utf-8 -*-
"""
3D 瀑布图绘制脚本

数据来源：
- Excel: C:\\Users\\又是一年风起时\\OneDrive\\文档\\比赛\\A题：城市绿色物流配送调度\\数据一结果.xlsx
- 优先读取 "Sheet1"，若不存在则读取第一个 sheet

坐标规则（自动读取）：
- 第一行（除第一格）作为 X 轴类别
- 第一列（除表头外）作为 Y 轴类别
- 其余单元格作为 Z 值
"""

from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.collections import PolyCollection


# =========================
# 可按需修改参数
# =========================
EXCEL_PATH = r"C:\Users\又是一年风起时\OneDrive\文档\比赛\A题：城市绿色物流配送调度\数据一结果.xlsx"
PREFERRED_SHEET = "Sheet1"
FIGSIZE = (13, 9)
TITLE = "数据三维瀑布图"
COLORBAR_LABEL = "数值（单位）"
COLORMAP = "viridis"
ELEV = 30
AZIM = -60
LARGE_DATA_THRESHOLD = 100  # 行数或列数任一超过该值时，启用高性能模式
MAX_ROWS_TO_PLOT = 5        # 按你的要求：Y 轴最终保留 5 个标签
MAX_COLS_TO_PLOT = 40       # 列过多时截取前若干列，避免图像过密


def set_chinese_font() -> None:
    """设置中文字体，避免中文乱码。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False


def resolve_excel_path(raw_path: str) -> Path:
    """
    解析 Excel 路径：
    1) 优先使用配置中的绝对路径
    2) 若不存在，则在脚本同目录自动查找可用 .xlsx（排除临时文件）
    """
    p = Path(raw_path)
    if p.exists():
        return p

    script_dir = Path(__file__).resolve().parent
    candidates = [f for f in script_dir.glob("*.xlsx") if not f.name.startswith("~$")]
    if not candidates:
        raise FileNotFoundError(f"文件不存在：{p}；且脚本目录中未找到任何 .xlsx 文件。")

    # 优先包含“数据一”字样的文件，否则选体积较大的（通常信息更完整）
    prefer = [f for f in candidates if "数据一" in f.stem]
    if prefer:
        chosen = prefer[0]
    else:
        chosen = sorted(candidates, key=lambda x: x.stat().st_size, reverse=True)[0]

    print(f"[信息] 指定路径不存在，已自动使用：{chosen}")
    return chosen


def read_excel_data(file_path: Path, preferred_sheet: str) -> tuple[list[str], list[str], np.ndarray]:
    """
    读取 Excel 并返回：
    - x_labels: 第一行（除第一格）对应的列标签
    - y_labels: 第一列（除表头外）对应的行标签
    - z_values: 数值矩阵（shape: len(y_labels) x len(x_labels)）
    """
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在：{file_path}")

    xls = pd.ExcelFile(file_path)
    if not xls.sheet_names:
        raise ValueError("Excel 中未发现任何 sheet。")

    def extract_matrix(df: pd.DataFrame) -> tuple[list[str], list[str], np.ndarray]:
        """从单个 sheet 中提取首行/首列标签及数值矩阵。"""
        if df.shape[1] < 2 or df.shape[0] < 1:
            raise ValueError("数据维度不足：至少需要 1 行数据和 2 列（首列标签 + 至少1列数值）。")

        y_labels_local = df.iloc[:, 0].astype(str).str.strip().tolist()
        x_labels_local = [str(c).strip() for c in df.columns[1:].tolist()]

        value_df_local = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        z_local = value_df_local.to_numpy(dtype=float)

        valid_row_mask = ~np.all(np.isnan(z_local), axis=1)
        valid_col_mask = ~np.all(np.isnan(z_local), axis=0)
        if not np.any(valid_row_mask) or not np.any(valid_col_mask):
            raise ValueError("有效数值为空：行或列全部为缺失值。")

        z_local = z_local[np.ix_(valid_row_mask, valid_col_mask)]
        y_labels_local = [y for y, keep in zip(y_labels_local, valid_row_mask) if keep]
        x_labels_local = [x for x, keep in zip(x_labels_local, valid_col_mask) if keep]

        return x_labels_local, y_labels_local, z_local

    # 1) 优先尝试指定 sheet
    candidate_sheets = []
    if preferred_sheet in xls.sheet_names:
        candidate_sheets.append(preferred_sheet)
    # 2) 其余 sheet 作为候选，自动选择“数值矩阵信息量更高”的 sheet
    candidate_sheets.extend([s for s in xls.sheet_names if s not in candidate_sheets])

    best_result = None
    best_score = -1
    tried_errors: list[str] = []

    for sheet_name in candidate_sheets:
        try:
            df = pd.read_excel(file_path, sheet_name=sheet_name, header=0)
            x_labels, y_labels, z_values = extract_matrix(df)
            # 信息量评分：优先数值点更多、行列更丰富的 sheet
            numeric_count = int(np.sum(~np.isnan(z_values)))
            score = numeric_count + z_values.shape[0] * z_values.shape[1]
            if score > best_score:
                best_score = score
                best_result = (sheet_name, x_labels, y_labels, z_values)
        except Exception as exc:
            tried_errors.append(f"{sheet_name}: {exc}")

    if best_result is None:
        raise ValueError("未找到可绘制的矩阵数据 sheet。尝试结果：" + " | ".join(tried_errors))

    selected_sheet, x_labels, y_labels, z_values = best_result
    print(f"[信息] 使用工作表：{selected_sheet}，数据形状：{z_values.shape}")
    return x_labels, y_labels, z_values


def filter_and_slice_data(
    x_labels: list[str], y_labels: list[str], z_values: np.ndarray
) -> tuple[list[str], list[str], np.ndarray]:
    """
    数据清洗与截取：
    1) Y 轴剔除“成本”标签
    2) Y 轴仅保留前 5 个标签
    3) 数据量过大时截取前若干列
    """
    # 1) 剔除 Y 轴中“成本”
    keep_rows = [i for i, lab in enumerate(y_labels) if str(lab).strip() != "成本"]
    if not keep_rows:
        raise ValueError("剔除“成本”后，Y 轴没有可用标签。")

    z_values = z_values[keep_rows, :]
    y_labels = [y_labels[i] for i in keep_rows]

    # 2) Y 轴仅保留前 5 个标签
    if len(y_labels) > MAX_ROWS_TO_PLOT:
        y_labels = y_labels[:MAX_ROWS_TO_PLOT]
        z_values = z_values[:MAX_ROWS_TO_PLOT, :]
        print(f"[信息] Y 轴标签较多，已截取前 {MAX_ROWS_TO_PLOT} 个。")

    # 3) X 轴过多时截取
    if len(x_labels) > MAX_COLS_TO_PLOT:
        x_labels = x_labels[:MAX_COLS_TO_PLOT]
        z_values = z_values[:, :MAX_COLS_TO_PLOT]
        print(f"[信息] X 轴标签较多，已截取前 {MAX_COLS_TO_PLOT} 个。")

    if z_values.size == 0:
        raise ValueError("截取后数据为空，无法绘图。")

    return x_labels, y_labels, z_values


def build_waterfall(
    ax: plt.Axes,
    x_labels: list[str],
    y_labels: list[str],
    z_values: np.ndarray,
    cmap_name: str,
) -> tuple[cm.ScalarMappable, bool]:
    """
    绘制 3D 瀑布图。
    返回：
    - ScalarMappable: 用于 colorbar
    - bool: 是否启用高性能模式
    """
    n_rows, n_cols = z_values.shape
    large_mode = (n_rows > LARGE_DATA_THRESHOLD) or (n_cols > LARGE_DATA_THRESHOLD)

    z_min = np.nanmin(z_values)
    z_max = np.nanmax(z_values)
    if np.isclose(z_min, z_max):
        z_max = z_min + 1.0  # 避免 norm 除零

    cmap = plt.get_cmap(cmap_name)
    norm = colors.Normalize(vmin=z_min, vmax=z_max)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    x_positions = np.arange(n_cols)
    y_positions = np.arange(n_rows)

    if large_mode:
        # 大数据高性能模式：线框图显著减少面片渲染开销
        X, Y = np.meshgrid(x_positions, y_positions)
        Z = np.nan_to_num(z_values, nan=np.nanmean(z_values))
        rstride = max(1, n_rows // 50)
        cstride = max(1, n_cols // 50)
        ax.plot_wireframe(
            X,
            Y,
            Z,
            rstride=rstride,
            cstride=cstride,
            color="#4C72B0",
            linewidth=0.6,
            alpha=0.9,
        )
    else:
        # 常规模式：逐行构造“填充曲线”形成瀑布效果
        for yi, row in enumerate(z_values):
            row_clean = np.nan_to_num(row, nan=np.nanmean(row) if not np.isnan(row).all() else 0.0)

            # 曲线
            line_color = cmap(norm(np.nanmean(row_clean)))
            ax.plot(x_positions, np.full_like(x_positions, yi), row_clean, color=line_color, linewidth=1.6)

            # 填充多边形（从基线 z_min 填充到曲线）
            verts = [(x_positions[0], z_min)]
            verts.extend([(x, z) for x, z in zip(x_positions, row_clean)])
            verts.append((x_positions[-1], z_min))
            poly = PolyCollection([verts], facecolors=[line_color], alpha=0.55, edgecolors="none")
            ax.add_collection3d(poly, zs=yi, zdir="y")

    # 坐标轴刻度与标签
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=35, ha="right")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)

    # Z 轴范围留一定边距
    z_pad = (z_max - z_min) * 0.08
    ax.set_zlim(z_min - z_pad, z_max + z_pad)

    return sm, large_mode


def main() -> None:
    set_chinese_font()

    file_path = resolve_excel_path(EXCEL_PATH)
    try:
        x_labels, y_labels, z_values = read_excel_data(file_path, PREFERRED_SHEET)
        x_labels, y_labels, z_values = filter_and_slice_data(x_labels, y_labels, z_values)
    except Exception as exc:
        print(f"[读取失败] {exc}")
        return

    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")

    try:
        sm, large_mode = build_waterfall(ax, x_labels, y_labels, z_values, COLORMAP)
    except Exception as exc:
        print(f"[绘图失败] {exc}")
        plt.close(fig)
        return

    # 删除 X 轴注释文字，保留 X/Y 轴类别刻度
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("数值", labelpad=8)
    ax.set_title(TITLE, pad=18, fontsize=14)

    # 视角设置
    ax.view_init(elev=ELEV, azim=AZIM)

    # 颜色条
    cbar = fig.colorbar(sm, ax=ax, shrink=0.68, pad=0.08)
    cbar.set_label(COLORBAR_LABEL)

    # 网格和提示文本
    ax.grid(True, linestyle="--", alpha=0.35)
    if large_mode:
        ax.text2D(
            0.01,
            0.98,
            "提示：数据量较大，已自动切换为高性能线框模式",
            transform=ax.transAxes,
            fontsize=10,
            color="#555555",
            va="top",
        )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
