import numpy as np
import pandas as pd
from math import sqrt
import os
import sys
import time

# ==================== 检查依赖 ====================
try:
    import openpyxl
except ImportError:
    print("错误: 需要安装 openpyxl 库。请运行: pip install openpyxl")
    sys.exit(1)

# ==================== 配置参数 ====================
# 使用原始字符串 r"..." 避免转义警告，请将下面路径改为你的实际路径
EXCEL_PATH = r"D:\python-code\数据预处理结果.xlsx"
SERVICE_TIME = 20                    # 分钟
MAX_SHIFT_END = 1020                 # 17:00
START_WORK = 480                     # 08:00

VEHICLE_TYPES = [
    {"name": "燃油轻卡", "cap_w": 1250, "cap_v": 6.5, "energy": "fuel", "count": 50},
    {"name": "燃油中卡", "cap_w": 1500, "cap_v": 10.8, "energy": "fuel", "count": 50},
    {"name": "新能源轻卡", "cap_w": 1250, "cap_v": 8.5, "energy": "electric", "count": 15},
    {"name": "新能源重卡", "cap_w": 3000, "cap_v": 15, "energy": "electric", "count": 10},
    {"name": "燃油重卡", "cap_w": 3000, "cap_v": 13.5, "energy": "fuel", "count": 60},
]

# 分时段车速 (起止分钟, 均值(km/h), 标准差)
TIME_SLOTS_SPEED = [
    (480, 540, 9.8, 4.7),
    (540, 600, 55.3, sqrt(0.121)),
    (600, 690, 35.4, 5.2),
    (690, 780, 9.8, 4.7),
    (780, 900, 55.3, sqrt(0.121)),
    (900, 1020, 35.4, 5.2),
]

# ==================== 数据读取 ====================
def load_data(filepath):
    print("正在读取 Excel 文件...", flush=True)
    df_cust = pd.read_excel(filepath, sheet_name='客户主表')
    df_cust = df_cust[df_cust['是否活跃客户'] == 1].copy()
    df_dist = pd.read_excel(filepath, sheet_name='距离矩阵清洗表', index_col=0)
    dist_matrix = df_dist.values
    customers = []
    for _, row in df_cust.iterrows():
        customers.append({
            'id': int(row['客户编号']),
            'x': row['X_km'],
            'y': row['Y_km'],
            'demand_w': row['需求重量_kg'],
            'demand_v': row['需求体积_m3'],
            'tw_start': int(row['开始时间_分钟']),
            'tw_end': int(row['结束时间_分钟']),
            'split': int(row['需拆分配送']),
        })
    print(f"读取到 {len(customers)} 个活跃客户", flush=True)
    return customers, dist_matrix

def split_customers(customers, max_w=3000, max_v=15):
    print("正在拆分超量需求...", flush=True)
    new_customers = []
    for c in customers:
        if c['split'] == 0 or (c['demand_w'] <= max_w and c['demand_v'] <= max_v):
            new_customers.append(c)
        else:
            remain_w, remain_v = c['demand_w'], c['demand_v']
            sub_id = 0
            while remain_w > 0 or remain_v > 0:
                sub_w = min(remain_w, max_w)
                sub_v = min(remain_v, max_v)
                new_c = c.copy()
                new_c['id'] = f"{c['id']}_{sub_id}"
                new_c['demand_w'] = sub_w
                new_c['demand_v'] = sub_v
                new_c['split'] = 0
                new_customers.append(new_c)
                remain_w -= sub_w
                remain_v -= sub_v
                sub_id += 1
    for idx, c in enumerate(new_customers):
        c['index'] = idx
    print(f"拆分后共 {len(new_customers)} 个配送任务", flush=True)
    return new_customers

# ==================== 速度/能耗 ====================
def get_speed(minute):
    for start, end, mean, std in TIME_SLOTS_SPEED:
        if start <= minute < end:
            return mean, std
    return TIME_SLOTS_SPEED[-1][2], TIME_SLOTS_SPEED[-1][3]

def travel_segment(dist_km, start_min, energy_type, is_full):
    remaining = dist_km
    t = start_min
    total_time = 0.0
    total_energy = 0.0
    # 为防止极端浮点误差导致无限循环，设置最大迭代次数
    max_iters = 500
    iters = 0
    while remaining > 1e-6 and iters < max_iters:
        mean_v, _ = get_speed(t)
        v = max(mean_v, 5.0)
        # 当前时段结束时间
        for s, e, _, _ in TIME_SLOTS_SPEED:
            if s <= t < e:
                slot_end = e
                break
        else:
            slot_end = 1440
        remaining_time_in_slot = slot_end - t
        dist_possible = v * (remaining_time_in_slot / 60.0)

        if dist_possible >= remaining:
            time_needed = remaining / v * 60.0
            total_time += time_needed
            t += time_needed
            dist_traveled = remaining
            remaining = 0.0
        else:
            total_time += remaining_time_in_slot
            t = slot_end
            dist_traveled = dist_possible
            remaining -= dist_possible

        # 能耗计算
        if energy_type == "fuel":
            fpk = 0.0025 * v * v - 0.2554 * v + 31.75
            consumption = fpk / 100.0 * dist_traveled
            if is_full:
                consumption *= 1.4
        else:
            epk = 0.0014 * v * v - 0.12 * v + 36.19
            consumption = epk / 100.0 * dist_traveled
            if is_full:
                consumption *= 1.35
        total_energy += consumption
        iters += 1
    return total_time, total_energy, t

def cost_of_energy(energy, energy_type):
    if energy_type == "fuel":
        fuel_cost = energy * 7.61
        carbon_kg = energy * 2.547
        carbon_cost = carbon_kg * 0.65
        return fuel_cost + carbon_cost
    else:
        elec_cost = energy * 1.64
        carbon_kg = energy * 0.501
        carbon_cost = carbon_kg * 0.65
        return elec_cost + carbon_cost

# ==================== VRP 求解器（修正版） ====================
class VRP:
    def __init__(self, customers, dist_matrix):
        self.customers = customers
        self.dist_matrix = dist_matrix
        self.num_cust = len(customers)
        self.unserved = set(range(self.num_cust))
        # 初始化车辆池
        self.fleet = []
        for vt in VEHICLE_TYPES:
            for _ in range(vt["count"]):
                self.fleet.append({
                    "type": vt,
                    "used": False,
                    "available_time": START_WORK,
                    "routes": [],
                    "dead": False               # 标记该车是否已不能再服务客户
                })
        self.vehicle_used = []
        self.total_cost = 0.0

    def _original_id(self, cust_index):
        cid = self.customers[cust_index]['id']
        if isinstance(cid, str) and '_' in cid:
            return int(cid.split('_')[0])
        return int(cid)

    def _distance(self, from_idx, to_idx):
        return self.dist_matrix[from_idx][to_idx]

    def _build_route(self, vehicle):
        """返回 (route, load_w, load_v, cost) 或 空路线标记 None"""
        load_w, load_v = 0.0, 0.0
        cap_w = vehicle["type"]["cap_w"]
        cap_v = vehicle["type"]["cap_v"]
        current_node = 0
        current_time = max(vehicle["available_time"], START_WORK)
        route = [0]
        total_cost = 0.0
        served_any = False

        while True:
            best_cust = None
            best_dist = float('inf')
            best_arrival = best_finish = None
            best_penalty = best_energy = 0.0

            for cust_idx in self.unserved:
                c = self.customers[cust_idx]
                # 容量检查
                if load_w + c['demand_w'] > cap_w or load_v + c['demand_v'] > cap_v:
                    continue
                orig_id = self._original_id(cust_idx)
                dist = self._distance(current_node, orig_id)
                # 满载标志：当前载重+本次需求是否接近上限
                is_full = (load_w + c['demand_w'] >= cap_w * 0.9) or (load_v + c['demand_v'] >= cap_v * 0.9)
                t_time, energy, arr_time = travel_segment(dist, current_time,
                                                          vehicle["type"]["energy"], is_full)
                finish = arr_time + SERVICE_TIME
                # 硬约束：服务完成时间必须在 17:00 前
                if finish > MAX_SHIFT_END:
                    continue
                # 时间窗惩罚
                if arr_time < c['tw_start']:
                    penalty = (c['tw_start'] - arr_time) * 20
                    arr_actual = c['tw_start']
                elif arr_time > c['tw_end']:
                    penalty = (arr_time - c['tw_end']) * 50
                    arr_actual = arr_time
                else:
                    penalty = 0.0
                    arr_actual = arr_time

                if dist < best_dist:   # 最近邻策略
                    best_dist = dist
                    best_cust = cust_idx
                    best_arrival = arr_actual
                    best_finish = finish
                    best_penalty = penalty
                    best_energy = energy

            if best_cust is None:
                break

            # 接受客户
            route.append(self._original_id(best_cust))
            c = self.customers[best_cust]
            load_w += c['demand_w']
            load_v += c['demand_v']
            current_time = best_finish
            energy_cost = cost_of_energy(best_energy, vehicle["type"]["energy"])
            total_cost += energy_cost + best_penalty
            self.unserved.remove(best_cust)
            current_node = self._original_id(best_cust)
            served_any = True

        # 如果全程没有服务任何客户，直接返回空标记
        if not served_any:
            return None

        # 返回配送中心
        if current_node != 0:
            dist_back = self._distance(current_node, 0)
            is_full = (load_w >= cap_w * 0.9) or (load_v >= cap_v * 0.9)
            t_time, energy, back_time = travel_segment(dist_back, current_time,
                                                       vehicle["type"]["energy"], is_full)
            total_cost += cost_of_energy(energy, vehicle["type"]["energy"])
            route.append(0)
            vehicle["available_time"] = back_time
        else:
            vehicle["available_time"] = current_time

        return route, load_w, load_v, total_cost

    def solve(self):
        print("开始求解 VRP...", flush=True)
        t_start = time.time()
        route_count = 0
        stuck_count = 0          # 连续无法服务的计数器

        while self.unserved:
            # 选择一辆可用且未被标记为 dead 的车辆
            best_vehicle = None
            for v in self.fleet:
                if not v["dead"] and not v["used"]:
                    best_vehicle = v
                    break
            if best_vehicle is None:
                # 找一辆已使用但未 dead 且可用时间尚早的车辆
                for v in self.fleet:
                    if not v["dead"] and v["available_time"] < MAX_SHIFT_END:
                        best_vehicle = v
                        break
            if best_vehicle is None:
                # 所有车辆都无法再服务
                break

            result = self._build_route(best_vehicle)
            if result is None:
                # 空路线，该车在当前时间无法再服务任何客户，将其标记为 dead
                best_vehicle["dead"] = True
                stuck_count += 1
                # 如果连续死车过多，可能剩余客户完全无法服务
                if stuck_count > len(self.fleet):
                    print("\n警告：剩余客户无法在约束内完成服务，终止求解。")
                    break
                continue

            stuck_count = 0
            route, w, v, cost = result
            if not best_vehicle["used"]:
                best_vehicle["used"] = True
                self.vehicle_used.append(best_vehicle)
                self.total_cost += 400

            best_vehicle["routes"].append((route, w, v, cost))
            self.total_cost += cost
            route_count += 1
            print(f"\r已规划 {route_count} 条路线, 剩余 {len(self.unserved)} 个客户", end="", flush=True)

        print("\n求解完成，用时 {:.1f} 秒".format(time.time() - t_start), flush=True)
        if self.unserved:
            print(f"注意：仍有 {len(self.unserved)} 个客户未被服务（可能因时间窗无法满足）")
            print("未服务客户编号:", [self.customers[i]['id'] for i in self.unserved])
        return self.total_cost, self.vehicle_used

# ==================== 结果输出 ====================
def print_solution(total_cost, vehicles_used):
    print(f"\n最终总成本: {total_cost:.2f} 元\n")
    elec_count = sum(1 for v in vehicles_used if v["type"]["energy"] == "electric")
    fuel_count = sum(1 for v in vehicles_used if v["type"]["energy"] == "fuel")
    for i, v in enumerate(vehicles_used):
        name = v["type"]["name"]
        energy = v["type"]["energy"]
        print(f"车辆{i+1} [{name}] ({'新能源' if energy=='electric' else '燃油'}), 路线数: {len(v['routes'])}")
        for j, (route, w, vol, cost) in enumerate(v['routes']):
            util_w = w / v["type"]["cap_w"] * 100
            util_v = vol / v["type"]["cap_v"] * 100
            path_str = " → ".join(str(n) for n in route)
            print(f"  路线{j+1}: {path_str}")
            print(f"    载重: {util_w:.1f}%  容积: {util_v:.1f}%  成本: {cost:.2f}元")
    print(f"\n总使用车辆: {len(vehicles_used)} (新能源{elec_count}, 燃油{fuel_count})")

# ==================== 预处理过滤不可服务客户 ====================
def filter_impossible_customers(customers):
    """剔除时间窗开始时间 + 服务时间就超过17:00的客户（根本不可能服务）"""
    valid = []
    removed = []
    for c in customers:
        if c['tw_start'] + SERVICE_TIME <= MAX_SHIFT_END:
            valid.append(c)
        else:
            removed.append(c['id'])
    if removed:
        print(f"剔除不可服务客户（时间窗过晚）: {removed}", flush=True)
    return valid

# ==================== main ====================
def main():
    print("=" * 60)
    print("带时间窗的多车型车辆路径问题 (VRPTW) 求解器")
    print("=" * 60, flush=True)

    if not os.path.exists(EXCEL_PATH):
        print(f"错误: 找不到文件 {EXCEL_PATH}")
        return

    raw_cust, dist_mat = load_data(EXCEL_PATH)
    customers = split_customers(raw_cust)
    customers = filter_impossible_customers(customers)
    print(f"可服务客户数: {len(customers)}", flush=True)

    vrp = VRP(customers, dist_mat)
    total_cost, used_vehicles = vrp.solve()
    print_solution(total_cost, used_vehicles)

if __name__ == "__main__":
    main()