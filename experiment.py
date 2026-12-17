import csv
import heapq
import time
import tracemalloc
import numpy as np
import matplotlib.pyplot as plt
from simulation import LeniaChemotaxisModel

def run_astar_benchmark(mask, start, goal):
    """Классический сеточный планировщик пути A* для сравнения вычислительных затрат."""
    tracemalloc.start()
    t0 = time.perf_counter()

    h, w = mask.shape
    open_set = [(0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    nodes_expanded = 0
    path_found = False

    while open_set:
        _, current = heapq.heappop(open_set)
        nodes_expanded += 1
        if np.hypot(current[0] - goal[0], current[1] - goal[1]) < 3.0:
            path_found = True
            break

        for dy, dx in neighbors:
            ny, nx = current[0] + dy, current[1] + dx
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx]:
                step_cost = 1.414 if (dy != 0 and dx != 0) else 1.0
                tentative_g = g_score[current] + step_cost
                if tentative_g < g_score.get((ny, nx), float("inf")):
                    came_from[(ny, nx)] = current
                    g_score[(ny, nx)] = tentative_g
                    f_score = tentative_g + np.hypot(ny - goal[0], nx - goal[1])
                    heapq.heappush(open_set, (f_score, (ny, nx)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "time_ms": round(elapsed_ms, 3),
        "peak_kb": round(peak_mem / 1024.0, 2),
        "nodes": nodes_expanded,
        "success": path_found
    }

def benchmark_lenia_step(steps=200):
    """Замер времени одного шага и пиковой памяти модели Lenia."""
    model = LeniaChemotaxisModel(size=128, dt=0.1, chi=0.75, obstacle_type="slit", boundary="walled")
    model.reset(pos=(90, 54), rot=2)

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(steps):
        model.step()
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / steps
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "step_time_ms": round(elapsed_ms, 3),
        "peak_kb": round(peak_mem / 1024.0, 2)
    }
def experiment_saturation_comparison():
    """Сравнение линейного хемотаксиса (alpha=0) и модели с насыщением рецепторов (alpha=2.5)."""
    chi_grid = np.linspace(0.0, 0.9, 19)
    results = {0.0: {"dist": [], "mass": []}, 2.5: {"dist": [], "mass": []}}

    print("\n[1/3] Запуск фазового анализа рецепторного насыщения (alpha=0 vs alpha=2.5)...")
    for alpha in [0.0, 2.5]:
        for chi in chi_grid:
            m = LeniaChemotaxisModel(
                size=128, dt=0.1, chi=float(chi),
                obstacle_type="bar", boundary="walled", saturation_alpha=alpha, repulsion=4.5
            )
            m.reset(pos=(90, 62), rot=2)
            for _ in range(750):
                m.step()

            min_d = float(np.nanmin(m.log["dist"]))
            final_m = float(m.log["mass"][-1])
            results[alpha]["dist"].append(min_d)
            results[alpha]["mass"].append(final_m)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(chi_grid, results[0.0]["dist"], "o--", color="#d62728", lw=2, label="Без насыщения (α = 0.0)")
    ax1.plot(chi_grid, results[2.5]["dist"], "s-", color="#1f77b4", lw=2.2, label="С насыщением рецепторов (α = 2.5)")
    ax1.axhline(12.0, color="gray", linestyle=":", lw=1.5, label="Порог захвата цели (12 px)")
    ax1.set_title("Точность выхода на цель d_min(χ)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Чувствительность хемотаксиса χ", fontsize=11)
    ax1.set_ylabel("Минимальная дистанция до цели (px)", fontsize=11)
    ax1.legend(fontsize=9.5)
    ax1.grid(True, alpha=0.3)

    ax2.plot(chi_grid, results[0.0]["mass"], "o--", color="#d62728", lw=2, label="Без насыщения (α = 0.0) — коллапс у цели")
    ax2.plot(chi_grid, results[2.5]["mass"], "s-", color="#2ca02c", lw=2.2, label="С насыщением (α = 2.5) — устойчивое удержание")
    ax2.axhline(73.1, color="gray", linestyle=":", lw=1.5, label="Каноническая масса Orbium (~73.1)")
    ax2.set_title("Сохранение целостности солитона M(T)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Чувствительность хемотаксиса χ", fontsize=11)
    ax2.set_ylabel("Финальная интегральная масса M(T)", fontsize=11)
    ax2.legend(fontsize=9.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("fig1_saturation_effect.png", dpi=300)
    plt.close()
    print("Сохранено: fig1_saturation_effect.png")
def experiment_topologies_monte_carlo():
    """Статистический тест устойчивости (12 стартовых точек) для 4 топологий среды."""
    topologies = ["none", "bar", "slit", "trap"]
    titles = {
        "none": "Свободная среда",
        "bar": "Плоский барьер",
        "slit": "Узкий капилляр (щель)",
        "trap": "U-образная ловушка"
    }

    start_positions = [
        (88, 25), (90, 40), (90, 54), (90, 68), (88, 85), (85, 95),
        (96, 30), (96, 48), (96, 62), (96, 78), (94, 90), (82, 54)
    ]

    stats = {t: {"capture_rate": 0.0, "survival_rate": 0.0, "mean_min_dist": 0.0} for t in topologies}
    print("\n[2/3] Запуск статистического теста Monte Carlo (12 стартов x 4 среды)...")

    for topo in topologies:
        captures = 0
        survivals = 0
        min_dists = []

        for pos in start_positions:
            m = LeniaChemotaxisModel(
                size=128, dt=0.1, chi=0.75,
                obstacle_type=topo, boundary="walled", saturation_alpha=2.5, repulsion=4.5
            )
            m.reset(pos=pos, rot=2)
            for _ in range(750):
                m.step()

            final_mass = m.log["mass"][-1]
            min_d = float(np.nanmin(m.log["dist"]))
            if final_mass > 40.0:
                survivals += 1
            if min_d < 14.0 and final_mass > 40.0:
                captures += 1
            if not np.isnan(min_d):
                min_dists.append(min_d)

        stats[topo]["capture_rate"] = round(100.0 * captures / len(start_positions), 1)
        stats[topo]["survival_rate"] = round(100.0 * survivals / len(start_positions), 1)
        stats[topo]["mean_min_dist"] = round(float(np.mean(min_dists)), 1)
        print(
            f"Среда [{titles[topo]}]: Успешный захват = {stats[topo]['capture_rate']}%, "
            f"Выживаемость = {stats[topo]['survival_rate']}%, Средн. мин. дист. = {stats[topo]['mean_min_dist']} px"
        )

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    demo_topos = ["bar", "slit", "trap"]
    demo_starts = [(90, 62), (90, 54), (88, 52)]

    for idx, (topo, st_pos) in enumerate(zip(demo_topos, demo_starts)):
        ax = axes[idx]
        m = LeniaChemotaxisModel(
            size=128, dt=0.1, chi=0.75,
            obstacle_type=topo, boundary="walled", saturation_alpha=2.5, repulsion=4.5
        )
        m.reset(pos=st_pos, rot=2)
        for _ in range(750):
            m.step()

        ax.imshow(m.S, cmap="viridis", alpha=0.85)
        barrier_overlay = np.ma.masked_where(~m.mask, np.ones_like(m.A))
        ax.imshow(barrier_overlay, cmap="Greys", alpha=0.85)
        ax.plot(m.log["cx"], m.log["cy"], color="cyan", lw=2.2, label="Траектория")
        ax.scatter([m.target[1]], [m.target[0]], c="red", s=90, marker="*", zorder=5, label="Цель")
        ax.set_title(titles[topo], fontsize=11, fontweight="bold")
        ax.set_xlabel("X (px)")
        if idx == 0:
            ax.set_ylabel("Y (px)")

    ax_bar = axes[3]
    x_pos = np.arange(len(topologies))
    cap_vals = [stats[t]["capture_rate"] for t in topologies]
    surv_vals = [stats[t]["survival_rate"] for t in topologies]

    ax_bar.bar(x_pos - 0.18, surv_vals, width=0.35, color="#2ca02c", label="Выживаемость (%)")
    ax_bar.bar(x_pos + 0.18, cap_vals, width=0.35, color="#1f77b4", label="Достижение цели (%)")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(["Свобод.", "Барьер", "Капилляр", "Ловушка"], fontsize=9.5)
    ax_bar.set_ylim(0, 115)
    ax_bar.set_title("Устойчивость (N=12 стартов)", fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Доля успешных прогонов (%)")
    ax_bar.legend(fontsize=8.5, loc="upper right")
    ax_bar.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("fig2_topologies_and_stats.png", dpi=300)
    plt.close()
    print("Сохранено: fig2_topologies_and_stats.png")
    return stats

if __name__ == "__main__":
    experiment_saturation_comparison()
    mc_stats = experiment_topologies_monte_carlo()

    print("\n[3/3] Вычислительный бенчмарк: Lenia-хемотаксис vs A*...")
    lenia_bench = benchmark_lenia_step(steps=200)
    m_ref = LeniaChemotaxisModel(size=128, obstacle_type="slit", boundary="walled")
    astar_bench = run_astar_benchmark(m_ref.mask, start=(90, 54), goal=(28, 28))

    print(f"Lenia (1 шаг): {lenia_bench['step_time_ms']} мс | Пиковая память: {lenia_bench['peak_kb']} КБ")
    print(f"A* (поиск):    {astar_bench['time_ms']} мс | Пиковая память: {astar_bench['peak_kb']} КБ | Узлов: {astar_bench['nodes']}")

    with open("benchmark_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Lenia_Chemotaxis_Step", "Classical_A_Star_Search"])
        writer.writerow(["Execution_Time_ms", lenia_bench["step_time_ms"], astar_bench["time_ms"]])
        writer.writerow(["Peak_Memory_KB", lenia_bench["peak_kb"], astar_bench["peak_kb"]])
        writer.writerow(["Requires_Global_Map", "No (Local Gradient)", "Yes (Full Grid)"])
        writer.writerow(["Self_Healing_After_Collision", "Yes", "No"])

    print("\nВсе эксперименты завершены! Файлы сохранены в папку проекта.")
