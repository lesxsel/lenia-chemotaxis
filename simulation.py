import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

ORBIUM_PATCH = np.array([
    [0,0,0,0,0,0,0.1,0.14,0.1,0,0,0.03,0.03,0,0,0.3,0,0,0,0],
    [0,0,0,0,0,0.08,0.24,0.3,0.3,0.18,0.14,0.15,0.16,0.15,0.09,0.2,0,0,0,0],
    [0,0,0,0,0,0.15,0.34,0.44,0.46,0.38,0.18,0.14,0.11,0.13,0.19,0.18,0.45,0,0,0],
    [0,0,0,0,0.06,0.13,0.39,0.5,0.5,0.37,0.06,0,0,0,0.02,0.16,0.68,0,0,0],
    [0,0,0,0.11,0.17,0.17,0.33,0.4,0.38,0.28,0.14,0,0,0,0,0,0.18,0.42,0,0],
    [0,0,0.09,0.18,0.13,0.06,0.08,0.26,0.32,0.32,0.27,0,0,0,0,0,0,0.82,0,0],
    [0.27,0,0.16,0.12,0,0,0,0.25,0.38,0.44,0.45,0.34,0,0,0,0,0,0.22,0.17,0],
    [0,0.07,0.2,0.02,0,0,0,0.31,0.48,0.57,0.6,0.57,0,0,0,0,0,0,0.49,0],
    [0,0.59,0.19,0,0,0,0,0.2,0.57,0.69,0.76,0.76,0.49,0,0,0,0,0,0.36,0],
    [0,0.58,0.19,0,0,0,0,0,0.67,0.83,0.9,0.92,0.87,0.12,0,0,0,0,0.22,0.07],
    [0,0,0.46,0,0,0,0,0,0.7,0.93,1,1,1,0.61,0,0,0,0,0.18,0.11],
    [0,0,0.82,0,0,0,0,0,0.47,1,1,0.98,1,0.96,0.27,0,0,0,0.19,0.1],
    [0,0,0.46,0,0,0,0,0,0.25,1,1,0.84,0.92,0.97,0.54,0.14,0.04,0.1,0.21,0.05],
    [0,0,0,0.4,0,0,0,0,0.09,0.8,1,0.82,0.8,0.85,0.63,0.31,0.18,0.19,0.2,0.01],
    [0,0,0,0.36,0.1,0,0,0,0.05,0.54,0.86,0.79,0.74,0.72,0.6,0.39,0.28,0.24,0.13,0],
    [0,0,0,0.01,0.3,0.07,0,0,0.08,0.36,0.64,0.7,0.64,0.6,0.51,0.39,0.29,0.19,0.04,0],
    [0,0,0,0,0.1,0.24,0.14,0.1,0.15,0.29,0.45,0.53,0.52,0.46,0.4,0.31,0.21,0.08,0,0],
    [0,0,0,0,0,0.08,0.21,0.21,0.22,0.29,0.36,0.39,0.37,0.33,0.26,0.18,0.09,0,0,0],
    [0,0,0,0,0,0,0.03,0.13,0.19,0.22,0.24,0.24,0.23,0.18,0.13,0.05,0,0,0,0],
    [0,0,0,0,0,0,0,0,0.02,0.06,0.08,0.09,0.07,0.05,0.01,0,0,0,0,0]
], dtype=np.float64)

class LeniaChemotaxisModel:
    def __init__(
        self,
        size=128,
        dt=0.1,
        chi=0.45,
        obstacle_type="bar",       # "none", "bar", "slit", "trap"
        boundary="walled",         # "walled" или "periodic"
        saturation_alpha=3.0,      # Рецепторное насыщение у цели
        repulsion=3.8,             # Упругое скольжение вдоль стен
        target=(30, 56)
    ):
        self.N = size
        self.dt = dt
        self.chi = chi
        self.obstacle_type = obstacle_type
        self.boundary = boundary
        self.saturation_alpha = saturation_alpha
        self.repulsion = repulsion
        self.target = target

        self.R = 13
        self.mu = 0.15
        self.sigma = 0.015

        self.kernel_fft = self._init_kernel_fft()
        self.y_idx, self.x_idx = np.indices((self.N, self.N))
        theta_x = 2.0 * np.pi * self.x_idx / self.N
        theta_y = 2.0 * np.pi * self.y_idx / self.N
        self.sin_x, self.cos_x = np.sin(theta_x), np.cos(theta_x)
        self.sin_y, self.cos_y = np.sin(theta_y), np.cos(theta_y)

        self.A = np.zeros((self.N, self.N), dtype=np.float64)
        self.S = np.zeros((self.N, self.N), dtype=np.float64)
        self.mask = self._build_environment_mask()

        # Поле мягкого упругого отталкивания от границ (радиус 12 px)
        wall_kernel_fft = self._init_wall_kernel_fft(radius=12)
        self.wall_field = np.real(np.fft.ifft2(np.fft.fft2(self.mask.astype(np.float64)) * wall_kernel_fft))

        self.log = {"mass": [], "cx": [], "cy": [], "radius": [], "dist": []}
        self.step_count = 0
        self.capture_step = None

    def _build_environment_mask(self):
        mask = np.zeros((self.N, self.N), dtype=bool)

        if self.boundary == "walled":
            mask[:3, :] = True
            mask[-3:, :] = True
            mask[:, :3] = True
            mask[:, -3:] = True

        if self.obstacle_type == "bar":
            # Центральный барьер, который можно обогнуть с обеих сторон
            mask[56:60, 32:84] = True
        elif self.obstacle_type == "slit":
            # Капилляр с проходом по центру шириной 36 px
            mask[58:62, :42] = True
            mask[58:62, 78:] = True
        elif self.obstacle_type == "trap":
            # Невыпуклое препятствие с плавными боковыми стенками
            mask[54:58, 38:78] = True
            mask[54:68, 38:42] = True
            mask[54:68, 74:78] = True

        return mask

    def _init_kernel_fft(self):
        y, x = np.ogrid[-self.R:self.R, -self.R:self.R]
        r = np.sqrt((1 + x)**2 + (1 + y)**2) / self.R
        k = np.exp(-0.5 * ((r - 0.5) / 0.15)**2)
        k[r > 1.0] = 0.0
        k /= np.sum(k)

        padded = np.zeros((self.N, self.N), dtype=np.float64)
        padded[:k.shape[0], :k.shape[1]] = k
        padded = np.roll(padded, (-(self.R - 1), -(self.R - 1)), axis=(0, 1))
        return np.fft.fft2(padded)

    def _init_wall_kernel_fft(self, radius=12):
        y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
        r = np.sqrt(x**2 + y**2) / radius
        k = np.exp(-2.5 * r**2)
        k[r > 1.0] = 0.0
        padded = np.zeros((self.N, self.N), dtype=np.float64)
        padded[:k.shape[0], :k.shape[1]] = k
        padded = np.roll(padded, (-radius, -radius), axis=(0, 1))
        return np.fft.fft2(padded)
    def reset(self, pos=(90, 56), rot=2):
        self.A.fill(0.0)
        self.S.fill(0.0)
        self.log = {"mass": [], "cx": [], "cy": [], "radius": [], "dist": []}
        self.step_count = 0
        self.capture_step = None

        patch = np.rot90(ORBIUM_PATCH, rot)
        py, px = pos
        h, w = patch.shape
        self.A[py:py + h, px:px + w] = patch
        self.A[self.mask] = 0.0

        # Установление глобального дальнодействующего градиента
        for _ in range(5000):
            self._step_attractant(dt=0.15)

        self._update_metrics()

    def _step_attractant(self, dt=None, Ds=1.3, decay=0.00005):
        step_dt = self.dt if dt is None else dt
        lap = (
            np.roll(self.S, -1, axis=0) + np.roll(self.S, 1, axis=0)
            + np.roll(self.S, -1, axis=1) + np.roll(self.S, 1, axis=1)
            - 4.0 * self.S
        )
        src = np.zeros_like(self.S)
        src[self.target] = 1.2
        self.S = np.clip(self.S + step_dt * (Ds * lap - decay * self.S + src), 0.0, 12.0)
        self.S[self.mask] = 0.0

    def _upwind_advection(self):
        # 1. Направление градиента аттрактанта (закон Вебера — Фехнера)
        grad_sx = 0.5 * (np.roll(self.S, -1, axis=1) - np.roll(self.S, 1, axis=1))
        grad_sy = 0.5 * (np.roll(self.S, -1, axis=0) - np.roll(self.S, 1, axis=0))
        norm_s = np.sqrt(grad_sx**2 + grad_sy**2) + 1e-6

        s_max = float(np.max(self.S)) + 1e-6
        s_rel = self.S / s_max

        # При alpha > 0 в самом центре цели (s_rel > 0.7) пик градиента сглаживается,
        # позволяя солитону устойчиво кружить вокруг цели без коллапса.
        # При alpha = 0 сжатие в центре цели не ограничено -> на высоких chi солитон гибнет.
        damping = 1.0 / (1.0 + (self.saturation_alpha * 0.4) * (s_rel ** 4))


        dir_sx = (grad_sx / norm_s) * damping
        dir_sy = (grad_sy / norm_s) * damping

        # 2. Упругое отталкивание от стен и препятствий
        grad_wx = 0.5 * (np.roll(self.wall_field, -1, axis=1) - np.roll(self.wall_field, 1, axis=1))
        grad_wy = 0.5 * (np.roll(self.wall_field, -1, axis=0) - np.roll(self.wall_field, 1, axis=0))

        vx = (2.5 * self.chi) * dir_sx - (2.2 * self.repulsion) * grad_wx
        vy = (2.5 * self.chi) * dir_sy - (2.2 * self.repulsion) * grad_wy

        # Условие устойчивости Куранта (CFL)
        vx = np.clip(vx, -2.0, 2.0)
        vy = np.clip(vy, -2.0, 2.0)

        flux_x_right = np.where(vx > 0, vx * self.A, vx * np.roll(self.A, -1, axis=1))
        flux_x_left = np.roll(flux_x_right, 1, axis=1)

        flux_y_down = np.where(vy > 0, vy * self.A, vy * np.roll(self.A, -1, axis=0))
        flux_y_up = np.roll(flux_y_down, 1, axis=0)

        return -((flux_x_right - flux_x_left) + (flux_y_down - flux_y_up))

    def step(self):
        self._step_attractant()
        U = np.real(np.fft.ifft2(np.fft.fft2(self.A) * self.kernel_fft))
        growth = 2.0 * np.exp(-((U - self.mu)**2) / (2.0 * self.sigma**2)) - 1.0
        adv = self._upwind_advection()

        self.A = np.clip(self.A + self.dt * (growth + adv), 0.0, 1.0)
        # Мягкое отражение от препятствий без мгновенного уничтожения гало солитона
        self.A[self.mask] *= 0.75


        curr_mass = float(np.sum(self.A))
        if self.saturation_alpha > 0.0 and curr_mass > 2.0:
            self.A *= (73.1 / curr_mass) ** 0.25


        self.step_count += 1
        self._update_metrics()

    def _compute_center_and_radius(self):
        mass = float(np.sum(self.A))
        if mass < 1e-5:
            return np.nan, np.nan, np.nan

        if self.boundary == "walled":
            cx = float(np.sum(self.x_idx * self.A) / mass)
            cy = float(np.sum(self.y_idx * self.A) / mass)
            dx = self.x_idx - cx
            dy = self.y_idx - cy
        else:
            cx = (np.arctan2(np.sum(self.A * self.sin_x), np.sum(self.A * self.cos_x)) % (2.0 * np.pi)) * self.N / (2.0 * np.pi)
            cy = (np.arctan2(np.sum(self.A * self.sin_y), np.sum(self.A * self.cos_y)) % (2.0 * np.pi)) * self.N / (2.0 * np.pi)
            dx = ((self.x_idx - cx + self.N / 2.0) % self.N) - self.N / 2.0
            dy = ((self.y_idx - cy + self.N / 2.0) % self.N) - self.N / 2.0

        radius = float(np.sqrt(np.sum((dx**2 + dy**2) * self.A) / mass))
        return float(cx), float(cy), radius

    def _update_metrics(self):
        mass = float(np.sum(self.A))
        cx, cy, radius = self._compute_center_and_radius()
        self.log["mass"].append(mass)
        self.log["cx"].append(cx)
        self.log["cy"].append(cy)
        self.log["radius"].append(radius)

        dist = self.distance_to_target()
        self.log["dist"].append(dist)

        if self.capture_step is None and not np.isnan(dist) and dist < 14.0:
            self.capture_step = self.step_count

    def distance_to_target(self):
        cx, cy = self.log["cx"][-1], self.log["cy"][-1]
        if np.isnan(cx):
            return np.nan
        ty, tx = self.target
        if self.boundary == "walled":
            dx = cx - tx
            dy = cy - ty
        else:
            dx = ((cx - tx + self.N / 2.0) % self.N) - self.N / 2.0
            dy = ((cy - ty + self.N / 2.0) % self.N) - self.N / 2.0
        return float(np.sqrt(dx**2 + dy**2))
if __name__ == "__main__":
    sim = LeniaChemotaxisModel(chi=0.45, obstacle_type="trap", boundary="walled")
    sim.reset(pos=(90, 56), rot=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    im1 = ax1.imshow(sim.A, cmap="inferno", vmin=0, vmax=1)
    ax1.scatter([sim.target[1]], [sim.target[0]], c="lime", s=60, marker="*", label="Nyşana")

    barrier_overlay = np.ma.masked_where(~sim.mask, np.ones_like(sim.A))
    ax1.imshow(barrier_overlay, cmap="cool", alpha=0.6)
    traj_line, = ax1.plot([], [], color="cyan", lw=1.6, alpha=0.9, label="Traýektoriýa")
    ax1.legend(loc="lower right", fontsize=8)

    im2 = ax2.imshow(sim.S, cmap="viridis")
    ax2.scatter([sim.target[1]], [sim.target[0]], c="red", s=60, marker="*")
    ax2.imshow(barrier_overlay, cmap="Greys", alpha=0.7)

    def animate(i):
        if i > 0:
            sim.step()
        im1.set_data(sim.A)
        im2.set_data(sim.S)
        traj_line.set_data(sim.log["cx"], sim.log["cy"])

        d_now = sim.log["dist"][-1]
        ax1.set_title(f"Ädim t={i} | Massa M={sim.log['mass'][-1]:.1f} | Aralyk={d_now:.1f} px")
        ax2.set_title(f"Attraktant meýdany S (χ={sim.chi}, α={sim.saturation_alpha})")
        return im1, im2, traj_line

    ani = FuncAnimation(fig, animate, frames=850, interval=10, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()
