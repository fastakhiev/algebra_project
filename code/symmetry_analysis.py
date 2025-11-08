from __future__ import annotations
import os
import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import Callable, Dict, List, Tuple, Optional

# ===================== КОНФИГ =====================
# Все визуальные и технические параметры рендера.
CONFIG = {
    "frames": 80,              # количество кадров на анимацию
    "dpi": 140,                # DPI при сохранении изображений
    "figsize": (5, 5),         # размер фигуры (в дюймах)
    "bond_lw": 2.5,            # толщина линий связей
    "atom_label_size": 9,      # размер шрифта меток атомов
    "bg": "white",            # цвет фона
    "outroot": "./symmetry_frames",  # корневая папка для всех кадров
    # параметры отрисовки элементов симметрии
    "axis_lw": 3.0,
    "axis_alpha": 0.9,
    "plane_alpha": 0.20,
    "plane_edge_lw": 1.0,
}


# ===================== ГЕОМЕТРИЧЕСКИЕ УТИЛИТЫ =====================

def normalize(v: np.ndarray) -> np.ndarray:
    """Нормировка вектора v до единичной длины. Если норма = 0, вернуть v как есть."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Матрица поворота Родрига (Rodrigues) вокруг оси 'axis' на угол 'angle_rad' (в радианах)."""
    a = normalize(np.asarray(axis, dtype=float))
    x, y, z = a
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    C = 1 - c
    R = np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])
    return R


def reflect_matrix(normal: np.ndarray) -> np.ndarray:
    """Матрица отражения Хаусхолдера относительно плоскости через начало координат
    с заданной нормалью 'normal'."""
    n = normalize(np.asarray(normal, dtype=float)).reshape(3, 1)
    H = np.eye(3) - 2 * (n @ n.T)
    return H


def improper_rotation_matrix(axis: np.ndarray, n: int) -> np.ndarray:
    """Матрица несобственного вращения S_n: сначала поворот на 2π/n вокруг 'axis',
    затем отражение в плоскости, перпендикулярной этой оси."""
    R = rotation_matrix(axis, 2 * math.pi / n)
    H = reflect_matrix(axis)
    return H @ R


# ===================== ОПИСАНИЕ МОЛЕКУЛ =====================
class Molecule:
    """Простая модель молекулы: список атомов и связей.
    atoms: список пар (символ, координата np.array([x, y, z]))
    bonds: список пар индексов (i, j), указывающих на связующие атомы.
    """
    def __init__(self, name: str, atoms: List[Tuple[str, np.ndarray]], bonds: List[Tuple[int, int]]):
        self.name = name
        self.atoms = atoms   # список вида [("N", np.array([..])), ("H", ...), ...]
        self.bonds = bonds   # список индексов пар связанных атомов

    @property
    def coords(self) -> np.ndarray:
        """Координаты атомов как массив формы (N, 3)."""
        return np.array([p for _, p in self.atoms])

    @property
    def labels(self) -> List[str]:
        """Список химических символов атомов ("N", "H", ...)."""
        return [s for s, _ in self.atoms]

    def copy_with_coords(self, new_coords: np.ndarray) -> "Molecule":
        """Вернуть копию молекулы с заменёнными координатами (символы и связи сохраняются)."""
        new_atoms = [(s, np.array(c)) for (s, _), c in zip(self.atoms, new_coords)]
        return Molecule(self.name, new_atoms, list(self.bonds))


# NH4+: положение водородов по тетраэдрическим направлениям
# (±(1,1,1) с нечётным числом минусов), нормированные до длины 1
NH4_positions = [
    np.array([1, 1, 1], dtype=float),
    np.array([1, -1, -1], dtype=float),
    np.array([-1, 1, -1], dtype=float),
    np.array([-1, -1, 1], dtype=float),
]
NH4_positions = [normalize(v) for v in NH4_positions]
NH4_atoms: List[Tuple[str, np.ndarray]] = [("N", np.zeros(3))] + [("H", v) for v in NH4_positions]
NH4_bonds = [(0, 1), (0, 2), (0, 3), (0, 4)]  # связи N–H
NH4 = Molecule("NH4+ (Td)", NH4_atoms, NH4_bonds)

# NH3Cl (C3v): главная ось — z; Cl вдоль +z; 3 H на окружности вокруг z с шагом 120°
R_H = 1.0
phi0 = math.radians(0)
H_xy = [
    np.array([R_H * math.cos(phi0 + k * 2 * math.pi / 3), R_H * math.sin(phi0 + k * 2 * math.pi / 3), -0.3])
    for k in range(3)
]
N_pos = np.array([0.0, 0.0, 0.0])
Cl_pos = np.array([0.0, 0.0, 1.6])
NH3Cl_atoms: List[Tuple[str, np.ndarray]] = [("N", N_pos)] + [("H", p) for p in H_xy] + [("Cl", Cl_pos)]
NH3Cl_bonds = [(0, 1), (0, 2), (0, 3), (0, 4)]  # связи N–H и N–Cl
NH3Cl = Molecule("NH3Cl (C3v)", NH3Cl_atoms, NH3Cl_bonds)

# ===================== ОТРИСОВКА =====================
# Примерные размеры маркеров атомов для scatter-графика
ATOM_SIZE = {"H": 140, "N": 260, "Cl": 360}


def set_equal_3d(ax, pts: np.ndarray, margin: float = 0.6):
    """Сделать одинаковый масштаб по осям, исходя из точек pts, с отступом margin."""
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) / 2
    span = (maxs - mins).max() / 2 + margin
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    try:
        ax.set_box_aspect([1, 1, 1])  # кубическая область
    except Exception:
        pass
    return center, span


def compute_center_span(pts: np.ndarray, margin: float = 0.6):
    """Рассчитать центр и радиус охвата (span) по набору точек."""
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) / 2
    span = (maxs - mins).max() / 2 + margin
    return center, span


def apply_fixed_limits(ax, center: np.ndarray, span: float):
    """Зафиксировать пределы осей (чтобы картинка не "дрожала" при анимации)."""
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass


def get_unique_labels(labels: List[str]) -> List[str]:
    """Преобразовать ['N','H','H','H','Cl'] → ['N','H1','H2','H3','Cl'] для уникальности подписи."""
    counts: Dict[str, int] = {}
    out: List[str] = []
    for s in labels:
        if s in counts:
            counts[s] += 1
            out.append(f"{s}{counts[s]}")
        else:
            counts[s] = 0
            out.append(s)
    return out


def draw_axis(ax, center: np.ndarray, span: float, axis: np.ndarray, label: Optional[str] = None):
    """Нарисовать ось симметрии как отрезок, проходящий через центр сцены."""
    a = normalize(axis)
    L = span * 2.6
    p0 = center - a * L
    p1 = center + a * L
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], linewidth=CONFIG["axis_lw"], alpha=CONFIG["axis_alpha"])
    if label:
        tip = p1
        ax.text(tip[0], tip[1], tip[2], label, fontsize=10)


def orthonormal_basis_from_normal(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Построить ортонормированный базис (u, v) в плоскости, перпендикулярной нормали n."""
    n = normalize(n)
    # выбираем временный вектор, не параллельный n
    tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = normalize(np.cross(n, tmp))
    v = normalize(np.cross(n, u))
    return u, v


def draw_plane(ax, center: np.ndarray, span: float, normal: np.ndarray, label: Optional[str] = None):
    """Нарисовать полупрозрачную плоскость с нормалью 'normal' и необязательной подписью."""
    n = normalize(normal)
    u, v = orthonormal_basis_from_normal(n)
    L = span * 2.2
    corners = [
        center + (-L) * u + (-L) * v,
        center + (L) * u + (-L) * v,
        center + (L) * u + (L) * v,
        center + (-L) * u + (L) * v,
    ]
    poly = Poly3DCollection([np.array(corners)])
    poly.set_alpha(CONFIG["plane_alpha"])          # прозрачность
    poly.set_edgecolor('k')                         # цвет ребра
    poly.set_linewidth(CONFIG["plane_edge_lw"])    # толщина ребра
    ax.add_collection3d(poly)
    if label:
        # Подпись чуть «над» плоскостью вдоль нормали
        p = center + n * (span * 0.2)
        ax.text(p[0], p[1], p[2], label, fontsize=10)


def draw_molecule(ax, mol: Molecule, show_labels: bool = True):
    """Отрисовать молекулу: связи (линии), атомы (точки), метки (опционально)."""
    coords = mol.coords
    labels = mol.labels

    # Рисуем связи
    for i, j in mol.bonds:
        p, q = coords[i], coords[j]
        ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], linewidth=CONFIG["bond_lw"], alpha=1.0)

    # Рисуем атомы и подписи
    uniq = get_unique_labels(labels)
    for (label, p), lab in zip(mol.atoms, uniq):
        ax.scatter([p[0]], [p[1]], [p[2]], s=ATOM_SIZE.get(label, 160), depthshade=True, alpha=1.0)
        if show_labels:
            ax.text(p[0], p[1], p[2], lab, fontsize=CONFIG["atom_label_size"], zorder=10)


# ===================== ЯДРО АНИМАЦИИ =====================
# MotionFn: функция, которая по исходным координатам и параметру времени t ∈ [0,1]
# возвращает новые координаты (кадр анимации).
MotionFn = Callable[[np.ndarray, float], np.ndarray]


def make_frames(
        mol: Molecule,
        op_name: str,
        motion_fn: MotionFn,
        n_frames: int,
        outdir: str,
        axis: Optional[np.ndarray] = None,
        plane_normal: Optional[np.ndarray] = None,
):
    """Сгенерировать последовательность кадров для заданной операции симметрии.
    - mol: молекула
    - op_name: имя операции (для заголовка и имени папки)
    - motion_fn: функция движения (поворот/отражение/и т.д.)
    - n_frames: число кадров
    - outdir: куда сохранять кадры
    - axis: опциональная ось для визуализации
    - plane_normal: опциональная нормаль плоскости для визуализации
    """
    os.makedirs(outdir, exist_ok=True)
    base = mol.coords
    # Фиксированные пределы во всех кадрах, чтобы избежать «вверх-вниз» дрожания
    fixed_center, fixed_span = compute_center_span(base)

    for f in range(n_frames):
        t = f / (n_frames - 1)
        coords_t = motion_fn(base, t)
        mol_t = mol.copy_with_coords(coords_t)

        plt.close('all')
        fig = plt.figure(figsize=CONFIG["figsize"], dpi=CONFIG["dpi"])
        ax = fig.add_subplot(111, projection='3d', facecolor=CONFIG["bg"])
        ax.set_title(f"{mol.name} — {op_name}  (t={t:.2f})", pad=14)
        draw_molecule(ax, mol_t, show_labels=True)
        apply_fixed_limits(ax, fixed_center, fixed_span)
        center, span = fixed_center, fixed_span
        ax.set_axis_off()

        # Рисуем элементы симметрии (если заданы)
        if axis is not None:
            draw_axis(ax, center, span, axis, label="axis")
        if plane_normal is not None:
            draw_plane(ax, center, span, plane_normal, label="plane")

        # Сохранение кадра
        frame_path = os.path.join(outdir, f"frame_{f:04d}.png")
        fig.savefig(frame_path, bbox_inches='tight')
        plt.close(fig)


# ===================== ШАБЛОНЫ ДВИЖЕНИЙ =====================

def motion_identity(coords: np.ndarray, t: float) -> np.ndarray:
    """Тождественное преобразование: координаты без изменений."""
    return coords.copy()


def motion_rotation_about_axis(axis: np.ndarray, angle_rad: float) -> MotionFn:
    """Плавный поворот вокруг заданной оси на общий угол angle_rad при t→1."""
    axis = np.asarray(axis, dtype=float)

    def fn(coords: np.ndarray, t: float) -> np.ndarray:
        R = rotation_matrix(axis, angle_rad * t)
        return coords @ R.T

    return fn


def motion_reflection(normal: np.ndarray) -> MotionFn:
    """Плавное отражение относительно плоскости с нормалью 'normal'.
    При t=0 — исходные координаты, при t=1 — полностью отражённые."""
    H = reflect_matrix(normal)

    def fn(coords: np.ndarray, t: float) -> np.ndarray:
        target = coords @ H.T
        return (1 - t) * coords + t * target

    return fn


def motion_improper(axis: np.ndarray, n: int) -> MotionFn:
    """Несобственное вращение S_n: сначала поворот на 2π/n, потом отражение в ⟂ плоскости.
    Реализовано как двухэтапная анимация: ~70% времени — поворот, ~30% — отражение."""
    R_full = rotation_matrix(axis, 2 * math.pi / n)
    H = reflect_matrix(axis)

    def fn(coords: np.ndarray, t: float) -> np.ndarray:
        if t <= 0.7:
            t_rot = t / 0.7
            angle = (2 * math.pi / n) * t_rot
            Rt = rotation_matrix(axis, angle)
            return coords @ Rt.T
        else:
            rotated = coords @ R_full.T
            target = rotated @ H.T
            tau = (t - 0.7) / 0.3
            return (1 - tau) * rotated + tau * target

    return fn


# ===================== ПРЕДСТАВИТЕЛЬНЫЕ ОПЕРАЦИИ =====================
# Td (NH4+): несколько типовых преобразований для тетраэдрической группы
Td_ops = [
    {"name": "E (identity)", "motion": motion_identity},
    {"name": "C3 (120° about [1,1,1])", "motion": motion_rotation_about_axis(np.array([1, 1, 1]), 2 * math.pi / 3),
     "axis": np.array([1, 1, 1])},
    {"name": "C2 (180° about z)", "motion": motion_rotation_about_axis(np.array([0, 0, 1]), math.pi),
     "axis": np.array([0, 0, 1])},
    {"name": "S4 (about z)", "motion": motion_improper(np.array([0, 0, 1]), 4), "axis": np.array([0, 0, 1]),
     "plane_normal": np.array([0, 0, 1])},
    {"name": "σd (plane y=x)", "motion": motion_reflection(normal=np.array([1, -1, 0])),
     "plane_normal": np.array([1, -1, 0])},
]

# C3v (NH3Cl): типовые преобразования для группы C3v
C3v_ops = [
    {"name": "E (identity)", "motion": motion_identity},
    {"name": "C3 (120° about z)", "motion": motion_rotation_about_axis(np.array([0, 0, 1]), 2 * math.pi / 3),
     "axis": np.array([0, 0, 1])},
    {"name": "σv (xz-plane)", "motion": motion_reflection(normal=np.array([0, 1, 0])),
     "plane_normal": np.array([0, 1, 0])},
]


# ===================== ПАЙПЛАЙН =====================

def run_all():
    """Запустить генерацию кадров для всех заданных операций обеих молекул."""
    outroot = CONFIG["outroot"]
    frames = CONFIG["frames"]

    # NH4+ (Td)
    td_root = os.path.join(outroot, "NH4_Td")
    for op in Td_ops:
        op_dir = os.path.join(td_root, op["name"].replace(" ", "_"))
        print(f"Rendering {NH4.name}: {op['name']} -> {op_dir}")
        make_frames(NH4, op["name"], op["motion"], frames, op_dir, axis=op.get("axis"),
                    plane_normal=op.get("plane_normal"))

    # NH3Cl (C3v)
    c3v_root = os.path.join(outroot, "NH3Cl_C3v")
    for op in C3v_ops:
        op_dir = os.path.join(c3v_root, op["name"].replace(" ", "_"))
        print(f"Rendering {NH3Cl.name}: {op['name']} -> {op_dir}")
        make_frames(NH3Cl, op["name"], op["motion"], frames, op_dir, axis=op.get("axis"),
                    plane_normal=op.get("plane_normal"))

    print("\nDone. Frame folders are in:", os.path.abspath(outroot))
    print("Чтобы собрать GIF с помощью ffmpeg, например:\n  ffmpeg -r 30 -i frame_%04d.png -vf scale=600:-1 -loop 0 out.gif")


if __name__ == "__main__":
    # Убедимся, что корневая папка существует, затем запускаем пайплайн
    os.makedirs(CONFIG["outroot"], exist_ok=True)
    run_all()
