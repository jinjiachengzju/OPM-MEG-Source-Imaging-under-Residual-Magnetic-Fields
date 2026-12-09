import numpy as np

try:
    import cupy as cp
except ImportError:  
    cp = None


# 根据输入数组自动选择 NumPy 或 CuPy，确保所有物理公式可在 CPU/GPU 上复用。
def _xp(*arrays):
    if cp is not None:
        for array in arrays:
            if isinstance(array, cp.ndarray):
                return cp
    return np


# 主轴增益由局部三轴残余场和半高半宽共同决定，结果按通道逐元素计算。
def calc_gi(Bx0, By0, Bz0, delta_B_HWHM):
    """Calculate the normalized y-axis gain attenuation g_i."""
    xp = _xp(Bx0, By0, Bz0)
    delta = xp.asarray(delta_B_HWHM, dtype=float)
    Bx0 = xp.asarray(Bx0, dtype=float)
    By0 = xp.asarray(By0, dtype=float)
    Bz0 = xp.asarray(Bz0, dtype=float)

    B2 = Bx0**2 + By0**2 + Bz0**2
    numerator = delta**2 * (delta**2 + Bx0**2 - By0**2 + Bz0**2)
    numerator += 2.0 * delta * Bx0 * By0 * Bz0
    denominator = (delta**2 + B2) ** 2
    return numerator / denominator


# 两个串扰比描述 x、z 方向磁场投影到 y 测量轴的相对响应。
def calc_alpha_x(Bx0, By0, Bz0, delta_B_HWHM):
    """Calculate the x-to-y crosstalk ratio alpha_x."""
    xp = _xp(Bx0, By0, Bz0)
    delta = xp.asarray(delta_B_HWHM, dtype=float)
    Bx0 = xp.asarray(Bx0, dtype=float)
    By0 = xp.asarray(By0, dtype=float)
    Bz0 = xp.asarray(Bz0, dtype=float)

    numerator = Bz0 * (delta**2 - Bx0**2 + By0**2 + Bz0**2)
    numerator += 2.0 * delta * Bx0 * By0
    denominator = delta * (delta**2 + Bx0**2 - By0**2 + Bz0**2)
    denominator += 2.0 * Bx0 * By0 * Bz0
    return -numerator / denominator


def calc_alpha_z(Bx0, By0, Bz0, delta_B_HWHM):
    """Calculate the z-to-y crosstalk ratio alpha_z."""
    xp = _xp(Bx0, By0, Bz0)
    delta = xp.asarray(delta_B_HWHM, dtype=float)
    Bx0 = xp.asarray(Bx0, dtype=float)
    By0 = xp.asarray(By0, dtype=float)
    Bz0 = xp.asarray(Bz0, dtype=float)

    numerator = Bx0 * (delta**2 + Bx0**2 + By0**2 - Bz0**2)
    numerator += 2.0 * delta * By0 * Bz0
    denominator = delta * (delta**2 + Bx0**2 - By0**2 + Bz0**2)
    denominator += 2.0 * Bx0 * By0 * Bz0
    return -numerator / denominator


# 对角矩阵形式便于直接左乘导联场，分别表示主轴增益和两条串扰通道。
def calc_Gy(Bx0, By0, Bz0, delta_B_HWHM):
    """Calculate Gy = diag(g_i)."""
    gi = calc_gi(Bx0, By0, Bz0, delta_B_HWHM)
    xp = _xp(gi)
    return xp.diag(gi)


def calc_Gx_to_y(Bx0, By0, Bz0, gi, delta_B_HWHM):
    """Calculate Gx->y = diag(g_i * alpha_x,i)."""
    alpha_x = calc_alpha_x(Bx0, By0, Bz0, delta_B_HWHM)
    xp = _xp(gi, alpha_x)
    return xp.diag(gi * alpha_x)


def calc_Gz_to_y(Bx0, By0, Bz0, gi, delta_B_HWHM):
    """Calculate Gz->y = diag(g_i * alpha_z,i)."""
    alpha_z = calc_alpha_z(Bx0, By0, Bz0, delta_B_HWHM)
    xp = _xp(gi, alpha_z)
    return xp.diag(gi * alpha_z)
