import numpy as np


# 这些适配函数在 NumPy 与 CuPy 后端之间转换数组，并统一泵浦轴的归一化规则。
def _to_numpy(array, backend_to_cpu):
    return np.asarray(backend_to_cpu(array), dtype=float)


def _return_backend(array, xp_module):
    if xp_module is None or xp_module is np:
        return array
    return xp_module.asarray(array)


def _get_xp(xp_module=None):
    if xp_module is None:
        return np
    return xp_module


def _as_backend(array, xp):
    if xp is np:
        return np.asarray(array, dtype=float)
    return xp.asarray(array, dtype=float)


def _normalized_pump_axis(pump_axis):
    if pump_axis is None:
        pump_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    pump_axis = np.asarray(pump_axis, dtype=float)
    norm = np.linalg.norm(pump_axis)
    if norm == 0.0:
        raise ValueError("pump_axis must be nonzero")
    return pump_axis / norm


# 根据纵向极化计算核自旋减速因子及自旋交换弛豫率，标量与批量接口保持同一公式。
def calc_q_p(P_parallel):
    P_parallel = float(np.clip(P_parallel, -0.999999999, 0.999999999))
    return 4.0 / (2.0 - 4.0 / (3.0 + P_parallel**2))


def _normalized_pump_axis_backend(pump_axis, xp):
    if pump_axis is None:
        pump_axis = xp.asarray([0.0, 0.0, 1.0], dtype=float)
    else:
        pump_axis = _as_backend(pump_axis, xp)
    norm = xp.linalg.norm(pump_axis)
    norm_float = float(norm.get()) if hasattr(norm, "get") else float(norm)
    if norm_float == 0.0:
        raise ValueError("pump_axis must be nonzero")
    return pump_axis / norm


def calc_q_p_vec(P_parallel, xp):
    P_parallel = xp.clip(P_parallel, -0.999999999, 0.999999999)
    return 4.0 / (2.0 - 4.0 / (3.0 + P_parallel**2))


def calc_rse(P_parallel, B_vec_T, gamma_rad_per_T=2 * np.pi * 28e9, tse=1.261e-5, nuclear_spin=1.5):
    I = float(nuclear_spin)
    B_norm = float(np.linalg.norm(B_vec_T))

    w0 = gamma_rad_per_T * B_norm / (2.0 * I + 1.0)
    P = float(np.clip(P_parallel, -0.999999999, 0.999999999))

    if abs(P) < 1e-12:
        alpha_a = (4.0 * I * (I + 1.0) + 3.0) / (3.0 * (2.0 * I + 1.0) ** 2)
        alpha_a += 1.0 / (2.0 * I + 1.0)
        alpha_b = (4.0 * I * (I + 1.0) + 3.0) / (3.0 * (2.0 * I + 1.0) ** 2)
        alpha_b -= 1.0 / (2.0 * I + 1.0)
    else:
        beta = np.log((1.0 + P) / (1.0 - P))

        alpha_a = (
            2.0
            * (
                (I + 1.0) * np.cosh(beta * (I + 1.0)) * np.sinh(beta / 2.0)
                - 0.5 * np.sinh(beta * (I + 1.0)) * np.cosh(beta / 2.0)
            )
            / (
                (2.0 * I + 1.0) ** 2
                * np.sinh(beta * (2.0 * I + 1.0) / 2.0)
                * np.sinh(beta / 2.0) ** 2
            )
        )

        alpha_b = (
            2.0
            * (
                I * np.cosh(beta * I) * np.sinh(beta / 2.0)
                - 0.5 * np.sinh(beta * I) * np.cosh(beta / 2.0)
            )
            / (
                (2.0 * I + 1.0) ** 2
                * np.sinh(beta * (2.0 * I + 1.0) / 2.0)
                * np.sinh(beta / 2.0) ** 2
            )
        )

    discriminant = (
        (alpha_a + alpha_b) ** 2
        - 4.0 * w0**2 * tse**2
        - 4.0 * w0 * tse * (alpha_a - alpha_b) * 1j
    )
    gamma_transverse = (
        1.0
        / (2.0 * tse)
        * ((alpha_a + alpha_b) - np.sqrt(discriminant + 0j))
    )
    Rse = float(np.real(gamma_transverse))
    return max(Rse, 0.0)


def calc_rse_vec(P_parallel, B_vec_T, gamma_rad_per_T, tse, nuclear_spin=1.5, xp=np):
    I = float(nuclear_spin)
    B_norm = xp.linalg.norm(B_vec_T, axis=1)
    w0 = gamma_rad_per_T * B_norm / (2.0 * I + 1.0)
    P = xp.clip(P_parallel, -0.999999999, 0.999999999)

    alpha_a_small = (4.0 * I * (I + 1.0) + 3.0) / (3.0 * (2.0 * I + 1.0) ** 2)
    alpha_a_small += 1.0 / (2.0 * I + 1.0)
    alpha_b_small = (4.0 * I * (I + 1.0) + 3.0) / (3.0 * (2.0 * I + 1.0) ** 2)
    alpha_b_small -= 1.0 / (2.0 * I + 1.0)

    safe_P = xp.where(xp.abs(P) < 1e-12, 1e-12, P)
    beta = xp.log((1.0 + safe_P) / (1.0 - safe_P))
    sinh_half = xp.sinh(beta / 2.0)
    denominator = (
        (2.0 * I + 1.0) ** 2
        * xp.sinh(beta * (2.0 * I + 1.0) / 2.0)
        * sinh_half**2
    )

    alpha_a_general = (
        2.0
        * (
            (I + 1.0) * xp.cosh(beta * (I + 1.0)) * sinh_half
            - 0.5 * xp.sinh(beta * (I + 1.0)) * xp.cosh(beta / 2.0)
        )
        / denominator
    )
    alpha_b_general = (
        2.0
        * (
            I * xp.cosh(beta * I) * sinh_half
            - 0.5 * xp.sinh(beta * I) * xp.cosh(beta / 2.0)
        )
        / denominator
    )

    small = xp.abs(P) < 1e-12
    alpha_a = xp.where(small, alpha_a_small, alpha_a_general)
    alpha_b = xp.where(small, alpha_b_small, alpha_b_general)

    discriminant = (
        (alpha_a + alpha_b) ** 2
        - 4.0 * w0**2 * tse**2
        - 4.0 * w0 * tse * (alpha_a - alpha_b) * 1j
    )
    gamma_transverse = (
        1.0
        / (2.0 * tse)
        * ((alpha_a + alpha_b) - xp.sqrt(discriminant + 0j))
    )
    Rse = xp.real(gamma_transverse)
    return xp.maximum(Rse, 0.0)


# 总弛豫率由泵浦、壁碰撞和自旋交换项组成，并与极化状态自洽耦合。
def calc_dynamic_q_rtotal(
    P,
    B_vec_T,
    gamma_rad_per_T,
    tse,
    t2_allbut_rse,
    nuclear_spin=1.5,
    pump_axis=None,
):
    pump_axis = _normalized_pump_axis(pump_axis)
    P_parallel = float(np.dot(P, pump_axis))
    P_parallel = float(np.clip(P_parallel, -0.999999999, 0.999999999))
    q_p = calc_q_p(P_parallel)
    Rse = calc_rse(
        P_parallel=P_parallel,
        B_vec_T=B_vec_T,
        gamma_rad_per_T=gamma_rad_per_T,
        tse=tse,
        nuclear_spin=nuclear_spin,
    )
    Rtotal = Rse + 1.0 / t2_allbut_rse
    return q_p, Rtotal, Rse, P_parallel


def calc_dynamic_q_rtotal_vec(
    P,
    B_vec_T,
    gamma_rad_per_T,
    tse,
    t2_allbut_rse,
    nuclear_spin=1.5,
    pump_axis=None,
    xp=np,
):
    pump_axis = _normalized_pump_axis_backend(pump_axis, xp)
    P_parallel = xp.sum(P * pump_axis[None, :], axis=1)
    P_parallel = xp.clip(P_parallel, -0.999999999, 0.999999999)
    q_p = calc_q_p_vec(P_parallel, xp)
    Rse = calc_rse_vec(
        P_parallel=P_parallel,
        B_vec_T=B_vec_T,
        gamma_rad_per_T=gamma_rad_per_T,
        tse=tse,
        nuclear_spin=nuclear_spin,
        xp=xp,
    )
    Rtotal = Rse + 1.0 / t2_allbut_rse
    return q_p, Rtotal, Rse, P_parallel


# Bloch 方程右端同时支持单通道和批量通道，以便在蒙特卡洛流程中复用。
def cross_rows(A, B, xp):
    return xp.stack(
        (
            A[:, 1] * B[:, 2] - A[:, 2] * B[:, 1],
            A[:, 2] * B[:, 0] - A[:, 0] * B[:, 2],
            A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0],
        ),
        axis=1,
    )


def bloch_rhs(
    P,
    B_vec,
    gamma_rad_per_T,
    R2,
    q_const,
    param_mode="fixed",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
):
    """Bloch RHS for local axes x=detection, y=sensitive, z=pump."""
    pump_axis = _normalized_pump_axis(pump_axis)
    if param_mode == "fixed":
        Rop = R2 if rpump_rate is None else rpump_rate
        return (gamma_rad_per_T * np.cross(P, B_vec) + Rop * pump_axis - R2 * P) / q_const

    if param_mode == "dynamic":
        if rpump_rate is None:
            rpump_rate = 0.8 / t2_allbut_rse

        
        q_p, Rtotal, _Rse, _P_parallel = calc_dynamic_q_rtotal(
            P=P,
            B_vec_T=B_vec,
            gamma_rad_per_T=gamma_rad_per_T,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
        )
        return (gamma_rad_per_T * np.cross(P, B_vec) - Rtotal * P + rpump_rate * pump_axis) / q_p

    raise ValueError(f"Unknown param_mode: {param_mode}")


def bloch_rhs_vec(
    P,
    B_vec,
    gamma_rad_per_T,
    R2,
    q_const,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    xp=np,
    rhs_param_update_mode="instantaneous",
    baseline_q_p=None,
    baseline_Rtotal=None,
):
    pump_axis = _normalized_pump_axis_backend(pump_axis, xp)
    if param_mode == "fixed":
        Rop = R2 if rpump_rate is None else rpump_rate
        return (
            gamma_rad_per_T * cross_rows(P, B_vec, xp)
            + Rop * pump_axis[None, :]
            - R2 * P
        ) / q_const

    if param_mode == "dynamic":
        if rpump_rate is None:
            rpump_rate = 0.8 / t2_allbut_rse
        
        
        if rhs_param_update_mode == "baseline":
            if baseline_q_p is None or baseline_Rtotal is None:
                raise ValueError("baseline_q_p and baseline_Rtotal are required for baseline RHS mode")
            q_p = _as_backend(baseline_q_p, xp).reshape(-1)
            Rtotal = _as_backend(baseline_Rtotal, xp).reshape(-1)
        elif rhs_param_update_mode == "instantaneous":
            q_p, Rtotal, _Rse, _P_parallel = calc_dynamic_q_rtotal_vec(
                P=P,
                B_vec_T=B_vec,
                gamma_rad_per_T=gamma_rad_per_T,
                tse=tse,
                t2_allbut_rse=t2_allbut_rse,
                nuclear_spin=nuclear_spin,
                pump_axis=pump_axis,
                xp=xp,
            )
        else:
            raise ValueError(f"Unknown rhs_param_update_mode: {rhs_param_update_mode}")
        return (
            gamma_rad_per_T * cross_rows(P, B_vec, xp)
            - Rtotal[:, None] * P
            + rpump_rate * pump_axis[None, :]
        ) / q_p[:, None]

    raise ValueError(f"Unknown param_mode: {param_mode}")


# 四阶 Runge–Kutta 步进器对极化状态积分，向量化版本沿通道维度并行计算。
def rk4_step(
    P,
    B_start,
    B_end,
    dt,
    gamma_rad_per_T,
    R2,
    q_const,
    param_mode="fixed",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
):
    """One RK4 step with the magnetic field linearly interpolated in time."""
    B_mid = 0.5 * (B_start + B_end)
    k1 = bloch_rhs(
        P,
        B_start,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
    )
    k2 = bloch_rhs(
        P + 0.5 * dt * k1,
        B_mid,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
    )
    k3 = bloch_rhs(
        P + 0.5 * dt * k2,
        B_mid,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
    )
    k4 = bloch_rhs(
        P + dt * k3,
        B_end,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
    )
    return P + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_step_vec(
    P,
    B_start,
    B_end,
    dt,
    gamma_rad_per_T,
    R2,
    q_const,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    xp=np,
    rhs_param_update_mode="instantaneous",
    baseline_q_p=None,
    baseline_Rtotal=None,
):
    B_mid = 0.5 * (B_start + B_end)
    k1 = bloch_rhs_vec(
        P,
        B_start,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
        xp,
        rhs_param_update_mode,
        baseline_q_p,
        baseline_Rtotal,
    )
    k2 = bloch_rhs_vec(
        P + 0.5 * dt * k1,
        B_mid,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
        xp,
        rhs_param_update_mode,
        baseline_q_p,
        baseline_Rtotal,
    )
    k3 = bloch_rhs_vec(
        P + 0.5 * dt * k2,
        B_mid,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
        xp,
        rhs_param_update_mode,
        baseline_q_p,
        baseline_Rtotal,
    )
    k4 = bloch_rhs_vec(
        P + dt * k3,
        B_end,
        gamma_rad_per_T,
        R2,
        q_const,
        param_mode,
        rpump_rate,
        tse,
        t2_allbut_rse,
        nuclear_spin,
        pump_axis,
        xp,
        rhs_param_update_mode,
        baseline_q_p,
        baseline_Rtotal,
    )
    return P + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# 静态稳态可直接求解或通过时间积分获得，后者用于检验非线性弛豫下的收敛。
def steady_state_P(Bx, By, Bz, gamma_rad_per_T, R2):
    """Solve the steady-state polarization for a static local field."""
    B_vec = np.array([Bx, By, Bz], dtype=float)
    cross_matrix = np.array(
        [
            [0.0, B_vec[2], -B_vec[1]],
            [-B_vec[2], 0.0, B_vec[0]],
            [B_vec[1], -B_vec[0], 0.0],
        ]
    )
    s = np.array([0.0, 0.0, 1.0])
    lhs = gamma_rad_per_T * cross_matrix - R2 * np.eye(3)
    rhs = -R2 * s
    return np.linalg.solve(lhs, rhs)


def integrate_static_steady_state(
    B_vec,
    gamma_rad_per_T,
    R2,
    q_const,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    warmup_s=0.2,
    dt=1e-5,
    initial_P=None,
):
    if initial_P is None:
        P = np.zeros(3, dtype=float)
    else:
        P = np.asarray(initial_P, dtype=float).copy()

    n_steps = int(np.ceil(warmup_s / dt))
    for _ in range(n_steps):
        P = rk4_step(
            P=P,
            B_start=B_vec,
            B_end=B_vec,
            dt=dt,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
        )
    return P


def integrate_static_steady_state_vec(
    B_vec,
    gamma_rad_per_T,
    R2,
    q_const,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    warmup_s=0.2,
    dt=1e-5,
    initial_P=None,
    xp=np,
    warmup_mode="fixed",
    warmup_min_s=0.01,
    conv_check_every=100,
    conv_atol=1e-10,
    conv_rtol=1e-8,
    return_steps=False,
):
    B_vec = _as_backend(B_vec, xp)
    M = B_vec.shape[0]
    if initial_P is None:
        P = xp.zeros((M, 3), dtype=float)
    else:
        P = _as_backend(initial_P, xp).copy()

    if warmup_mode not in {"fixed", "adaptive"}:
        raise ValueError(f"Unknown warmup_mode: {warmup_mode}")
    n_steps = int(np.ceil(warmup_s / dt))
    n_steps_min = int(np.ceil(warmup_min_s / dt))
    steps_used = n_steps
    P_prev_check = P.copy()
    for step_idx in range(n_steps):
        P = rk4_step_vec(
            P=P,
            B_start=B_vec,
            B_end=B_vec,
            dt=dt,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            xp=xp,
            rhs_param_update_mode="instantaneous",
            baseline_q_p=None,
            baseline_Rtotal=None,
        )
        if (
            warmup_mode == "adaptive"
            and step_idx + 1 >= n_steps_min
            and (step_idx + 1) % conv_check_every == 0
        ):
            diff = xp.max(xp.linalg.norm(P - P_prev_check, axis=1))
            scale = xp.max(xp.linalg.norm(P, axis=1))
            tol = conv_atol + conv_rtol * scale
            if _backend_scalar_to_float(diff) <= _backend_scalar_to_float(tol):
                steps_used = step_idx + 1
                break
            P_prev_check = P.copy()
    if return_steps:
        return P, steps_used
    return P


# 零场灵敏度提供响应归一化基准，动态半高半宽则由完整响应曲线数值确定。
def zero_field_sensitivity(
    delta_B_hwhm,
    gamma_rad_per_T=2 * np.pi * 28e9,
    R2=None,
    q_const=1.0,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    warmup_s=0.2,
):
    if R2 is None:
        R2 = gamma_rad_per_T * delta_B_hwhm
    eps = 1e-4 * delta_B_hwhm
    if param_mode == "fixed":
        P_plus = steady_state_P(0.0, eps, 0.0, gamma_rad_per_T, R2)
        P_minus = steady_state_P(0.0, -eps, 0.0, gamma_rad_per_T, R2)
    else:
        dt = min(1e-5, warmup_s / 1000.0)
        P_plus = integrate_static_steady_state(
            B_vec=np.array([0.0, eps, 0.0], dtype=float),
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            warmup_s=warmup_s,
            dt=dt,
        )
        P_minus = integrate_static_steady_state(
            B_vec=np.array([0.0, -eps, 0.0], dtype=float),
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            warmup_s=warmup_s,
            dt=dt,
        )
    return (P_plus[0] - P_minus[0]) / (2.0 * eps)


def zero_field_sensitivity_vec(
    delta_B_hwhm,
    gamma_rad_per_T=2 * np.pi * 28e9,
    R2=None,
    q_const=1.0,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    warmup_s=0.2,
    xp=np,
):
    if R2 is None:
        R2 = gamma_rad_per_T * delta_B_hwhm
    eps = 1e-4 * delta_B_hwhm
    if param_mode == "fixed":
        return zero_field_sensitivity(
            delta_B_hwhm=delta_B_hwhm,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            warmup_s=warmup_s,
        )

    dt = min(1e-5, warmup_s / 1000.0)
    B_plus = xp.asarray([[0.0, eps, 0.0]], dtype=float)
    B_minus = xp.asarray([[0.0, -eps, 0.0]], dtype=float)
    P_plus = integrate_static_steady_state_vec(
        B_vec=B_plus,
        gamma_rad_per_T=gamma_rad_per_T,
        R2=R2,
        q_const=q_const,
        param_mode=param_mode,
        rpump_rate=rpump_rate,
        tse=tse,
        t2_allbut_rse=t2_allbut_rse,
        nuclear_spin=nuclear_spin,
        pump_axis=pump_axis,
        warmup_s=warmup_s,
        dt=dt,
        xp=xp,
    )
    P_minus = integrate_static_steady_state_vec(
        B_vec=B_minus,
        gamma_rad_per_T=gamma_rad_per_T,
        R2=R2,
        q_const=q_const,
        param_mode=param_mode,
        rpump_rate=rpump_rate,
        tse=tse,
        t2_allbut_rse=t2_allbut_rse,
        nuclear_spin=nuclear_spin,
        pump_axis=pump_axis,
        warmup_s=warmup_s,
        dt=dt,
        xp=xp,
    )
    return (P_plus[0, 0] - P_minus[0, 0]) / (2.0 * eps)


def compute_effective_hwhm_absolute(
    Bx0,
    By0,
    Bz0,
    gamma_rad_per_T,
    rpump_rate,
    tse,
    t2_allbut_rse,
    nuclear_spin,
    pump_axis,
    backend_to_cpu,
    xp_module=None,
    baseline_warmup_s=0.2,
    q_const=1.0,
    min_hwhm_T=None,
    return_debug=False,
    use_vectorized=True,
    baseline_warmup_mode="fixed",
    baseline_warmup_min_s=0.01,
    baseline_conv_check_every=100,
    baseline_conv_atol=1e-10,
    baseline_conv_rtol=1e-8,
):
    """
    Compute channel-wise absolute physical HWHM linewidth for inverse models.

    For each sensor channel, the static residual field is:
        B0_m = [Bx0_m, By0_m, Bz0_m]

    Dynamic Bloch warm-up is used to obtain the baseline polarization P0_m
    under B0_m. Then q_P, Rse, and Rtotal are evaluated at this baseline.

    The effective physical linewidth is:
        delta_B_hwhm_eff_m = Rtotal_m / gamma_rad_per_T

    This is an absolute physical linewidth, not a relative rescaling of the
    original DELTA_B_HWHM constant.
    """
    if use_vectorized:
        xp = _get_xp(xp_module)
        Bx0_b = _as_backend(Bx0, xp).reshape(-1)
        By0_b = _as_backend(By0, xp).reshape(-1)
        Bz0_b = _as_backend(Bz0, xp).reshape(-1)
        if Bx0_b.shape != By0_b.shape or Bx0_b.shape != Bz0_b.shape:
            raise ValueError("Bx0, By0, and Bz0 must have matching shapes")
        if gamma_rad_per_T <= 0:
            raise ValueError("gamma_rad_per_T must be positive")

        pump_axis_b = _normalized_pump_axis_backend(pump_axis, xp)
        B_static = xp.stack((Bx0_b, By0_b, Bz0_b), axis=1)

        
        R2_dummy = 1.0
        dt = min(1e-5, baseline_warmup_s / 1000.0)
        baseline_P, steps_used = integrate_static_steady_state_vec(
            B_vec=B_static,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2_dummy,
            q_const=q_const,
            param_mode="dynamic",
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis_b,
            warmup_s=baseline_warmup_s,
            dt=dt,
            xp=xp,
            warmup_mode=baseline_warmup_mode,
            warmup_min_s=baseline_warmup_min_s,
            conv_check_every=baseline_conv_check_every,
            conv_atol=baseline_conv_atol,
            conv_rtol=baseline_conv_rtol,
            return_steps=True,
        )
        baseline_q_p, baseline_Rtotal, baseline_Rse, baseline_P_parallel = calc_dynamic_q_rtotal_vec(
            P=baseline_P,
            B_vec_T=B_static,
            gamma_rad_per_T=gamma_rad_per_T,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis_b,
            xp=xp,
        )
        delta_B_eff = baseline_Rtotal / gamma_rad_per_T
        if min_hwhm_T is not None:
            delta_B_eff = xp.maximum(delta_B_eff, min_hwhm_T)

        if return_debug:
            debug = {
                "baseline_P": baseline_P,
                "baseline_q_p": baseline_q_p,
                "baseline_Rse": baseline_Rse,
                "baseline_Rtotal": baseline_Rtotal,
                "baseline_P_parallel": baseline_P_parallel,
                "baseline_B_norm": xp.linalg.norm(B_static, axis=1),
                "delta_B_hwhm_eff": delta_B_eff,
                "gamma_rad_per_T": gamma_rad_per_T,
                "baseline_warmup_steps_used": steps_used,
                "baseline_warmup_dt": dt,
            }
            return delta_B_eff, debug
        return delta_B_eff

    Bx0_np = _to_numpy(Bx0, backend_to_cpu).reshape(-1)
    By0_np = _to_numpy(By0, backend_to_cpu).reshape(-1)
    Bz0_np = _to_numpy(Bz0, backend_to_cpu).reshape(-1)
    if Bx0_np.shape != By0_np.shape or Bx0_np.shape != Bz0_np.shape:
        raise ValueError("Bx0, By0, and Bz0 must have matching shapes")
    if gamma_rad_per_T <= 0:
        raise ValueError("gamma_rad_per_T must be positive")

    pump_axis = _normalized_pump_axis(pump_axis)

    
    R2_dummy = 1.0

    n_channels = len(Bx0_np)
    delta_B_eff = np.empty(n_channels, dtype=float)
    baseline_P = np.empty((n_channels, 3), dtype=float)
    baseline_Rse = np.empty(n_channels, dtype=float)
    baseline_Rtotal = np.empty(n_channels, dtype=float)
    baseline_q_p = np.empty(n_channels, dtype=float)
    baseline_P_parallel = np.empty(n_channels, dtype=float)
    baseline_B_norm = np.empty(n_channels, dtype=float)

    dt = min(1e-5, baseline_warmup_s / 1000.0)
    for m in range(n_channels):
        B_static = np.array([Bx0_np[m], By0_np[m], Bz0_np[m]], dtype=float)
        P0 = integrate_static_steady_state(
            B_vec=B_static,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2_dummy,
            q_const=q_const,
            param_mode="dynamic",
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            warmup_s=baseline_warmup_s,
            dt=dt,
        )

        q_p, Rtotal, Rse, P_parallel = calc_dynamic_q_rtotal(
            P=P0,
            B_vec_T=B_static,
            gamma_rad_per_T=gamma_rad_per_T,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
        )

        
        delta = Rtotal / gamma_rad_per_T
        if min_hwhm_T is not None:
            delta = max(delta, min_hwhm_T)

        delta_B_eff[m] = delta
        baseline_P[m] = P0
        baseline_q_p[m] = q_p
        baseline_Rse[m] = Rse
        baseline_Rtotal[m] = Rtotal
        baseline_P_parallel[m] = P_parallel
        baseline_B_norm[m] = np.linalg.norm(B_static)

    if return_debug:
        debug = {
            "baseline_P": baseline_P,
            "baseline_q_p": baseline_q_p,
            "baseline_Rse": baseline_Rse,
            "baseline_Rtotal": baseline_Rtotal,
            "baseline_P_parallel": baseline_P_parallel,
            "baseline_B_norm": baseline_B_norm,
            "delta_B_hwhm_eff": delta_B_eff,
            "gamma_rad_per_T": gamma_rad_per_T,
            "baseline_warmup_steps_used": int(np.ceil(baseline_warmup_s / dt)),
            "baseline_warmup_dt": dt,
        }
        return _return_backend(delta_B_eff, xp_module), debug

    return _return_backend(delta_B_eff, xp_module)


def _backend_scalar_to_float(value):
    return float(value.get()) if hasattr(value, "get") else float(value)


# 向量化仿真按时间推进全部通道，并在公开入口处统一检查后端、维度和返回格式。
def _simulate_bloch_ground_truth_vectorized(
    L0x,
    L0y,
    L0z,
    true_Q_template,
    Bx0,
    By0,
    Bz0,
    t_vec,
    delta_B_hwhm,
    xp_module=None,
    gamma_rad_per_T=2 * np.pi * 28e9,
    q_const=1.0,
    bloch_substeps=10,
    param_mode="dynamic",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    baseline_warmup_s=0.2,
    baseline_P_override=None,
    baseline_q_p_override=None,
    baseline_Rtotal_override=None,
    rhs_param_update_mode="instantaneous",
    S_ref_override=None,
    sensitivity_mode="zero_field_reference",
    return_debug=False,
    use_vectorized=True,
):
    xp = _get_xp(xp_module)
    pump_axis_b = _normalized_pump_axis_backend(pump_axis, xp)

    delta_Bx_t = _as_backend(L0x @ true_Q_template, xp)
    delta_By_t = _as_backend(L0y @ true_Q_template, xp)
    delta_Bz_t = _as_backend(L0z @ true_Q_template, xp)
    Bx0_b = _as_backend(Bx0, xp).reshape(-1)
    By0_b = _as_backend(By0, xp).reshape(-1)
    Bz0_b = _as_backend(Bz0, xp).reshape(-1)
    t_vec_b = _as_backend(t_vec, xp).reshape(-1)

    if delta_Bx_t.shape != delta_By_t.shape or delta_Bx_t.shape != delta_Bz_t.shape:
        raise ValueError("delta_Bx_t, delta_By_t, and delta_Bz_t must have matching shapes")
    M_CHANNELS, N_SAMPLES = delta_By_t.shape
    if Bx0_b.shape[0] != M_CHANNELS or By0_b.shape[0] != M_CHANNELS or Bz0_b.shape[0] != M_CHANNELS:
        raise ValueError("Static field vectors must match the channel count")
    if t_vec_b.shape[0] != N_SAMPLES:
        raise ValueError("t_vec length must match the number of samples")

    R2 = gamma_rad_per_T * delta_B_hwhm
    if S_ref_override is not None:
        S_ref = _as_backend(S_ref_override, xp)
    else:
        S_ref = zero_field_sensitivity_vec(
            delta_B_hwhm=delta_B_hwhm,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis_b,
            warmup_s=baseline_warmup_s,
            xp=xp,
        )
    S_ref_float = _backend_scalar_to_float(S_ref)
    if not np.isfinite(S_ref_float) or S_ref_float == 0.0:
        raise ValueError("Invalid zero-field Bloch sensitivity")

    B_static = xp.stack((Bx0_b, By0_b, Bz0_b), axis=1)
    if baseline_P_override is not None:
        P = _as_backend(baseline_P_override, xp)
        if P.shape != (M_CHANNELS, 3):
            raise ValueError(
                "baseline_P_override must have shape (M_CHANNELS, 3), "
                f"got {P.shape}"
            )
        P = P.copy()
    else:
        dt = min(1e-5, baseline_warmup_s / 1000.0)
        P = integrate_static_steady_state_vec(
            B_vec=B_static,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis_b,
            warmup_s=baseline_warmup_s,
            dt=dt,
            xp=xp,
        )

    baseline_P = P.copy()
    baseline_q_p, baseline_Rtotal, baseline_Rse, baseline_P_parallel = calc_dynamic_q_rtotal_vec(
        P=baseline_P,
        B_vec_T=B_static,
        gamma_rad_per_T=gamma_rad_per_T,
        tse=tse,
        t2_allbut_rse=t2_allbut_rse,
        nuclear_spin=nuclear_spin,
        pump_axis=pump_axis_b,
        xp=xp,
    )
    if baseline_q_p_override is not None:
        baseline_q_p = _as_backend(baseline_q_p_override, xp).reshape(-1)
    if baseline_Rtotal_override is not None:
        baseline_Rtotal = _as_backend(baseline_Rtotal_override, xp).reshape(-1)
    baseline_B_norm = xp.linalg.norm(B_static, axis=1)

    B_equiv_t = xp.empty((M_CHANNELS, N_SAMPLES), dtype=float)
    Px0 = P[:, 0].copy()
    B_equiv_t[:, 0] = (P[:, 0] - Px0) / S_ref

    for i in range(N_SAMPLES - 1):
        B_i = xp.stack(
            (
                Bx0_b + delta_Bx_t[:, i],
                By0_b + delta_By_t[:, i],
                Bz0_b + delta_Bz_t[:, i],
            ),
            axis=1,
        )
        B_next = xp.stack(
            (
                Bx0_b + delta_Bx_t[:, i + 1],
                By0_b + delta_By_t[:, i + 1],
                Bz0_b + delta_Bz_t[:, i + 1],
            ),
            axis=1,
        )
        interval_dt = _backend_scalar_to_float(t_vec_b[i + 1] - t_vec_b[i])
        sub_dt = interval_dt / float(bloch_substeps)
        for sub_idx in range(bloch_substeps):
            frac0 = sub_idx / float(bloch_substeps)
            frac1 = (sub_idx + 1) / float(bloch_substeps)
            B_start = B_i + frac0 * (B_next - B_i)
            B_end = B_i + frac1 * (B_next - B_i)
            P = rk4_step_vec(
                P=P,
                B_start=B_start,
                B_end=B_end,
                dt=sub_dt,
                gamma_rad_per_T=gamma_rad_per_T,
                R2=R2,
                q_const=q_const,
                param_mode=param_mode,
                rpump_rate=rpump_rate,
                tse=tse,
                t2_allbut_rse=t2_allbut_rse,
                nuclear_spin=nuclear_spin,
                pump_axis=pump_axis_b,
                xp=xp,
                rhs_param_update_mode=rhs_param_update_mode,
                baseline_q_p=baseline_q_p,
                baseline_Rtotal=baseline_Rtotal,
            )
        B_equiv_t[:, i + 1] = (P[:, 0] - Px0) / S_ref

    if return_debug:
        debug = {
            "S_ref": S_ref,
            "baseline_P": baseline_P,
            "R2": R2,
            "delta_Bx_t": delta_Bx_t,
            "delta_By_t": delta_By_t,
            "delta_Bz_t": delta_Bz_t,
            "param_mode": param_mode,
            "rpump_rate": rpump_rate,
            "tse": tse,
            "t2_allbut_rse": t2_allbut_rse,
            "nuclear_spin": nuclear_spin,
            "baseline_q_p": baseline_q_p,
            "baseline_Rse": baseline_Rse,
            "baseline_Rtotal": baseline_Rtotal,
            "baseline_P_parallel": baseline_P_parallel,
            "baseline_B_norm": baseline_B_norm,
        }
        return B_equiv_t, debug
    return B_equiv_t


def simulate_bloch_ground_truth(
    L0x,
    L0y,
    L0z,
    true_Q_template,
    Bx0,
    By0,
    Bz0,
    t_vec,
    delta_B_hwhm,
    backend_to_cpu,
    xp_module=None,
    gamma_rad_per_T=2 * np.pi * 28e9,
    q_const=1.0,
    bloch_substeps=10,
    param_mode="fixed",
    rpump_rate=None,
    tse=1.261e-5,
    t2_allbut_rse=7.2535e-4,
    nuclear_spin=1.5,
    pump_axis=None,
    baseline_warmup_s=0.2,
    baseline_P_override=None,
    baseline_q_p_override=None,
    baseline_Rtotal_override=None,
    rhs_param_update_mode="instantaneous",
    S_ref_override=None,
    sensitivity_mode="zero_field_reference",
    return_debug=False,
    use_vectorized=True,
):
    """
    Generate Bloch-equation-based OPM-MEG clean data.

    The output is calibrated to equivalent magnetic-field units using a
    zero-field reference sensitivity, so residual-field gain loss and cross-axis
    coupling remain in the generated data.
    """
    if bloch_substeps < 1:
        raise ValueError("bloch_substeps must be >= 1")
    if q_const <= 0:
        raise ValueError("q_const must be positive")
    if param_mode not in {"fixed", "dynamic"}:
        raise ValueError(f"Unknown param_mode: {param_mode}")
    if sensitivity_mode != "zero_field_reference":
        raise ValueError(f"Unknown sensitivity_mode: {sensitivity_mode}")

    if use_vectorized:
        return _simulate_bloch_ground_truth_vectorized(
            L0x=L0x,
            L0y=L0y,
            L0z=L0z,
            true_Q_template=true_Q_template,
            Bx0=Bx0,
            By0=By0,
            Bz0=Bz0,
            t_vec=t_vec,
            delta_B_hwhm=delta_B_hwhm,
            xp_module=xp_module,
            gamma_rad_per_T=gamma_rad_per_T,
            q_const=q_const,
            bloch_substeps=bloch_substeps,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            baseline_warmup_s=baseline_warmup_s,
            baseline_P_override=baseline_P_override,
            baseline_q_p_override=baseline_q_p_override,
            baseline_Rtotal_override=baseline_Rtotal_override,
            rhs_param_update_mode=rhs_param_update_mode,
            S_ref_override=S_ref_override,
            sensitivity_mode=sensitivity_mode,
            return_debug=return_debug,
        )

    pump_axis = _normalized_pump_axis(pump_axis)

    delta_Bx_t = _to_numpy(L0x @ true_Q_template, backend_to_cpu)
    delta_By_t = _to_numpy(L0y @ true_Q_template, backend_to_cpu)
    delta_Bz_t = _to_numpy(L0z @ true_Q_template, backend_to_cpu)
    Bx0_np = _to_numpy(Bx0, backend_to_cpu).reshape(-1)
    By0_np = _to_numpy(By0, backend_to_cpu).reshape(-1)
    Bz0_np = _to_numpy(Bz0, backend_to_cpu).reshape(-1)
    t_vec_np = _to_numpy(t_vec, backend_to_cpu).reshape(-1)

    if delta_Bx_t.shape != delta_By_t.shape or delta_Bx_t.shape != delta_Bz_t.shape:
        raise ValueError("delta_Bx_t, delta_By_t, and delta_Bz_t must have matching shapes")
    M_CHANNELS, N_SAMPLES = delta_By_t.shape
    if Bx0_np.shape[0] != M_CHANNELS or By0_np.shape[0] != M_CHANNELS or Bz0_np.shape[0] != M_CHANNELS:
        raise ValueError("Static field vectors must match the channel count")
    if t_vec_np.shape[0] != N_SAMPLES:
        raise ValueError("t_vec length must match the number of samples")

    baseline_P_override_np = None
    if baseline_P_override is not None:
        
        
        baseline_P_override_np = _to_numpy(baseline_P_override, backend_to_cpu)
        if baseline_P_override_np.shape != (M_CHANNELS, 3):
            raise ValueError(
                "baseline_P_override must have shape (M_CHANNELS, 3), "
                f"got {baseline_P_override_np.shape}"
            )

    R2 = gamma_rad_per_T * delta_B_hwhm
    if S_ref_override is not None:
        S_ref = float(np.asarray(backend_to_cpu(S_ref_override)))
    else:
        S_ref = zero_field_sensitivity(
            delta_B_hwhm=delta_B_hwhm,
            gamma_rad_per_T=gamma_rad_per_T,
            R2=R2,
            q_const=q_const,
            param_mode=param_mode,
            rpump_rate=rpump_rate,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
            warmup_s=baseline_warmup_s,
        )
    if not np.isfinite(S_ref) or S_ref == 0.0:
        raise ValueError("Invalid zero-field Bloch sensitivity")

    B_equiv_t = np.empty((M_CHANNELS, N_SAMPLES), dtype=float)
    baseline_P = np.empty((M_CHANNELS, 3), dtype=float)
    baseline_q_p = np.empty(M_CHANNELS, dtype=float)
    baseline_Rse = np.empty(M_CHANNELS, dtype=float)
    baseline_Rtotal = np.empty(M_CHANNELS, dtype=float)
    baseline_P_parallel = np.empty(M_CHANNELS, dtype=float)
    baseline_B_norm = np.empty(M_CHANNELS, dtype=float)

    for m in range(M_CHANNELS):
        B_static = np.array([Bx0_np[m], By0_np[m], Bz0_np[m]], dtype=float)
        if baseline_P_override_np is not None:
            P0 = baseline_P_override_np[m].copy()
        else:
            if param_mode == "fixed":
                P0 = steady_state_P(Bx0_np[m], By0_np[m], Bz0_np[m], gamma_rad_per_T, R2)
            else:
                P0 = integrate_static_steady_state(
                    B_vec=B_static,
                    gamma_rad_per_T=gamma_rad_per_T,
                    R2=R2,
                    q_const=q_const,
                    param_mode=param_mode,
                    rpump_rate=rpump_rate,
                    tse=tse,
                    t2_allbut_rse=t2_allbut_rse,
                    nuclear_spin=nuclear_spin,
                    pump_axis=pump_axis,
                    warmup_s=baseline_warmup_s,
                    dt=min(1e-5, baseline_warmup_s / 1000.0),
                )
        baseline_P[m] = P0
        q_p, Rtotal, Rse, P_parallel = calc_dynamic_q_rtotal(
            P=P0,
            B_vec_T=B_static,
            gamma_rad_per_T=gamma_rad_per_T,
            tse=tse,
            t2_allbut_rse=t2_allbut_rse,
            nuclear_spin=nuclear_spin,
            pump_axis=pump_axis,
        )
        baseline_q_p[m] = q_p
        baseline_Rse[m] = Rse
        baseline_Rtotal[m] = Rtotal
        baseline_P_parallel[m] = P_parallel
        baseline_B_norm[m] = np.linalg.norm(B_static)
        Px0 = P0[0]
        P = P0.copy()
        B_equiv_t[m, 0] = (P[0] - Px0) / S_ref

        for i in range(N_SAMPLES - 1):
            B_i = np.array(
                [
                    Bx0_np[m] + delta_Bx_t[m, i],
                    By0_np[m] + delta_By_t[m, i],
                    Bz0_np[m] + delta_Bz_t[m, i],
                ],
                dtype=float,
            )
            B_next = np.array(
                [
                    Bx0_np[m] + delta_Bx_t[m, i + 1],
                    By0_np[m] + delta_By_t[m, i + 1],
                    Bz0_np[m] + delta_Bz_t[m, i + 1],
                ],
                dtype=float,
            )
            interval_dt = float(t_vec_np[i + 1] - t_vec_np[i])
            sub_dt = interval_dt / float(bloch_substeps)
            for sub_idx in range(bloch_substeps):
                frac0 = sub_idx / float(bloch_substeps)
                frac1 = (sub_idx + 1) / float(bloch_substeps)
                B_start = B_i + frac0 * (B_next - B_i)
                B_end = B_i + frac1 * (B_next - B_i)
                P = rk4_step(
                    P=P,
                    B_start=B_start,
                    B_end=B_end,
                    dt=sub_dt,
                    gamma_rad_per_T=gamma_rad_per_T,
                    R2=R2,
                    q_const=q_const,
                    param_mode=param_mode,
                    rpump_rate=rpump_rate,
                    tse=tse,
                    t2_allbut_rse=t2_allbut_rse,
                    nuclear_spin=nuclear_spin,
                    pump_axis=pump_axis,
                )
            B_equiv_t[m, i + 1] = (P[0] - Px0) / S_ref

    if return_debug:
        debug = {
            "S_ref": S_ref,
            "baseline_P": baseline_P,
            "R2": R2,
            "delta_Bx_t": delta_Bx_t,
            "delta_By_t": delta_By_t,
            "delta_Bz_t": delta_Bz_t,
            "param_mode": param_mode,
            "rpump_rate": rpump_rate,
            "tse": tse,
            "t2_allbut_rse": t2_allbut_rse,
            "nuclear_spin": nuclear_spin,
            "baseline_q_p": baseline_q_p,
            "baseline_Rse": baseline_Rse,
            "baseline_Rtotal": baseline_Rtotal,
            "baseline_P_parallel": baseline_P_parallel,
            "baseline_B_norm": baseline_B_norm,
        }
        return _return_backend(B_equiv_t, xp_module), debug
    return _return_backend(B_equiv_t, xp_module)
