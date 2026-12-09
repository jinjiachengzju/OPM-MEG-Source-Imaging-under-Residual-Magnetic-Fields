import numpy as np

try:
    import cupy as cp
except ImportError:  
    cp = None


# 求解器依据导联场所在后端选择 NumPy 或 CuPy，避免不必要的数据搬运。
def _xp(array):
    if cp is not None and isinstance(array, cp.ndarray):
        return cp
    return np


# MNE 使用噪声与源先验协方差构造带 SNR 缩放的最小范数逆算子。
class MNESolver:
    def __init__(self, snr=3.0):
        self.snr = snr
        self.W = None

    def fit(self, G, C=None, C_Q=None):
        xp = _xp(G)
        M_sensors, N_source_components = G.shape
        if C is None:
            C = xp.eye(M_sensors)
        if C_Q is None:
            C_Q = xp.eye(N_source_components)

        G_CQ_GT = G @ C_Q @ G.T
        trace_G = xp.trace(G_CQ_GT)
        lambda_scaled = (trace_G / M_sensors) * (1.0 / self.snr**2)

        term_to_inv = G_CQ_GT + lambda_scaled * C
        inv_term = xp.linalg.inv(term_to_inv)

        self.W = C_Q @ G.T @ inv_term
        return self.W

    def predict(self, B_m):
        if self.W is None:
            raise ValueError("The inverse operator has not been fitted.")
        return self.W @ B_m


# LCMV 对数据协方差进行迹归一化正则，并为每个源位置构造单位增益空间滤波器。
class LCMVSolver:
    def __init__(self, reg=0.05):
        self.reg = reg
        self.inv_C = None

    def fit_cov(self, B_data):
        xp = _xp(B_data)
        M, T = B_data.shape
        C = (B_data @ B_data.T) / T
        C += self.reg * (xp.trace(C) / M) * xp.eye(M)
        self.inv_C = xp.linalg.inv(C)

    def prepare_noise_trace(self, G):
        xp = _xp(G)
        M, _3N = G.shape
        N = _3N // 3
        L_blocks = G.reshape(M, N, 3).transpose(1, 0, 2)

        noise_denominator = xp.einsum("nmi,nmj->nij", L_blocks, L_blocks)
        noise_reg_scale = self.reg * xp.trace(noise_denominator, axis1=1, axis2=2)
        noise_denominator += noise_reg_scale[:, None, None] * xp.eye(3)
        inv_noise_den = xp.linalg.pinv(noise_denominator)
        return xp.trace(inv_noise_den, axis1=1, axis2=2)

    def predict_power(self, G, noise_trace=None):
        if self.inv_C is None:
            raise ValueError("The data covariance has not been fitted.")

        xp = _xp(G)
        M, _3N = G.shape
        N = _3N // 3
        L_blocks = G.reshape(M, N, 3).transpose(1, 0, 2)

        denominator = xp.einsum("nmi,mk,nkj->nij", L_blocks, self.inv_C, L_blocks)
        reg_scale = self.reg * xp.trace(denominator, axis1=1, axis2=2)
        denominator += reg_scale[:, None, None] * xp.eye(3)
        inv_den = xp.linalg.pinv(denominator)

        if noise_trace is None:
            noise_trace = self.prepare_noise_trace(G)

        return xp.trace(inv_den, axis1=1, axis2=2) / noise_trace
