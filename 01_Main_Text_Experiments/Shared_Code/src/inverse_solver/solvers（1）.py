
import numpy as np

# 该兼容版本仅使用 NumPy，保留与主求解器相同的 MNE 和 LCMV 调用方式。
class MNESolver:
    def __init__(self, snr=3.0):
        """
        初始化标准 MNE 求解器
        snr: 假设的信噪比 (默认 3.0，代表单次试验的典型脑磁 SNR)
        """
        self.snr = snr
        self.W = None
        
    def fit(self, G, C=None, C_Q=None):
        M_sensors, N_source_components = G.shape
        if C is None:
            C = np.eye(M_sensors)
        if C_Q is None:
            C_Q = np.eye(N_source_components)
            
        G_CQ_GT = G @ C_Q @ G.T
        
        
        trace_G = np.trace(G_CQ_GT)
        lambda_scaled = (trace_G / M_sensors) * (1.0 / self.snr**2)
        
        term_to_inv = G_CQ_GT + lambda_scaled * C
        inv_term = np.linalg.inv(term_to_inv)
        
        self.W = C_Q @ G.T @ inv_term
        return self.W

    def predict(self, B_m):
        if self.W is None:
            raise ValueError("未计算逆算子")
        return self.W @ B_m
    
# LCMV 权重由正则化数据协方差和局部导联场共同确定，并逐源位置组装输出矩阵。
class LCMVSolver:
    def __init__(self, reg=0.05):
        """
        初始化 LCMV 波束成形器
        reg: 协方差矩阵的对角加载(正则化)系数，防止求逆发散
        """
        self.reg = reg
        self.inv_C = None

    def fit_cov(self, B_data):
        """基于带通滤波后的时间序列数据计算数据协方差矩阵 C"""
        M, T = B_data.shape
        C = (B_data @ B_data.T) / T
        
        C += self.reg * (np.trace(C) / M) * np.eye(M)
        self.inv_C = np.linalg.inv(C)

    def predict_power(self, G):
        """
        利用 LCMV 权重计算每个源网格点的伪Z能量 (Pseudo-Z Power)
        加入了基于导联场范数的 NAI 归一化，彻底解决深部源偏置问题。
        """
        M, _3N = G.shape
        N = _3N // 3
        power = np.zeros(N)
        
        for i in range(N):
            L_i = G[:, 3*i:3*i+3] 
            
            
            denominator = L_i.T @ self.inv_C @ L_i
            reg_term = 0.05 * np.trace(denominator) * np.eye(3)
            inv_den = np.linalg.pinv(denominator + reg_term)
            
            
            noise_denominator = L_i.T @ L_i
            noise_reg_term = 0.05 * np.trace(noise_denominator) * np.eye(3)
            inv_noise_den = np.linalg.pinv(noise_denominator + noise_reg_term)
            
            
            power[i] = np.trace(inv_den) / np.trace(inv_noise_den)
            
        return power
