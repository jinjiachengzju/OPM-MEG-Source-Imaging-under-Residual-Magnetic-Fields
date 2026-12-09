import numpy as np

# 三个构造函数依次表示理想投影、仅增益衰减以及同时包含串扰的完整前向模型。
def build_L_ideal(L0y):
    """
    构建 模型1 (理想径向投影模型)
    
    参数:
    - L0y: 理想敏感轴 (y轴) 理论导联场矩阵, 维度 (M, 3N)
    
    返回:
    - L_ideal: 维度 (M, 3N)
    """
    return L0y

# 增益矩阵按传感器通道左乘基础导联场，形状检查用于防止通道维度错配。
def build_L_gain(Gy, L0y):
    """
    构建 模型2 (空间不均匀增益衰减模型)
    
    参数:
    - Gy: 主轴增益衰减对角矩阵, 维度 (M, M)
    - L0y: 理想敏感轴 (y轴) 理论导联场矩阵, 维度 (M, 3N)
    
    返回:
    - L_gain: 维度 (M, 3N)
    """
    
    assert Gy.shape[0] == Gy.shape[1] == L0y.shape[0], "Gy 必须是 M x M 矩阵，且与 L0y 行数匹配"
    
    
    L_gain = Gy @ L0y
    return L_gain

# 完整模型将主测量轴响应与 x、z 方向串扰项叠加，保留各空间分量的几何信息。
def build_L_true(L0x, L0y, L0z, Gy, Gx_y, Gz_y):
    """
    构建 模型3 (综合畸变模型：主轴衰减 + 跨轴畸变)
    
    参数:
    - L0x, L0y, L0z: x, y, z 三个正交方向的理论导联场矩阵, 维度均为 (M, 3N)
    - Gy: 主轴增益衰减对角矩阵, 维度 (M, M)
    - Gx_y: x轴到y轴的串扰对角矩阵, 维度 (M, M)
    - Gz_y: z轴到y轴的串扰对角矩阵, 维度 (M, M)
    
    返回:
    - L_true: 综合空间畸变矩阵, 维度 (M, 3N)
    """
    M, _3N = L0y.shape
    
    
    assert L0x.shape == L0y.shape == L0z.shape == (M, _3N), "理论导联场矩阵维度不一致"
    assert Gy.shape == Gx_y.shape == Gz_y.shape == (M, M), "畸变对角矩阵维度不一致"
    
    
    x_crosstalk = Gx_y @ L0x
    y_main      = Gy @ L0y
    z_crosstalk = Gz_y @ L0z
    
    L_true = x_crosstalk + y_main + z_crosstalk
    
    return L_true


if __name__ == "__main__":
    print("=== 正在测试 mismatch_builder.py 矩阵拼接与维度 ===")
    
    
    M = 128
    N = 1000
    
    
    L0x_dummy = np.random.randn(M, 3*N)
    L0y_dummy = np.random.randn(M, 3*N)
    L0z_dummy = np.random.randn(M, 3*N)
    
    
    Gy_dummy = np.diag(np.random.uniform(0.5, 1.0, M))       
    Gx_y_dummy = np.diag(np.random.uniform(-0.1, 0.1, M))    
    Gz_y_dummy = np.diag(np.random.uniform(-0.1, 0.1, M))
    
    
    L_true_test = build_L_true(L0x_dummy, L0y_dummy, L0z_dummy, 
                               Gy_dummy, Gx_y_dummy, Gz_y_dummy)
    
    print(f"预期维度: ({M}, {3*N})")
    print(f"L_true 实际输出维度: {L_true_test.shape}")
    
    if L_true_test.shape == (M, 3*N):
        print("✅ 测试通过：综合空间畸变矩阵维度对齐，计算成功！")
    else:
        print("❌ 错误：维度不匹配。")
