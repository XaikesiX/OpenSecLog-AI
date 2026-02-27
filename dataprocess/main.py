import numpy as np
import matplotlib.pyplot as plt
from MATS import MATS

# 读取数据
data = np.loadtxt('new_1000mbar_250402145123.66.txt')
wavenumbers = data[:, 0]  # 波数
absorbance = data[:, 1]   # 吸光度

# 创建 MATS 实例
m = MATS()

# 添加实验数据（波数必须是递增的，如果不是你需要先排序）
m.set_experimental_spectrum(wavenumbers, absorbance)

# 你需要指定气体（比如 O3）和谱段，例如 HITRAN 中 O3 吸收在 1033-1050 cm⁻¹ 之间
m.add_gas('O3', mole_fraction=1e-6)  # 根据实际浓度调整

# 设置谱段（以你的波数范围为准）
m.set_wavenumber_range(wavenumbers.min(), wavenumbers.max())

# 设置压力和温度（根据你的实验条件）
m.set_cell_conditions(pressure=1000, temperature=296)  # mbar, K

# 拟合
m.fit()

# 画图
m.plot()
plt.show()
