# 光谱拟合脚本使用说明

本目录包含用于拟合光谱数据的Python脚本，支持多种线型模型拟合，并输出拟合结果、线强和自展宽系数等参数。

## 依赖项

- Python 3.6+
- NumPy
- Pandas
- Matplotlib
- SciPy
- lmfit
- MATS库

## 文件说明

- `fit_spectrum.py`: 单个文件拟合脚本
- `batch_fit.py`: 批处理脚本，用于处理目录下所有txt格式的光谱数据文件
- `new_1000mbar_250402145123.66.txt`: 示例光谱数据文件

## 使用方法

### 单个文件拟合

```bash
python fit_spectrum.py
```

默认会处理脚本中指定的数据文件，输出拟合结果和图像。

### 批处理多个文件

```bash
python batch_fit.py
```

会处理当前目录下所有txt格式的数据文件，并将结果保存到以时间戳命名的结果目录中。

## 支持的线型模型

### MATS库模型

1. VP (Voigt Profile): 标准Voigt线型
2. SDVP (Speed-Dependent Voigt Profile): 速度依赖Voigt线型
3. NGP (Galatry Profile): Galatry线型，考虑Dicke窄化效应
4. SDNGP (Speed-Dependent Galatry Profile): 速度依赖Galatry线型
5. HTP (Hartmann-Tran Profile): Hartmann-Tran线型，最复杂的综合模型

### 简单函数模型

1. Gaussian: 高斯线型
2. Lorentzian: 洛伦兹线型
3. Voigt: Voigt线型
4. Galatry: Galatry线型，考虑Dicke窄化
5. SD-Voigt: 速度依赖Voigt线型
6. HT: Hartmann-Tran线型

## 输出结果

### 拟合图像

拟合脚本会生成包含三个子图的结果图像：
1. MATS库拟合结果 - 显示原始数据和使用MATS库拟合的各种线型模型
2. 简单模型拟合结果 - 显示原始数据和使用简单函数拟合的各种线型模型
3. 拟合残差分析 - 显示各个模型的拟合残差，用于评估拟合质量

### 拟合参数

输出的拟合参数包括：

- 线中心位置 (cm^-1)
- 线强度 (cm^-1/(molecule·cm^-2))
- 空气展宽系数 (cm^-1/atm)
- 高斯半宽 (cm^-1)
- 洛伦兹半宽 (cm^-1)
- 速度依赖展宽系数
- 速度依赖位移系数
- Dicke窄化系数 (cm^-1/atm)
- 相关参数

### 拟合质量评估

脚本会计算并输出以下拟合质量指标：

- RMSE (均方根误差): 衡量拟合结果与原始数据的平均偏差
- R² (决定系数): 衡量模型解释数据变异的程度，值越接近1表示拟合越好

### CSV结果文件

拟合结果会保存为CSV格式，包含所有拟合参数和拟合质量指标。批处理模式下会生成：

- 每个文件的单独结果CSV文件
- 所有MATS模型的汇总结果
- 所有简单模型的汇总结果
- 所有模型的综合汇总结果

## 参数说明

### 线型参数

- **线中心位置**: 吸收线的中心波数
- **线强度**: 吸收线的强度
- **γ₀ (空气展宽系数)**: 描述压力展宽效应
- **σ (高斯半宽)**: 描述多普勒展宽
- **γ₂ (速度依赖展宽)**: 描述速度依赖压力展宽
- **δ₂ (速度依赖位移)**: 描述速度依赖线中心位移
- **νVC (Dicke窄化)**: 描述Dicke窄化效应
- **η (相关参数)**: 描述速度改变和相位改变之间的相关性

### 拟合质量指标

- **RMSE**: 均方根误差，值越小表示拟合越好
- **R²**: 决定系数，值越接近1表示模型解释的数据变异程度越高

## 注意事项

1. 数据文件必须是两列格式，第一列为波数(cm⁻¹)，第二列为吸光度。
2. 如果拟合失败，请尝试调整初始参数或使用不同的线型模型。
3. 对于复杂的光谱，可能需要手动设置初始参数以获得更好的拟合结果。
4. HTP模型是最复杂的线型模型，包含了所有物理效应，但可能需要更多的计算时间。

## 示例

```python
# 读取数据
wavenumber, absorbance = read_data_file("your_data.txt")

# 使用MATS库中的Voigt线型模型拟合
result = fit_with_mats(wavenumber, absorbance, line_model='VP')

# 输出拟合参数
print(f"线中心: {result['line_center']:.8f} cm⁻¹")
print(f"线强: {result['line_strength']:.3e} cm⁻¹/(molecule·cm⁻²)")
print(f"空气展宽系数: {result['gamma0']:.6f} cm⁻¹/atm")

# 使用Hartmann-Tran线型模型拟合
result_ht = fit_with_mats(wavenumber, absorbance, line_model='HTP')

# 输出HTP拟合参数
print(f"线中心: {result_ht['line_center']:.8f} cm⁻¹")
print(f"线强: {result_ht['line_strength']:.3e} cm⁻¹/(molecule·cm⁻²)")
print(f"空气展宽系数: {result_ht['gamma0']:.6f} cm⁻¹/atm")
print(f"速度依赖展宽: {result_ht['gamma2']:.6f}")
print(f"速度依赖位移: {result_ht['delta2']:.6f}")
print(f"Dicke窄化: {result_ht['nuVC']:.6f} cm⁻¹/atm")
print(f"相关参数: {result_ht['eta']:.6f}")
``` 