# 基于特征激活偏移量化的图像分类模型对抗鲁棒性机理研究

## 🚀 项目概述
**RobustXAI** 是一款集成了对抗攻击与可解释性分析（XAI）的深度学习诊断系统。该系统旨在揭示深度学习模型在面对对抗扰动时的脆弱性，并通过可视化技术（Grad-CAM）分析模型在“干净样本”与“对抗样本”下注意力机制的偏移，从而辅助开发者优化模型的鲁棒性。

## ✨ 核心功能
* **多模型诊断**：内置标准 ResNet18 与 RobustBench 鲁棒模型（Wong2020Fast），支持一键对比。
* **多维度攻击**：集成 FGSM、PGD、APGD、Square Attack 等主流白盒/黑盒攻击算法。
* **可视化解释**：利用 Captum 生成决策热力图，直观展示模型关注区域。
* **量化评估**：提供质心偏移（Centroid Drift）和交并比（IoU）评估指标，量化模型决策稳定性。
* **交互式 UI**：基于 Gradio 构建的响应式界面，支持实时诊断与报告生成。

## 🏗️ 架构设计
项目采用模块化设计，确保逻辑与视图分离：

* **`core/builder.py` (计算引擎)**：负责模型加载、对抗样本生成（ART）及可解释性诊断逻辑。
* **`main.py` (UI 控制层)**：负责 Gradio 界面搭建、任务编排与数据可视化展示。

```text
RobustXAI/
├── core/
│   ├── __init__.py
│   └── builder.py    # 核心算法引擎
├── main.py           # Gradio 主程序入口
└── requirements.txt  # 依赖项清单
```

## 🖥️ 系统界面
![RobustXAI诊断界面](docs/image/result.png)
*左侧：标准模型注意力漂移37.3px | 右侧：鲁棒模型注意力稳定在5.0px*

## 🛠️ 快速开始

### 1. 环境准备
确保你的环境中已安装 Python 3.8+，并在项目根目录下运行：

```bash
pip install -r requirements.txt
```

*(注意：若环境受限，请参考项目文档中的离线安装说明)*

### 2. 数据集准备
为了方便测试，我们提供了 `imagenet_download.py` 脚本，用于自动下载精选的 ImageNet 样本集（涵盖动物、交通工具、日常用品），以测试模型的不同鲁棒性维度（纹理、结构、背景干扰）。

**使用方法：**
1. 将 `imagenet_download.py` 放在项目根目录。
2. 运行脚本：
   ```bash
   python imagenet_download.py
   ```
3. 脚本会自动在根目录创建 `imagenet_demo_extended` 文件夹，内含高质量测试图像。


### 3. 运行系统
在终端中执行以下命令启动 UI 服务：

```bash
python main.py
```

启动后，在浏览器访问控制台显示的本地链接（通常为 `http://127.0.0.1:7860`）即可使用。

## 💡 使用指南
1.  **上传图片**：使用 `imagenet_demo` 文件夹中的图片或上传自己的测试图。
2.  **配置参数**：选择对抗算法（如 PGD）并调整扰动强度 ($\epsilon$)。
3.  **一键诊断**：点击“执行深度诊断”，系统将自动进行攻击生成、推理并输出对比热力图及量化报告。

## 🤝 致谢
本项目基于以下开源框架构建：
* [RobustBench](https://robustbench.github.io/): 鲁棒性评估基准
* [Captum](https://captum.ai/): 模型可解释性分析
* [ART](https://adversarial-robustness-toolbox.readthedocs.io/): 对抗攻击工具箱
* [Gradio](https://gradio.app/): 交互式 UI 构建

---


### 离线安装说明 (Offline Installation Guide)

#### 1. 适用场景
当部署环境处于内网、受限网络或无法访问 GitHub/PyPI 官方镜像源时，可采用本方案进行离线部署。

#### 2. 前置准备
在可联网的机器上完成以下操作：
1. **下载依赖包**：文件中已整理好了`auto-attack-master`和`robustbench-master`文件包，进行下载。
2. **整理安装包**：在本地创建一个名为 `/packages` 的文件夹，将下载的所有安装包存放于此。
3. **文件传输**：通过 USB 设备或内网传输工具，将整个 `/packages` 文件夹拷贝至离线机器的项目根目录下。

#### 3. 执行安装
在离线机器的终端（确保已激活 Conda/Python 环境）中，进入 `packages` 文件夹并执行安装：

```bash
# 进入安装包目录,先下载autoattack(根据实际文件名)
cd ./packages/auto-attack-master

# 安装 
pip install .

# 回退到安装包目录，下载robustbench(根据实际文件名)
cd ..
cd ./robustbench-master

# 安装
pip install .
```
#### 4. 验证安装成功
```powershell
pip show autoattack robustbench
```
安装完成后，执行以下指令检查环境是否就绪：

```bash
# 验证核心库导入
python -c "import robustbench; import autoattack; print('Dependencies verified successfully.')"
```


#### 5. 常见问题排查 (Troubleshooting)
* **缺少依赖**：如果安装时提示 `Requires: ...`，说明存在间接依赖。请回联网机器下载缺失的包，放入 `/packages` 文件夹并重新运行安装指令。
* **路径错误**：执行安装指令时，请确保终端当前工作目录已正确切换至存放安装包的文件夹。

---
