# 基于特征激活偏移量化的图像分类模型对抗鲁棒性机理研究

## 1. 系统架构设计
本方案采用“输入-攻击-诊断-量化”的四级流水线架构，确保在 Google Colab 环境下实现高性能的特征分析。

* **数据输入层**：通过 `torchvision.transforms` 将 ImageNet 验证集图像标准化为 $224 \times 224$ 分辨率。
* **对抗攻击引擎**：基于 PyTorch 原生梯度运算实现 FGSM 与 PGD 攻击。
* **特征归因层**：集成 Captum 解释性框架，利用 `LayerGradCam` 模块对模型 `layer4`（末层卷积）进行梯度回传。
* **可视化与量化层**：利用 OpenCV 进行热力图色彩映射（Jet Colormap），并计算特征重心偏移（Centroid Shift）。

## 2. 实验环境与研究对象

### 2.1 计算平台
* **硬件环境**：采用 Google Colab 提供的 Tesla T4 GPU 高速计算节点，确保高分辨率图像（224×224）在梯度回传与对抗迭代过程中的实时性。
* **软件框架**：基于 PyTorch 深度学习框架，集成学术界公认的 Captum 可解释性诊断库。

### 2.2 研究对象
为排除网络拓扑结构对实验结果的干扰，本研究统一采用 ResNet-18 架构，并同步加载两组模型以实现控制变量对比：
* **Standard Model**: `torchvision.models.resnet18(weights='IMAGENET1K_V1')`
* **Robust Model**: `robustbench.load_model(model_name='Wong2020Fast', dataset='imagenet', threat_model='Linf')`
#### 2.3 核心代码实现
```python
import torch
import numpy as np
from captum.attr import LayerGradCam

class RobustXAIBuilder:
    def __init__(self, model, device='cuda'):
        self.model = model.to(device).eval()
        self.device = device
        # 自动化层探测：锁定 ResNet 最后一层卷积
        self.target_layer = self._get_last_conv_layer(self.model)
        self.lgc = LayerGradCam(self.model, self.target_layer)

    def _get_last_conv_layer(self, net):
        for module in reversed(list(net.modules())):
            if isinstance(module, torch.nn.Conv2d):
                return module
        return None

    def generate_pgd_attack(self, inputs, labels, eps=0.03, iters=20):
        """迭代深度扫描（PGD）：模拟严苛白盒环境"""
        adv_imgs = inputs.clone().detach().requires_grad_(True)
        for _ in range(iters):
            loss = torch.nn.CrossEntropyLoss()(self.model(adv_imgs), labels)
            self.model.zero_grad(); loss.backward()
            # 投影梯度下降约束
            adv_imgs = adv_imgs + 0.01 * adv_imgs.grad.sign()
            delta = torch.clamp(adv_imgs - inputs, min=-eps, max=eps)
            adv_imgs = torch.clamp(inputs + delta, min=0, max=1).detach().requires_grad_(True)
        return adv_imgs.detach()

    @staticmethod
    def calculate_drift(clean_hm, adv_hm, threshold=0.5):
        """特征质心偏移 (Centroid Drift) 量化算法"""
        def get_centroid(hm):
            mask = hm > (hm.max() * threshold)
            coords = np.argwhere(mask)
            return coords.mean(axis=0) if len(coords) > 0 else np.array([0, 0])
        
        c1, c2 = get_centroid(clean_hm), get_centroid(adv_hm)
        # 计算像素级欧氏距离
        return np.linalg.norm(c1 - c2)
```

## 3. 核心技术路线

### 3.1 跨能级白盒攻击引擎
本方案部署两种不同强度的白盒攻击算法，以观测模型特征空间在不同干扰能级下的崩溃阈值：
* **单步干扰测试（FGSM）**：用于探测模型特征图对极微小梯度扰动的线性敏感度。
* **迭代深度扫描（PGD）**：通过多步投影梯度下降，模拟严苛的白盒生存环境，强制诱导特征空间产生非线性漂移。

### 3.2 特征归因与激活抽头
利用 Forward-Backward Hook 技术，在不改变模型结构的前提下，对 ResNet 最后一层卷积（`layer4`）进行实时数据抽头：
* 提取该层特征图（Feature Maps）在分类决策时的权重贡献。
* 通过类激活映射（Grad-CAM）生成高分辨率热力图，将抽象的张量激活转化为直观的语义关注区域。

### 3.3 特征偏移量化算法
通过计算热力图高亮区域（激活阈值 > 0.5）在攻击前后的几何重心，量化模型“注意力”的带偏程度：
$$Centroid = \frac{\sum (x, y) \cdot I(x, y)}{\sum I(x, y)}$$
计算两个重心间的像素级欧氏距离即为 Centroid Drift。


## 4. 量化评价指标


| 指标名称 | 物理含义 | 研究目的 |
| :--- | :--- | :--- |
| **特征质心偏移 (Centroid Drift)** | 计算热力图高亮区域重心在攻击前后的像素级欧氏距离。 | 量化攻击对模型“注意力”的带偏程度。 |
| **特征覆盖重叠度 (f-IoU)** | 计算原始激活区域与对抗激活区域的交并比。 | 评估模型在干扰下维持核心特征提取的一致性。 |
| **响应分布方差 (Activation Variance)** | 统计卷积核激活强度的变化幅度。 | 观察对抗扰动是否导致神经元产生异常的“过度兴奋”。 |
| **分类置信度衰减率** | 测量 Top-1 类别概率值的下降斜率。 | 关联内部特征受损与外部预测失败的因果关系。 |


## 5. 预期可视化产出

方案将通过交互式实验台输出以下对比成果：
1.  **特征漂移对比图**：展示标准模型在受到 PGD 攻击时，其注意力是如何从“目标物体”瞬间漂移至“背景噪声”或“随机像素点”的过程。
2.  **防御机制修复图**：展示鲁棒模型在面临相同攻击时，如何通过内部权重的约束，强行将注意力锚定在具备语义信息的关键特征上。
3.  **机理诊断结论**：基于数值指标，自动判定模型对不同 $\epsilon$ 强度扰动的防御有效性。

## 6. 实验环境与运行声明
1.  **计算平台：** Google Colab Tesla T4 GPU 节点，确保 ImageNet 级推理的实时性。

2.   **配置规范：** 根目录包含 requirements.txt，支持 pip install 一键环境初始化。

3.   **演示方案：** 集成 Gradio 交互式 UI，实现“原图-扰动图-热力图”四宫格实时诊断输出。
