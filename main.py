import torch
import requests
import gradio as gr
from core.builder import RobustXAIBuilder

# 1. 标签初始化
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
try:
    labels = requests.get(LABELS_URL, timeout=10).text.split('\n')
except:
    labels = [f"类别_{i}" for i in range(1000)]

def get_name(idx):
    return labels[idx] if idx < len(labels) else f"ID:{idx}"

# 2. 引擎初始化
print("正在初始化诊断引擎...")
std_engine = RobustXAIBuilder('standard')
rob_engine = RobustXAIBuilder('robust')
print("✅ 初始化成功。")

# 3. UI 逻辑
def update_ui_components(method):
    auto_algos = ["APGD (自适应白盒)", "Square Attack (黑盒盲打)"]
    if method in auto_algos:
        msg = f"💡 {method} 已激活自动参数优化策略，系统将自动寻找最优扰动路径。"
        return gr.update(visible=False), gr.update(value=msg, visible=True)
    return gr.update(visible=True), gr.update(visible=False)

def xai_full_diagnose(input_img, epsilon, method):
    try:
        if input_img is None: return [None]*4 + ["⚠️ 请输入图片"]*2
        tensor, active_img = std_engine.process_image(input_img)
        with torch.no_grad():
            target_s = torch.argmax(torch.from_numpy(std_engine.art_classifier.predict(tensor.cpu().numpy())), dim=1).item()
            target_r = torch.argmax(torch.from_numpy(rob_engine.art_classifier.predict(tensor.cpu().numpy())), dim=1).item()

        adv_s = std_engine.attack(method, tensor, epsilon)
        adv_r = rob_engine.attack(method, tensor, epsilon)

        c_sc, h_sc, _ = std_engine.get_diagnosis(tensor, target_s)
        c_sa, h_sa, n_sa = std_engine.get_diagnosis(adv_s, target_s)
        c_rc, h_rc, _ = rob_engine.get_diagnosis(tensor, target_r)
        c_ra, h_ra, n_ra = rob_engine.get_diagnosis(adv_r, target_r)

        d_s, i_s = std_engine.calculate_metrics(h_sc, h_sa)
        d_r, i_r = rob_engine.calculate_metrics(h_rc, h_ra)

        res_sc, res_sa = std_engine.overlay_heatmap(active_img, h_sc), std_engine.overlay_heatmap(active_img, h_sa)
        res_rc, res_ra = rob_engine.overlay_heatmap(active_img, h_rc), rob_engine.overlay_heatmap(active_img, h_ra)

        rep_s = f"目标: {get_name(target_s)} | 置信度: {c_sc:.1%} -> {c_sa:.1%}\n当前预测: {get_name(n_sa)} | 偏移: {d_s:.1f}px | IoU: {i_s:.1%}"
        rep_r = f"目标: {get_name(target_r)} | 置信度: {c_rc:.1%} -> {c_ra:.1%}\n当前预测: {get_name(n_ra)} | 偏移: {d_r:.1f}px | IoU: {i_r:.1%}"
        return res_sc, res_sa, rep_s, res_rc, res_ra, rep_r
    except Exception as e:
        return [None]*4 + [f"❌ 错误: {str(e)}"]*2

# 4. 界面
with gr.Blocks(title="RobustXAI 旗舰版") as demo:
    gr.Markdown("# 🛡️ 深度学习模型对抗攻防全维度诊断平台")
    with gr.Accordion("点击查看：如何理解热力图？", open=False):
        gr.Markdown("### 💡 热力图色彩含义说明\n- 🔴 深红色：核心关注区\n- 🔵 深蓝色：无关/背景区")
    with gr.Row():
        img_in = gr.Image(label="1. 待测图像", type="pil")
        with gr.Column():
            algo_in = gr.Dropdown(choices=["FGSM (基础白盒)", "PGD (多步白盒)", "APGD (自适应白盒)", "Square Attack (黑盒盲打)"], value="PGD (多步白盒)", label="2. 算法选择")
            eps_in = gr.Slider(0, 0.1, value=0.03, step=0.01, label="3. 扰动强度 (ε)")
            info_box = gr.Markdown(visible=False)
            run_btn = gr.Button("🚀 执行深度诊断", variant="primary")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🔴 标准模型")
            v_sc, v_sa = gr.Image(label="原图激活"), gr.Image(label="对抗激活")
            t_s = gr.Textbox(label="量化报告")
        with gr.Column():
            gr.Markdown("### 🟢 鲁棒模型")
            v_rc, v_ra = gr.Image(label="原图激活"), gr.Image(label="对抗激活")
            t_r = gr.Textbox(label="量化报告")
    algo_in.change(update_ui_components, inputs=[algo_in], outputs=[eps_in, info_box])
    run_btn.click(xai_full_diagnose, inputs=[img_in, eps_in, algo_in], outputs=[v_sc, v_sa, t_s, v_rc, v_ra, t_r])

if __name__ == "__main__":
    demo.launch()