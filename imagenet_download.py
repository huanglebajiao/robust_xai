import os
import requests
from PIL import Image
from io import BytesIO

save_dir = 'imagenet_demo_extended'
os.makedirs(save_dir, exist_ok=True)

# 重新精选：高稳定性、高对比度的 ImageNet 样本
materials = {
    # 第一组：动物类 (测试纹理鲁棒性)
    "king_penguin.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n01443537_king_penguin.JPEG",
    "african_elephant.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n01871265_african_elephant.JPEG",
    "tiger_shark.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n01491361_tiger_shark.JPEG",
    
    # 第二组：交通工具类 (测试结构鲁棒性)
    "school_bus.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n04146613_school_bus.JPEG",
    "sports_car.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n04285008_sports_car.JPEG",
    "mountain_bike.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n03792738_mountain_bike.JPEG",
    
    # 第三组：日常用品 (测试背景干扰)
    "coffee_mug.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n03063599_coffee_mug.JPEG",
    "electric_guitar.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n03255030_electric_guitar.JPEG",
    "grand_piano.jpg": "https://raw.githubusercontent.com/EliotAndres/imagenet-sample-images/master/n03440117_grand_piano.JPEG"
}

print("🚀 正在扩充演示素材库 (ImageNet 样本)...")
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

for name, url in materials.items():
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code == 200:
            img = Image.open(BytesIO(resp.content)).convert('RGB')
            # 统一缩小尺寸以便演示加载更快
            img.thumbnail((800, 800)) 
            img.save(os.path.join(save_dir, name))
            print(f"✅ 下载成功: {name}")
        else:
            print(f"❌ 链接失效: {name} (Code: {resp.status_code})")
    except Exception as e:
        print(f"⚠️ 跳过 {name}: {str(e)}")

print(f"\n📂 检查左侧 '{save_dir}' 文件夹，现在你应该有丰富的测试集了！")