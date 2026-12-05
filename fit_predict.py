# 1. 你的真实身体数据（由刚才的 3D 模型校准得出）
user_height = 175.1
user_chest = 92.0

# 2.商家的衣服尺码表 (单位: cm)
# 这里我们可以随意修改，加几个不同的版型测试
size_chart = {
    'M': {'chest': 96.0, 'length': 68.0},
    'L': {'chest': 102.0, 'length': 71.0},
    'XL': {'chest': 108.0, 'length': 74.0}
}

print(f"用户数据: 身高 {user_height}cm, 胸围 {user_chest}cm")
print("--- 开始匹配尺码 ---\n")

# 3. 遍历尺码表进行判断
for size, data in size_chart.items():
    # 服装放量：胸围差 = 衣服胸围 - 人体胸围
    # 一般 T 恤，胸围差在 2cm - 8cm 之间是【完美合身】，8cm 以上是【宽松】
    chest_diff = data['chest'] - user_chest
    
    if chest_diff < 2:
        fit = '❌ 太紧（穿不下或勒肉）'
    elif 2 <= chest_diff <= 8:
        fit = '✅ 完美合身'
    elif 8 < chest_diff <= 14:
        fit = '👕 宽松休闲'
    else:
        fit = '🧥 太肥大（像套麻袋）'
        
    print(f"👉 【{size} 码】 衣服胸围: {data['chest']}cm | 差值: {chest_diff:+.1f}cm | 评价: {fit}")

# 4. 智能推荐逻辑
print("\n--- 最终推荐 ---")
# 简单的推荐算法：找到第一个差值 >= 2cm 的尺码
recommended_size = None
for size, data in size_chart.items():
    if data['chest'] - user_chest >= 2:
        recommended_size = size
        break

if recommended_size:
    diff = size_chart[recommended_size]['chest'] - user_chest
    print(f"🎯 基于你的胸围，推荐购买：{recommended_size} 码。")
    print(f"理由：{recommended_size} 码胸围 {size_chart[recommended_size]['chest']}cm，比你的净胸围大 {diff:.1f}cm，属于舒适的穿着范围。")
else:
    print("⚠️ 这件衣服的尺码对你来说都太小了。")