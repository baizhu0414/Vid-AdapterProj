import os
import json

# anns目录路径
ANNS_DIR = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns"

# 是否确认修改
CONFIRM = True  # False 仅打印，True 才会修改JSON和删除mask

# 存储需要修改的json文件
files_to_modify = []

# 遍历所有json文件
for fname in os.listdir(ANNS_DIR):
    if not fname.endswith(".json"):
        continue
    fpath = os.path.join(ANNS_DIR, fname)

    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)

    modified_flag = False  # 标记当前json是否需要修改
    for img_result in data.get("image_results", []):
        box_results = img_result.get("box_results", [])
        if len(box_results) > 1:
            print(f"[SCAN] {fname} 图片 {img_result.get('original_image_path')} box_results长度={len(box_results)}")
            modified_flag = True

    if modified_flag:
        files_to_modify.append(fpath)

print(f"\n总共有 {len(files_to_modify)} 个JSON文件需要修改。")

# 如果CONFIRM为True，才执行删除和修改JSON
if CONFIRM:
    for fpath in files_to_modify:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)

        changed = False
        for img_result in data.get("image_results", []):
            box_results = img_result.get("box_results", [])
            if len(box_results) > 1:
                # 删除多余mask
                for box in box_results[1:]:
                    mask_path = box.get("mask_path")
                    if mask_path and os.path.exists(mask_path):
                        try:
                            os.remove(mask_path)
                            print(f"  删除mask: {mask_path}")
                        except Exception as e:
                            print(f"  删除失败: {mask_path}, {e}")
                # 保留第0个box
                img_result["box_results"] = [box_results[0]]
                changed = True

        if changed:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"[MODIFIED] 已修改 {fpath}")

print("脚本执行完成！")
