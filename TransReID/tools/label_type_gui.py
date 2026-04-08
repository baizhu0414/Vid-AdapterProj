#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive GUI to inspect and correct `type` labels in nested anns JSON.

Modes:
 1) sample: show N random folders (default 200), up to 4 consecutive images per folder (2x2); you can choose the vehicle type for the whole folder and track error rate.
 2) all: iterate all folders.

Also provides an audit button to enforce majority-vote per-folder (少数服从多数) and save fixes.

Example:
  python tools/label_type_gui.py --input_json 3drealcar_dataset/processed_output/anns_nested.json --image_root 3drealcar_dataset/train_adapter_images --mode sample --num_samples 200

  # Filter only "Special Car" type folders
  python tools/label_type_gui.py --input_json 3drealcar_dataset/processed_output/anns_nested.json --image_root 3drealcar_dataset/train_adapter_images --mode all --filter_type "Special Car"

  模式：--mode sample（随机 N 组，默认 200）或 --mode all（遍历全部）。
  筛选：--filter_type "Special Car" 仅显示包含该类型的文件夹。
"""

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import List

import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk


VEHICLE_TYPE_CLASSES = ["Sedan", "Hatchback", "SUV", "MPV", "Van", "Truck", "Special Car"]


def recover_groups_from_text(text: str) -> List[List[dict]]:
    groups = []
    in_str = False
    escaped = False
    depth = 0
    start = None

    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == '[':
            depth += 1
            if depth == 2:
                start = i
        elif ch == ']':
            if depth == 2 and start is not None:
                segment = text[start : i + 1]
                try:
                    obj = json.loads(segment)
                    if isinstance(obj, list):
                        groups.append(obj)
                except Exception:
                    pass
                start = None
            depth -= 1
            if depth < 0:
                depth = 0

    return groups


def load_nested_results(input_json: Path) -> List[List[dict]]:
    text = input_json.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        if not isinstance(data, list):
            raise RuntimeError("Top-level JSON is not a list")
        return [g for g in data if isinstance(g, list)]
    except Exception:
        groups = recover_groups_from_text(text)
        if not groups:
            raise RuntimeError("Input JSON corrupted and no recoverable groups")
        return groups


def resolve_image_path(folder: Path, image_path_str: str) -> Path:
    p = Path(image_path_str)
    if p.is_absolute() and p.exists():
        return p
    c1 = folder / image_path_str
    if c1.exists():
        return c1
    c2 = folder / p.name
    if c2.exists():
        return c2
    return c1


def audit_fix_majority(groups: List[List[dict]]):
    changed_count = 0
    for g in groups:
        types = [it.get("type", "Special Car") for it in g if isinstance(it, dict)]
        if not types:
            continue
        c = Counter(types)
        maj, _ = c.most_common(1)[0]
        if len(c) > 1:
            for it in g:
                if isinstance(it, dict) and it.get("type") != maj:
                    it["type"] = maj
                    changed_count += 1
    return changed_count


def save_nested_json(path: Path, groups: List[List[dict]]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


class LabelTypeGUI:
    def __init__(self, json_path: Path, image_root: Path, mode: str = "sample", num_samples: int = 200, filter_type: str = None):
        self.json_path = json_path
        self.image_root = image_root
        self.mode = mode
        self.num_samples = num_samples
        self.filter_type = filter_type  # New: filter by vehicle type

        self.groups = load_nested_results(self.json_path)
        self.subfolders = sorted([p for p in self.image_root.iterdir() if p.is_dir()])

        # Compute per-group majority (original reference)
        self.group_majority = []
        for g in self.groups:
            types = [it.get("type", "Special Car") for it in g if isinstance(it, dict)]
            if types:
                c = Counter(types)
                maj = c.most_common(1)[0][0]
            else:
                maj = "Special Car"
            self.group_majority.append(maj)

        # Determine indices to inspect
        self.indices = self._build_index_list()
        self.total = len(self.indices)
        self.pos = 0

        # Track changes
        self.viewed = set()
        self.changed = set()

        self.root = tk.Tk()
        self.root.title(f"Label Type GUI - {f'Filter: {filter_type}' if filter_type else 'All'}")

        # UI frames
        self.img_canvases = []
        for r in range(2):
            row_canvases = []
            for c in range(2):
                lbl = tk.Label(self.root)
                lbl.grid(row=r, column=c)
                row_canvases.append(lbl)
            self.img_canvases.append(row_canvases)

        self.info_label = tk.Label(self.root, text="")
        self.info_label.grid(row=2, column=0, columnspan=2)

        self.var_type = tk.StringVar()
        rb_frame = tk.Frame(self.root)
        rb_frame.grid(row=3, column=0, columnspan=2)
        for t in VEHICLE_TYPE_CLASSES:
            rb = tk.Radiobutton(rb_frame, text=t, variable=self.var_type, value=t, command=self.on_type_selected)
            rb.pack(side=tk.LEFT, padx=4)

        btn_frame = tk.Frame(self.root)
        btn_frame.grid(row=4, column=0, columnspan=2, pady=8)
        tk.Button(btn_frame, text="Prev", command=self.prev).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="Next", command=self.next).pack(side=tk.LEFT, padx=4)
        tk.Label(btn_frame, text="Jump:").pack(side=tk.LEFT, padx=(10, 2))
        self.jump_entry = tk.Entry(btn_frame, width=8)
        self.jump_entry.pack(side=tk.LEFT, padx=2)
        tk.Button(btn_frame, text="Go", command=self.goto_index).pack(side=tk.LEFT, padx=4)

        self.status_label = tk.Label(self.root, text="")
        self.status_label.grid(row=5, column=0, columnspan=2)

        self.imgtk_refs = [[None, None], [None, None]]

        self.update_view()
        self.root.bind("<Left>", lambda e: self.prev())
        self.root.bind("<Right>", lambda e: self.next())
        self.jump_entry.bind("<Return>", lambda e: self.goto_index())
        self.root.mainloop()

    def _build_index_list(self) -> List[int]:
        valid_idxs = [i for i, g in enumerate(self.groups) if sum(1 for it in g if isinstance(it, dict) and isinstance(it.get("image_path"), str)) >= 1]

        # Apply type filter if specified
        if self.filter_type:
            filtered_idxs = []
            for idx in valid_idxs:
                group_types = [it.get("type", "Special Car") for it in self.groups[idx] if isinstance(it, dict)]
                # Include folder if any image matches the filter type
                if self.filter_type in group_types:
                    filtered_idxs.append(idx)
            valid_idxs = filtered_idxs
            print(f"[INFO] Filter '{self.filter_type}': {len(valid_idxs)} folders matched")

        if self.mode == "sample":
            n = min(self.num_samples, len(valid_idxs))
            return random.sample(valid_idxs, n)
        return valid_idxs

    def current_group_idx(self):
        if self.pos < 0 or self.pos >= self.total:
            return None
        return self.indices[self.pos]

    def load_images_for_group(self, gid: int):
        group = self.groups[gid]
        folder = self.subfolders[gid] if gid < len(self.subfolders) else None
        pair_candidates = [
            it
            for it in group
            if isinstance(it, dict)
            and isinstance(it.get("image_path"), str)
            and isinstance(it.get("box"), list)
            and len(it.get("box", [])) == 4
        ]
        if len(pair_candidates) < 1 or folder is None:
            return None

        pair_candidates = sorted(pair_candidates, key=lambda it: it.get("image_path", ""))
        n = len(pair_candidates)
        if n >= 4:
            start = max(0, min((n // 2) - 1, n - 4))
            selected = pair_candidates[start:start + 4]
        else:
            selected = pair_candidates

        image_infos = []
        for it in selected:
            p = resolve_image_path(folder, it["image_path"])
            if p.exists():
                image_infos.append((it, p))

        if not image_infos:
            return None

        return folder.name, image_infos

    def pil_to_tk(self, pil_img, max_h=360):
        w, h = pil_img.size
        if h > max_h:
            new_w = int(round(w * (max_h / h)))
            pil_img = pil_img.resize((new_w, max_h), Image.Resampling.BILINEAR)
        return ImageTk.PhotoImage(pil_img)

    def update_view(self):
        gid = self.current_group_idx()
        if gid is None:
            self.info_label.config(text="No groups to display")
            return

        res = self.load_images_for_group(gid)
        if res is None:
            self.info_label.config(text=f"Group {gid} has no valid images")
            return

        folder_name, image_infos = res
        try:
            pil_images = [Image.open(path).convert("RGB") for _, path in image_infos]
        except Exception as e:
            self.info_label.config(text=f"Failed to open images: {e}")
            return

        for i in range(4):
            r, c = divmod(i, 2)
            if i < len(pil_images):
                imgtk = self.pil_to_tk(pil_images[i])
                self.imgtk_refs[r][c] = imgtk
                self.img_canvases[r][c].config(image=imgtk, text="")
            else:
                self.imgtk_refs[r][c] = None
                self.img_canvases[r][c].config(image="", text="")

        current_types = [it.get("type", "Special Car") for it in self.groups[gid] if isinstance(it, dict)]
        uniq = set(current_types)
        display_type = ",".join(sorted(uniq)) if len(uniq) <= 3 else (list(uniq)[0] + ",mixed")

        orig_major = self.group_majority[gid]

        # Set radiobutton to majority if consistent, else to first
        if len(uniq) == 1:
            self.var_type.set(list(uniq)[0])
        else:
            # prefer original majority
            self.var_type.set(orig_major)

        shown_names = ", ".join([it.get("image_path", "") for it, _ in image_infos])
        filter_info = f" | filter={self.filter_type}" if self.filter_type else ""
        self.info_label.config(text=f"Group {self.pos+1}/{self.total} | folder={folder_name} | shown={shown_names} | types_in_group={display_type} | orig_major={orig_major}{filter_info}")

        self.viewed.add(gid)
        self.update_status()

    def _current_group_majority(self, gid: int):
        g = self.groups[gid]
        types = [it.get("type", "Special Car") for it in g if isinstance(it, dict)]
        if not types:
            return "Special Car"
        return Counter(types).most_common(1)[0][0]

    def save_current(self):
        gid = self.current_group_idx()
        if gid is None:
            return
        new_type = self.var_type.get()
        if not new_type:
            messagebox.showwarning("No selection", "Please select a type before saving")
            return
        changed = False
        # Update ALL images in the folder to the same type (folder-level sync)
        for it in self.groups[gid]:
            if not isinstance(it, dict):
                continue
            if it.get("type") != new_type:
                it["type"] = new_type
                # Preserve type_confidence if exists, otherwise set to 0.0
                if "type_confidence" not in it:
                    it["type_confidence"] = 0.0
                changed = True
        if changed:
            self.changed.add(gid)
        elif gid in self.changed:
            self.changed.remove(gid)
        self.update_status()

    def on_type_selected(self):
        self.save_current()
        self._save_json_silent()

    def _save_json_silent(self):
        try:
            tmp = self.json_path.with_suffix(self.json_path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.groups, f, ensure_ascii=False, indent=2)
            tmp.replace(self.json_path)
        except Exception as e:
            self.status_label.config(text=f"Auto-save failed: {e}")

    def next(self):
        if self.pos < self.total - 1:
            self.pos += 1
            self.update_view()

    def prev(self):
        if self.pos > 0:
            self.pos -= 1
            self.update_view()

    def goto_index(self):
        if self.total <= 0:
            return
        raw = self.jump_entry.get().strip()
        if not raw:
            return
        try:
            idx = int(raw)
        except ValueError:
            messagebox.showwarning("Invalid input", "Please enter an integer index")
            return

        if idx < 1 or idx > self.total:
            messagebox.showwarning("Out of range", f"Index must be in [1, {self.total}]")
            return

        self.pos = idx - 1
        self.update_view()

    def update_status(self):
        viewed = len(self.viewed)
        total = len(self.groups)
        diff_total = 0
        diff_viewed = 0
        for gid in range(len(self.groups)):
            curr_major = self._current_group_majority(gid)
            old_major = self.group_majority[gid] if gid < len(self.group_majority) else "Special Car"
            if curr_major != old_major:
                diff_total += 1
                if gid in self.viewed:
                    diff_viewed += 1

        err_rate = (diff_total / total) * 100.0 if total > 0 else 0.0
        filter_info = f" | Filter={self.filter_type}" if self.filter_type else ""
        self.status_label.config(
            text=(
                f"Viewed={viewed} | DiffViewed={diff_viewed} | DiffTotal={diff_total} | Total={total} | "
                f"ErrorRate={err_rate:.2f}%{filter_info} | JSON={self.json_path.name}"
            )
        )

    def save_json(self):
        # Overwrite JSON file atomically
        try:
            tmp = self.json_path.with_suffix(self.json_path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.groups, f, ensure_ascii=False, indent=2)
            tmp.replace(self.json_path)
            messagebox.showinfo("Saved", f"Saved to {self.json_path}")
        except Exception as e:
            messagebox.showerror("Save failed", str(e))

    def audit_and_fix_all(self):
        # For each group, compute majority and set all items to majority
        changed_count = 0
        for gid, g in enumerate(self.groups):
            types = [it.get("type", "Special Car") for it in g if isinstance(it, dict)]
            if not types:
                continue
            c = Counter(types)
            maj, cnt = c.most_common(1)[0]
            # If not all same, set to majority
            if len(c) > 1:
                for it in g:
                    if isinstance(it, dict):
                        if it.get("type") != maj:
                            it["type"] = maj
                            changed_count += 1
        messagebox.showinfo("Audit Result", f"Applied majority-fix to {changed_count} items across groups")
        # refresh majority cache
        self.group_majority = [Counter([it.get("type", "Special Car") for it in g if isinstance(it, dict)]).most_common(1)[0][0] if any(isinstance(it, dict) for it in g) else "Special Car" for g in self.groups]
        self.update_status()


def parse_args():
    parser = argparse.ArgumentParser("Label type GUI for anns_nested.json")
    parser.add_argument("--input_json", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--mode", type=str, default="sample", choices=["sample", "all"])
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--filter_type", type=str, default=None,
                        help="Filter folders by vehicle type (e.g., 'Special Car', 'SUV'). Only folders containing this type will be shown.")
    parser.add_argument("--audit_only", action="store_true", help="Headless mode: apply per-folder majority fix and save JSON without GUI")
    return parser.parse_args()


def main():
    args = parse_args()
    json_path = Path(args.input_json)
    image_root = Path(args.image_root)
    if not json_path.exists():
        print("input_json not found:", json_path)
        return
    if not image_root.exists():
        print("image_root not found:", image_root)
        return

    if args.audit_only:
        groups = load_nested_results(json_path)
        changed = audit_fix_majority(groups)
        save_nested_json(json_path, groups)
        print(f"[DONE] audit_only finished, changed_items={changed}, saved={json_path}")
        return

    if not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "当前环境没有图形显示（DISPLAY 未设置），无法启动 Tkinter GUI。\n"
            "可选方案：\n"
            "1) 在有桌面的本地环境运行本脚本；\n"
            "2) 使用带 X11 转发的远程会话；\n"
            "3) 先用 --audit_only 在无界面环境做多数投票清洗。"
        )

    random.seed(42)
    LabelTypeGUI(json_path, image_root, mode=args.mode, num_samples=args.num_samples, filter_type=args.filter_type)


if __name__ == "__main__":
    main()
