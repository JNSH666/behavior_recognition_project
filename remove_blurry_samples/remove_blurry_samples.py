#!/usr/bin/env python3
"""
模糊图片剔除工具（逐张图片判断）
对于 input_dir 下的所有图片文件，计算模糊度，如果低于阈值，则移动到 output_dir 下保持相同的相对路径。
清晰的图片保留在原位置。
使用方法：
    python3 remove_blurry_images.py --input_dir /path/to/Before --output_dir /path/to/After --threshold 100.0
"""

import os
import shutil
import argparse
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def compute_blurriness(image_path):
    """计算单张图像的拉普拉斯方差"""
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        lap = cv2.Laplacian(img, cv2.CV_64F)
        return np.var(lap)
    except Exception as e:
        logging.error(f"Error processing {image_path}: {e}")
        return None

def process_image(image_path, threshold, output_base, dry_run, input_dir):
    """
    处理单张图片：如果模糊，则移动到 output_base 下的对应相对路径。
    返回：(image_path, is_blurry, blur_val)
    """
    blur_val = compute_blurriness(image_path)
    if blur_val is None:
        # 无法读取，视为模糊并移动（可根据需求调整）
        is_blurry = True
    else:
        is_blurry = blur_val < threshold

    rel_path = os.path.relpath(image_path, start=input_dir)
    dest_path = os.path.join(output_base, rel_path)

    if is_blurry:
        if not dry_run:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            shutil.move(image_path, dest_path)
            logging.info(f"Moved blurry image: {image_path} -> {dest_path} (blur={blur_val:.2f})")
        else:
            logging.info(f"[DRY RUN] Would move blurry image: {image_path} (blur={blur_val:.2f})")
    else:
        logging.debug(f"Image {image_path} is clear (blur={blur_val:.2f})")

    return image_path, is_blurry, blur_val

def collect_images(input_dir, exts):
    """递归收集所有图片文件路径"""
    image_paths = []
    for root, dirs, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(exts):
                image_paths.append(os.path.join(root, f))
    return image_paths

def main():
    parser = argparse.ArgumentParser(description="剔除模糊图片（逐张判断，只移动模糊图片）")
    parser.add_argument('--input_dir', '-i', required=True, help='输入数据根目录')
    parser.add_argument('--output_dir', '-o', default='blurred_images', help='存放模糊图片的输出目录')
    parser.add_argument('--threshold', '-t', type=float, default=100.0, help='拉普拉斯方差阈值')
    parser.add_argument('--dry_run', '-n', action='store_true', help='仅打印，不实际移动')
    parser.add_argument('--workers', '-w', type=int, default=4, help='并发线程数')
    parser.add_argument('--extensions', default='.jpg,.jpeg,.png', help='逗号分隔的图像扩展名')
    args = parser.parse_args()

    exts = tuple(ext.strip().lower() for ext in args.extensions.split(','))

    # 收集所有图片
    image_paths = collect_images(args.input_dir, exts)
    logging.info(f"找到 {len(image_paths)} 张图片")

    if not image_paths:
        logging.warning("未找到任何图片，请检查目录和扩展名。")
        return

    if not args.dry_run:
        os.makedirs(args.output_dir, exist_ok=True)

    blurry_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_image, img_path, args.threshold,
                                    args.output_dir, args.dry_run, args.input_dir)
                   for img_path in image_paths]
        for future in as_completed(futures):
            path, blurry, blur_val = future.result()
            if blurry:
                blurry_count += 1

    logging.info(f"处理完成。总图片数：{len(image_paths)}，模糊图片数：{blurry_count}，清晰图片数：{len(image_paths)-blurry_count}")
    if not args.dry_run:
        logging.info(f"模糊图片已移动到: {os.path.abspath(args.output_dir)} 下的对应路径中")
        logging.info("原文件夹结构保持不变（清晰的图片保留在原位）")

if __name__ == "__main__":
    main()
