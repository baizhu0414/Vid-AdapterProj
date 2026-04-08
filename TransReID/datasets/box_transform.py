"""
Box裁剪的Transform类

在数据增强pipeline中集成box裁剪和padding功能
"""

from PIL import Image
from .box_utils import process_image_with_box


class BoxCropTransform:
    """
    Box裁剪Transform

    在Resize之前应用，将图片裁剪到box区域并padding成方形
    """

    def __init__(self, dataset, expand_ratio=0.1, padding_mode='square', fill_value=0, min_size=64):
        """
        Args:
            dataset: 数据集对象（需要有get_box_annotation方法）
            expand_ratio: box扩展比例
            padding_mode: 'square' 或 'stretch'
            fill_value: padding填充值
            min_size: 最小box尺寸
        """
        self.dataset = dataset
        self.expand_ratio = expand_ratio
        self.padding_mode = padding_mode
        self.fill_value = fill_value
        self.min_size = min_size

        # 统计信息
        self.total_calls = 0
        self.valid_crops = 0
        self.invalid_crops = 0
        self.no_box = 0

    def __call__(self, img, img_path=None):
        """
        Args:
            img: PIL Image
            img_path: 图片路径（用于查询box）

        Returns:
            processed_img: PIL Image
        """
        self.total_calls += 1

        # 如果没有提供img_path，直接返回原图
        if img_path is None:
            self.no_box += 1
            if self.padding_mode == 'square':
                from .box_utils import pad_to_square
                return pad_to_square(img, self.fill_value)
            return img

        # 获取box标注
        box = self.dataset.get_box_annotation(img_path)

        if box is None:
            self.no_box += 1

        # 处理图片
        processed_img, is_valid = process_image_with_box(
            img, box,
            expand_ratio=self.expand_ratio,
            padding_mode=self.padding_mode,
            fill_value=self.fill_value,
            min_size=self.min_size
        )

        if is_valid:
            self.valid_crops += 1
        else:
            self.invalid_crops += 1

        return processed_img

    def get_stats(self):
        """获取统计信息"""
        return {
            'total_calls': self.total_calls,
            'valid_crops': self.valid_crops,
            'invalid_crops': self.invalid_crops,
            'no_box': self.no_box,
            'valid_rate': self.valid_crops / max(1, self.total_calls) * 100
        }

    def print_stats(self):
        """打印统计信息"""
        stats = self.get_stats()
        print(f"[BoxCropTransform Stats]")
        print(f"  Total calls: {stats['total_calls']}")
        print(f"  Valid crops: {stats['valid_crops']} ({stats['valid_rate']:.1f}%)")
        print(f"  Invalid crops: {stats['invalid_crops']}")
        print(f"  No box: {stats['no_box']}")


class BoxCropWrapper:
    """
    包装原始Transform，在Resize之前插入BoxCrop

    用法:
        original_transform = T.Compose([T.Resize(...), T.ToTensor(), ...])
        wrapped_transform = BoxCropWrapper(original_transform, dataset, cfg)
    """

    def __init__(self, base_transform, dataset, cfg):
        """
        Args:
            base_transform: 原始的transform pipeline
            dataset: 数据集对象
            cfg: 配置对象
        """
        self.base_transform = base_transform
        self.dataset = dataset
        self.cfg = cfg

        # 创建box crop transform
        if hasattr(cfg.INPUT, 'USE_BOX_CROP') and cfg.INPUT.USE_BOX_CROP:
            self.box_crop = BoxCropTransform(
                dataset=dataset,
                expand_ratio=getattr(cfg.INPUT, 'BOX_EXPAND_RATIO', 0.1),
                padding_mode=getattr(cfg.INPUT, 'BOX_PADDING_MODE', 'square'),
                fill_value=getattr(cfg.INPUT, 'BOX_FILL_VALUE', 0),
                min_size=getattr(cfg.INPUT, 'BOX_MIN_SIZE', 64)
            )
            self.use_box_crop = True
        else:
            self.box_crop = None
            self.use_box_crop = False

    def __call__(self, img, img_path=None):
        """
        Args:
            img: PIL Image
            img_path: 图片路径

        Returns:
            transformed_img: Tensor
        """
        # 1. 先应用box crop（如果启用）
        if self.use_box_crop:
            img = self.box_crop(img, img_path)

        # 2. 应用原始transform
        return self.base_transform(img)

    def get_box_crop_stats(self):
        """获取box crop统计信息"""
        if self.use_box_crop:
            return self.box_crop.get_stats()
        return None

    def print_box_crop_stats(self):
        """打印box crop统计信息"""
        if self.use_box_crop:
            self.box_crop.print_stats()