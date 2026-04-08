"""
支持Box裁剪的ImageDataset类
"""

from PIL import Image
from torch.utils.data import Dataset
import os.path as osp


def read_image(img_path):
    """Keep reading image until succeed."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError(f"{img_path} does not exist")
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print(f"IOError incurred when reading '{img_path}'. Will redo. Don't worry. Just chill.")
            pass
    return img


class ImageDatasetWithBoxCrop(Dataset):
    """
    支持Box裁剪的ImageDataset

    在原始ImageDataset基础上增加：
    1. 传递img_path给transform（用于查询box）
    2. 支持box裁剪的transform wrapper
    """

    def __init__(self, dataset, transform=None, dataset_obj=None):
        """
        Args:
            dataset: 数据列表 [(img_path, pid, camid, viewid), ...]
            transform: transform pipeline（可以是BoxCropWrapper）
            dataset_obj: 数据集对象（用于查询box标注）
        """
        self.dataset = dataset
        self.transform = transform
        self.dataset_obj = dataset_obj  # 用于查询box

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, trackid = self.dataset[index]
        img = read_image(img_path)

        # 如果transform支持img_path参数，传递给它
        if self.transform is not None:
            if hasattr(self.transform, '__call__'):
                # 检查transform是否接受img_path参数
                import inspect
                sig = inspect.signature(self.transform.__call__)
                if 'img_path' in sig.parameters:
                    img = self.transform(img, img_path=img_path)
                else:
                    img = self.transform(img)
            else:
                img = self.transform(img)

        return img, pid, camid, trackid, img_path.split('/')[-1]