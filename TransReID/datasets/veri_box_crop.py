import os
import os.path as osp
from .bases import BaseImageDataset
from .box_utils import BoxAnnotationLoader, extract_image_key_from_path


class VeRiBoxCrop(BaseImageDataset):
    """
    支持Box裁剪的3DRealCar数据集

    在VeRi基础上增加box裁剪功能：
    1. 加载box_annotations.json
    2. 在__getitem__时裁剪box区域
    3. Padding成方形后返回

    目录结构要求：
        root_dir/
        ├── train/
        │   ├── car_id_001/
        │   │   ├── 001.jpg
        │   │   └── ...
        │   └── ...
        ├── query/
        │   ├── car_id_002/
        │   │   └── 001.jpg
        │   └── ...
        └── gallery/
            ├── car_id_002/
            │   ├── 002.jpg
            │   └── ...
            └── ...

    Box标注文件：
        box_annotations.json (由 prepare_box_annotations.py 生成)
    """

    def __init__(self, root='', box_json_path='', verbose=True, **kwargs):
        super(VeRiBoxCrop, self).__init__()
        self.dataset_dir = root
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')

        # 检查目录是否存在
        for d in [self.train_dir, self.query_dir, self.gallery_dir]:
            if not osp.exists(d):
                raise RuntimeError(f"目录不存在: {d}")

        # 加载box标注
        if box_json_path and osp.exists(box_json_path):
            self.box_loader = BoxAnnotationLoader(box_json_path)
            self.use_box_crop = True
            if verbose:
                print(f"[INFO] Box crop enabled, loaded annotations from: {box_json_path}")
        else:
            self.box_loader = None
            self.use_box_crop = False
            if verbose:
                print("[WARN] Box annotations not found, using full image")

        # 加载数据（返回4个元素：img_path, pid, camid, viewid）
        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        # 打印数据集统计
        if verbose:
            print("=> 3DRealCar ReID 数据集加载完成 (Box Crop Mode)")
            self.print_dataset_statistics(train, query, gallery)

            # 统计有box标注的图片数量
            if self.use_box_crop:
                train_with_box = sum(1 for img_path, _, _, _ in train if self.has_box_annotation(img_path))
                query_with_box = sum(1 for img_path, _, _, _ in query if self.has_box_annotation(img_path))
                gallery_with_box = sum(1 for img_path, _, _, _ in gallery if self.has_box_annotation(img_path))

                print(f"[INFO] Images with box annotations:")
                print(f"  Train: {train_with_box}/{len(train)} ({train_with_box/len(train)*100:.1f}%)")
                print(f"  Query: {query_with_box}/{len(query)} ({query_with_box/len(query)*100:.1f}%)")
                print(f"  Gallery: {gallery_with_box}/{len(gallery)} ({gallery_with_box/len(gallery)*100:.1f}%)")

        self.train = train
        self.query = query
        self.gallery = gallery

        # 自动统计所有必需参数（兼容 viewid）
        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _process_dir(self, dir_path, relabel=False):
        dataset = []
        pid_container = set()

        # 遍历每个车辆ID文件夹
        for car_id in os.listdir(dir_path):
            car_dir = osp.join(dir_path, car_id)
            if not osp.isdir(car_dir):
                continue

            # 遍历该ID下的所有图片
            for img_name in os.listdir(car_dir):
                if not img_name.endswith(('.jpg', '.png', '.jpeg')):
                    continue

                img_path = osp.join(car_dir, img_name)
                pid = car_id  # 直接用文件夹名作为车辆ID
                camid = 0     # 同相机场景，camid统一设为0
                viewid = 0    # 无视角标注，viewid统一设为0

                dataset.append((img_path, pid, camid, viewid))
                pid_container.add(pid)

        # 重新映射ID为连续整数（仅训练集需要）
        if relabel:
            pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}
            dataset = [(img_path, pid2label[pid], camid, viewid) for img_path, pid, camid, viewid in dataset]

        return dataset

    def get_box_annotation(self, img_path):
        """
        获取图片的box标注

        Args:
            img_path: 图片完整路径

        Returns:
            box: [x1, y1, x2, y2] 归一化坐标，如果不存在返回None
        """
        if not self.use_box_crop:
            return None

        # 提取image_key
        image_key = extract_image_key_from_path(img_path, self.dataset_dir)

        # 查询box
        box = self.box_loader.get_box(image_key)
        return box

    def has_box_annotation(self, img_path):
        """检查图片是否有box标注"""
        if not self.use_box_crop:
            return False

        image_key = extract_image_key_from_path(img_path, self.dataset_dir)
        return self.box_loader.has_box(image_key)