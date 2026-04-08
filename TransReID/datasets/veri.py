import os
import os.path as osp
from .bases import BaseImageDataset

class VeRi(BaseImageDataset):
    """
    适配 3DRealCar 数据集的最终版（完全兼容 TransReID 接口）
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
    """
    def __init__(self, root='', verbose=True, **kwargs):
        super(VeRi, self).__init__()
        self.dataset_dir = root
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')

        # 检查目录是否存在
        for d in [self.train_dir, self.query_dir, self.gallery_dir]:
            if not osp.exists(d):
                raise RuntimeError(f"目录不存在: {d}")

        # 加载数据（返回4个元素：img_path, pid, camid, viewid）
        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        # 打印数据集统计
        if verbose:
            print("=> 3DRealCar ReID 数据集加载完成")
            self.print_dataset_statistics(train, query, gallery)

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
                
                dataset.append((img_path, pid, camid, viewid))  # 【关键】返回4个元素
                pid_container.add(pid)

        # 重新映射ID为连续整数（仅训练集需要）
        if relabel:
            pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}
            dataset = [(img_path, pid2label[pid], camid, viewid) for img_path, pid, camid, viewid in dataset]

        return dataset