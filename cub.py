import os
from PIL import Image
import pandas as pd
from torch.utils.data import Dataset
import torch

class CUB(Dataset):
    def __init__(self, root, train, transform=None):
        self.root = root
        self.transform = transform
        self.train = train

        # Load metadata files
        img_txt_path = os.path.join(root, 'images.txt')
        bbox_txt_path = os.path.join(root, 'bounding_boxes.txt')
        label_txt_path = os.path.join(root, 'image_class_labels.txt')
        split_txt_path = os.path.join(root, 'train_test_split.txt')

        img_df = pd.read_csv(img_txt_path, sep=' ', header=None, names=['image_id', 'file_path'])
        bbox_df = pd.read_csv(bbox_txt_path, sep=' ', header=None, names=['image_id', 'x', 'y', 'w', 'h'])
        label_df = pd.read_csv(label_txt_path, sep=' ', header=None, names=['image_id', 'class_id'])
        split_df = pd.read_csv(split_txt_path, sep=' ', header=None, names=['image_id', 'is_train'])

        # Merge metadata
        df = img_df.merge(bbox_df, on='image_id') \
                   .merge(label_df, on='image_id') \
                   .merge(split_df, on='image_id')

        # Filter by train/test split
        self.df = df[df['is_train'] == int(train)].reset_index(drop=True)
        self.img_dir = os.path.join(root, 'images')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['file_path'])

        # Load image
        with Image.open(img_path) as img:
            img_w, img_h = img.size
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Normalize bounding box
        norm_bbox = torch.tensor([
            (row['x'] - 1) / img_w,
            (row['y'] - 1) / img_h,
            row['w'] / img_w,
            row['h'] / img_h,
        ], dtype=torch.float32)

        label = row['class_id'] - 1

        if self.train:
            return image, label
        else:
            return image, label, norm_bbox
