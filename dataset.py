import os 
from PIL import Image 
from torch.utils.data import Dataset 
from sklearn.model_selection import train_test_split
import numpy as np
import torch
import random
from torchvision import transforms 
import torchvision.transforms.functional as TF


class LandCoverDataset(Dataset):
    def __init__(self,  patch_names, output_dir, transform = None, train = True, crop_size = 256):
        self.patch_names = patch_names 
        self.transform = transform
        self.output_dir = output_dir
        self.train = train
        self.crop_size = crop_size
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
    
    def __len__(self):
        return len(self.patch_names)

    def __getitem__(self,idx):
        patch_name = self.patch_names[idx]
        img_path = os.path.join(self.output_dir, patch_name + ".jpg")
        mask_path = os.path.join(self.output_dir, patch_name + "_m.png")

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") #converts to grayscale

        if self.train:
            top = random.randint(0,512 - self.crop_size)
            left = random.randint(0, 512 - self.crop_size)
            image = TF.crop(image, top, left, self.crop_size, self.crop_size)
            mask = TF.crop(mask, top, left, self.crop_size, self.crop_size)

            if random.random() > 0.5:      # one coin flip, both get flipped
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

        image = TF.to_tensor(image)
        image = TF.normalize(image, self.mean, self.std)
        mask = torch.from_numpy(np.array(mask)).long() 

        return image, mask
    
        '''if self.transform: 
           image = self.transform(image)

        mask = torch.from_numpy(np.array(mask)).long() #gives a (512, 512) numpy array of uint8 integers and .long() cobverts to int64 so that its easier to calculate cross entropy loss
        return image, mask'''


def make_splits(txt_dir, output_dir ):
      def read_txt(path):
          with open(path, "r") as f :
              return [line.strip() for line in f.readlines() if line.strip()]
      train_patches = read_txt(os.path.join(txt_dir, "train.txt"))
      val_patches = read_txt(os.path.join(txt_dir, "val.txt"))
      test_patches = read_txt(os.path.join(txt_dir, "test.txt"))

      return train_patches, val_patches, test_patches 



if __name__ == "__main__":
    train_patches, val_patches, test_patches = make_splits("landcover_ai", "landcover_ai/output")
    print(f"Train: {len(train_patches)}, Val: {len(val_patches)}, Test: {len(test_patches)}")

    train_ds = LandCoverDataset(train_patches, "landcover_ai/output", train=True)
    image, mask = train_ds[0]
    print(f"Train image: {image.shape}, mask: {mask.shape}")   # (3, 256, 256) and (256, 256)

    val_ds = LandCoverDataset(val_patches, "landcover_ai/output", train=False)
    image, mask = val_ds[0]
    print(f"Val image: {image.shape}, mask: {mask.shape}")     # (3, 512, 512) and (512, 512)
    print(f"Mask unique values: {mask.unique()}, dtype: {mask.dtype}")  







                                                                                                                                
      

      
      
           




