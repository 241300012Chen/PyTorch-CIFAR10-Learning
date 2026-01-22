#%%
from PIL import Image
from torch.utils.data import Dataset
import os


# %%
class Mydata(Dataset):
    def __init__(self,root_dir,label_dir):
        self.root_dir=root_dir
        self.label_dir=label_dir
        self.path=os.path.join (self.root_dir,self.label_dir)
        self.img_lst=os.listdir(self.path)

    def __getitem__(self, index):
        img_name=self.img_lst[index]
        img_path=os.path.join(self.path,img_name)
        img=Image.open(img_path)
        label=self.label_dir
        return img,label

    def __len__(self):
        return len(self.img_lst)
    
# %%
ants_dataset=Mydata("D:\\projects\\pytorch_self_learn\\basic_knowledge\\bees_ants_data\\hymenoptera_data\\train","ants")
bees_dataset=Mydata("D:\\projects\\pytorch_self_learn\\basic_knowledge\\bees_ants_data\\hymenoptera_data\\train","bees")

# %%
ant_img,ant_label=ants_dataset.__getitem__(0)
Image._show(ant_img)