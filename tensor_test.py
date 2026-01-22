from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np

first_writer=SummaryWriter(log_dir="basic_knowledge\\tensor_logs")

"""
for i in range(100):
    first_writer.add_scalar(tag="y=2x",scalar_value=2*i,global_step=i)

first_writer.close()
"""

ant_img_path=r"basic_knowledge\bees_ants_data\hymenoptera_data\train\ants\0013035.jpg"
ant_img=Image.open(ant_img_path)
ant_np_img=np.array(ant_img)
bee_img_path=r"basic_knowledge\bees_ants_data\hymenoptera_data\train\bees\16838648_415acd9e3f.jpg"
bee_img=Image.open(bee_img_path)
bee_np_img=np.array(bee_img)
#print(type(np_img))
#print(np_img.shape)

first_writer.add_image(tag="ant_bee_img",img_tensor=ant_np_img,global_step=1,dataformats="HWC")
first_writer.add_image(tag="ant_bee_img",img_tensor=bee_np_img,global_step=2,dataformats="HWC")
first_writer.close()

