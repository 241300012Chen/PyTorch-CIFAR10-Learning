import torch
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets
import torchvision
from torch.utils.data import DataLoader

test_data=datasets.CIFAR10(root=r"D:\projects\pytorch_self_learn\basic_knowledge\torchvision_CIFAR_dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)
test_dataset=DataLoader(dataset=test_data,batch_size=64)

class Maxpool2d_kernelsize_3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool=torch.nn.MaxPool2d(kernel_size=3,ceil_mode=True)

    def forward(self,input):
        output=self.maxpool(input)
        return output


maxpool2d_kernelsize_3=Maxpool2d_kernelsize_3()
writer=SummaryWriter(log_dir="basic_knowledge/maxpool_logs")

step=0
for data in test_dataset:
    img,target=data
    pool_data=maxpool2d_kernelsize_3(img)
    writer.add_images(tag="pool_img",img_tensor=pool_data,global_step=step)
    #print(f"正在处理 Step: {step}")
    step+=1

writer.close()

