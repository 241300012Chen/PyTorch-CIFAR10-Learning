import torchvision
from torch.utils.tensorboard import SummaryWriter
from torch.nn import Conv2d
from torch.utils.data import DataLoader
import torch

writer=SummaryWriter(log_dir="basic_knowledge/conv_test_logs")

test_dataset=torchvision.datasets.CIFAR10(root=r"basic_knowledge\torchvision_CIFAR_dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)

dataloader=DataLoader(dataset=test_dataset,batch_size=64,shuffle=True,drop_last=True)

class Conv2d_Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=Conv2d(in_channels=3,out_channels=6,kernel_size=(3,3))
    
    def forward(self,input):
        output=self.conv(input)
        return output
    
conv2d_model=Conv2d_Model()


for epoch in range(2):
    step=0
    for data in dataloader:
        img,target=data
        conv2d_img=conv2d_model(img)
        conv2d_img=conv2d_img.reshape((-1,3,30,30))
        writer.add_images(tag="Epoch{}".format(epoch),img_tensor=conv2d_img,global_step=step)
        step+=1

writer.close()