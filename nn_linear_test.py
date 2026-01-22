import torchvision
from torch.utils.data import DataLoader
import torch
from torch.utils.tensorboard import SummaryWriter

test_data=torchvision.datasets.CIFAR10(root=r"D:\projects\pytorch_self_learn\basic_knowledge\torchvision_CIFAR_dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)
test_dataset=DataLoader(dataset=test_data,batch_size=64)  

class Mymodel(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.linear=torch.nn.Linear(in_features=3072,out_features=10)

    def forward(self,input):
        output=self.linear(input)
        return output 
 
mymodel=Mymodel()

writer=SummaryWriter(log_dir="basic_knowledge/nn_linear_logs")
step=0
for data in test_data:
    img,target=data
    img=img.reshape([1,1,1,-1])
    #print(img.shape)
    linear_img=mymodel.linear(img)
    #print(linear_img.shape)
    writer.add_images(tag="linear_img",img_tensor=linear_img,global_step=step)
    step+=1

writer.close()
