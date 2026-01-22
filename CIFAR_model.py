import torch.nn as nn
from torchvision import datasets
import torchvision
from torch.utils.data import DataLoader
import torch
from torch.utils.tensorboard import SummaryWriter
import time
import os

train_data=datasets.CIFAR10(root=r"basic_knowledge\torchvision_CIFAR_dataset",train=True,transform=torchvision.transforms.ToTensor(),download=True)
test_data=datasets.CIFAR10(root=r"basic_knowledge\torchvision_CIFAR_dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)
test_dataset=DataLoader(dataset=test_data,batch_size=64)
train_dataset=DataLoader(dataset=train_data,batch_size=64)
test_size=len(test_data)
train_size=len(train_data)
save_dir=r"basic_knowledge\CIFAR_trained_model"

class CIFAR_Model(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sequence=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=32,kernel_size=5,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32,out_channels=32,kernel_size=5,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=5,padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(start_dim=1,end_dim=-1),
            nn.Linear(in_features=1024,out_features=64),
            nn.ReLU(),
            nn.Linear(in_features=64,out_features=10),
        )
    
    def forward(self,input):
        output=self.sequence(input)
        return output
    
CIFAR_model=CIFAR_Model()
if torch.cuda.is_available():
    CIFAR_model=CIFAR_model.cuda()

loss_func=nn.CrossEntropyLoss()
if torch.cuda.is_available():
    loss_func=loss_func.cuda()

learning_rate=0.01
optim=torch.optim.SGD(CIFAR_model.parameters(),lr=learning_rate)
writer=SummaryWriter(log_dir="basic_knowledge/CIFAR_model_logs")
total_train_steps=0
total_test_steps=0
epoch=10


for i in range(epoch):
    start_time=time.time()
    CIFAR_model.train()
    for data in train_dataset:
        optim.zero_grad()
        train_imgs,train_targets=data
        if torch.cuda.is_available():
            train_imgs=train_imgs.cuda()
            train_targets=train_targets.cuda()
        train_outputs=CIFAR_model(train_imgs)

        loss=loss_func(train_outputs,train_targets)
        loss.backward()
        optim.step()
      
        total_train_steps+=1
        if total_train_steps %100==0:
            print("训练次数:{},Loss:{}".format(total_train_steps,loss.item()))
            writer.add_scalar(tag="train_loss",scalar_value=loss,global_step=total_train_steps)
    
    end_time=time.time()
    print("第{}轮训练用时:{}".format(i,end_time - start_time))

    test_loss=0.0
    total_accuracy=0
    with torch.no_grad():
        CIFAR_model.eval()
        for data in test_dataset:
            test_imgs,test_targets=data
            if torch.cuda.is_available():
                test_imgs=test_imgs.cuda()
                test_targets=test_targets.cuda()
            test_outputs=CIFAR_model(test_imgs)

            loss=loss_func(test_outputs,test_targets)
            test_loss+=loss.item()
            accuracy= (test_outputs.argmax(1)==test_targets).sum()
            total_accuracy+=accuracy
    
    print("整体loss:{}".format(test_loss))
    print("整体正确率：{}".format(total_accuracy/test_size))
    writer.add_scalar(tag="test_loss",scalar_value=test_loss,global_step=total_test_steps)
    writer.add_scalar(tag="test_accuracy",scalar_value=total_accuracy/test_size,global_step=total_test_steps)
    total_test_steps+=1

    save_path = os.path.join(save_dir, "CIFAR_model_{}.pth".format(i))
    torch.save(CIFAR_model.state_dict(),save_path)
    print("模型已保存至{}".format(save_path))

writer.close()

    


