from torch.utils.data import DataLoader
import torchvision
from torch.utils.tensorboard import SummaryWriter

test_dataset=torchvision.datasets.CIFAR10(root=r"basic_knowledge\torchvision_CIFAR_dataset",train=False,transform=torchvision.transforms.ToTensor())

test_dataloader=DataLoader(dataset=test_dataset,batch_size=64,shuffle=True,drop_last=True)

writer=SummaryWriter(log_dir="basic_knowledge/test_dataloader/logs")
for epoch in range(2):
    step=0
    for data in test_dataloader:
        img,target=data
        writer.add_images(tag="Epoch{}".format(epoch),img_tensor=img,global_step=step)
        step+=1

writer.close()
