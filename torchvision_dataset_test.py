import torchvision
from torch.utils.tensorboard import SummaryWriter

compose_trans=torchvision.transforms.Compose([
    torchvision.transforms.Resize(256),
    torchvision.transforms.ToTensor(),
])
train_dataset=torchvision.datasets.CIFAR10(root="basic_knowledge/torchvision_CIFAR_dataset",train=True,transform=compose_trans,download=True)
test_dataset=torchvision.datasets.CIFAR10(root="basic_knowledge/torchvision_CIFAR_dataset",train=False,transform=compose_trans,download=True)

writer=SummaryWriter("basic_knowledge/torchvision_CIFAR_logs")

for i in range(20):
    img,target=test_dataset[i]
    writer.add_image(tag="picture",img_tensor=img,global_step=i)
    
writer.close()
