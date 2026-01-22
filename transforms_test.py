from torchvision import transforms
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

img_path=r"basic_knowledge\bees_ants_data\hymenoptera_data\train\ants\0013035.jpg"
img=Image.open(img_path)

#ToTensor
totensor_trans=transforms.ToTensor()
tensor_img=totensor_trans(img)
print(tensor_img[0][0][0])

#Normalize
normalize_trans=transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
normalized_img=normalize_trans(tensor_img)
print(normalized_img[0][0][0])

writer=SummaryWriter("basic_knowledge/transform_test_logs")
writer.add_image(tag="ants",img_tensor=tensor_img,global_step=1)
writer.add_image(tag="ants",img_tensor=normalized_img,global_step=2)
writer.close()

#Resize
resize_trans=transforms.Resize((512,512))
resize_img=resize_trans(img)
resize_tensor_img=totensor_trans(resize_img)
#print(resize_tensor_img)
writer.add_image(tag="ants",img_tensor=resize_tensor_img,global_step=3)
writer.close()

#Compose plus Resize
second_resize_trans=transforms.Resize(512)
compose_trans=transforms.Compose([second_resize_trans,totensor_trans])
compose_resize_img=compose_trans(img)
writer.add_image(tag="ants",img_tensor=compose_resize_img,global_step=4)
writer.close()

#RandomCrop
randomcrop_trans=transforms.RandomCrop(256)
second_compose_trans=transforms.Compose([randomcrop_trans,totensor_trans])

for i in range(5):
    compose_randomcrop_img=second_compose_trans(img)
    writer.add_image(tag="crop_ants",img_tensor=compose_randomcrop_img,global_step=i)

writer.close()
