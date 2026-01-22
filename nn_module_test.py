import torch

class Add_Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,input):
        output=input+1
        return output

add_model=Add_Model()

x=add_model(1)
print(x)
