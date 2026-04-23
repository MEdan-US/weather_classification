import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
from PIL import Image
import torchvision.transforms as transforms
idx2label = {
    0: 'dew',
    1: 'fogsmog',
    2: 'frost',
    3: 'glaze',
    4: 'hail',
    5: 'lightning',
    6: 'rain',
    7: 'rainbow',
    8: 'rime',
    9: 'sandstorm',
    10: 'snow'
}

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224), # Hoặc size ảnh của bạn
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    #transforms.RandomRotation(15), # Mở comment nếu cần
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
test_transform = transforms.Compose([
    transforms.Resize(256),            # Thường resize lớn hơn crop size một chút
    transforms.CenterCrop(224),        # Cắt lấy vùng trung tâm
    transforms.ToTensor(),             # Chuyển thành dạng Tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        # Lớp Conv thứ nhất
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(out_channels)

        # Lớp Conv thứ hai
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.batch_norm2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # Shortcut connection (Downsample)
        # Nếu stride > 1 hoặc số lượng kênh đầu vào khác đầu ra, ta cần biến đổi shortcut
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        shortcut = self.downsample(x) # Chạy x qua downsample để khớp kích thước nếu cần

        out = self.conv1(x)
        out = self.batch_norm1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.batch_norm2(out)

        # Cộng shortcut vào đầu ra trước khi qua ReLU cuối cùng
        out += shortcut
        out = self.relu(out)

        return out
    
class ResNet(nn.Module):
    def __init__(self, residual_block, n_blocks_lst, n_classes):
        super(ResNet, self).__init__()

        # Giai đoạn đầu: Conv 7x7 -> BN -> ReLU -> MaxPool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Các khối Residual Layers
        self.conv2 = self.create_layer(residual_block, 64, 64, n_blocks_lst[0], 1)
        self.conv3 = self.create_layer(residual_block, 64, 128, n_blocks_lst[1], 2)
        self.conv4 = self.create_layer(residual_block, 128, 256, n_blocks_lst[2], 2)
        self.conv5 = self.create_layer(residual_block, 256, 512, n_blocks_lst[3], 2)

        # Giai đoạn kết thúc: Global Average Pooling -> FC
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout=nn.Dropout(p=0.5)
        self.fc1 = nn.Linear(512, n_classes)

    def create_layer(self, residual_block, in_channels, out_channels, n_blocks, stride):
        blocks = []

        # Block đầu tiên của mỗi layer có thể thay đổi stride để giảm kích thước ảnh
        first_block = residual_block(in_channels, out_channels, stride)
        blocks.append(first_block)

        # Các block sau đó giữ nguyên kích thước và số kênh (stride luôn bằng 1)
        for idx in range(1, n_blocks):
            block = residual_block(out_channels, out_channels, stride=1)
            blocks.append(block)

        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batch_norm1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        x=self.dropout(x)
        x = self.fc1(x)

        return x

@st.cache_resource
def load_model(model_path):
    model = ResNet(residual_block=ResidualBlock,n_blocks_lst=[2, 2, 2, 2],n_classes=11)
    model.load_state_dict(torch.load(model_path,map_location=torch.device('cpu')))
    model.eval()
    return model

model=load_model('ResNet_model.pth')

def inference(image,model):
  img=test_transform(image)
  img=img.unsqueeze(0)
  with torch.no_grad():
    output=model(img)
    preds=nn.Softmax(dim=1)(output)
    p_max,yhat=torch.max(preds.data,1)
    return p_max.item()*100,yhat.item()

def main():
    st.title('Weather Classification')
    st.subheader('Model: ResNet. Dataset: Weather Classification')
    option = st.selectbox('How would you like to give the input?', ('Upload Image File', 'Run Example Image 1', 'Run Example Image 2'))
    if option == "Upload Image File":
        file = st.file_uploader("Please upload an image", type=["jpg", "png"])
        if file is not None:
            image = Image.open(file)
            p, idx = inference(image, model)
            label = idx2label[idx]
            st.image(image,width=700)
            st.success(f"The uploaded image is of the {label} with {p:.2f} % probability.")
    elif option == "Run Example Image 1":
        image = Image.open("demo_1.jpg")
        p, idx = inference(image, model)
        label = idx2label[idx]
        st.image(image,width=700)
        st.success(f"The image is of the {label} with {p:.2f} % probability.")
    elif option == "Run Example Image 2":
        image = Image.open("demo_2.jpg")
        p, idx = inference(image, model)
        label = idx2label[idx]
        st.image(image,width=700)
        st.success(f"The image is of the {label} with {p:.2f} % probability.")

if __name__ == "__main__":
    main()