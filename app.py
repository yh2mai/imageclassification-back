from flask import Flask, request, jsonify
import requests
from PIL import Image
from io import BytesIO
import torch
import torch.nn as nn
from torchvision import transforms
from cifar10.main import Net
from flask_cors import CORS


app = Flask(__name__)
CORS(app)

@app.route("/predict")
def predict():
#Load the image from url
    URL=request.args.get('url')
    response = requests.get(URL)

    img = Image.open(BytesIO(response.content))
    img_resize = img.resize((32,32),Image.LANCZOS)
    transform=transforms.ToTensor()
    pytorch_tensor = transform(img_resize).unsqueeze(0)

    #Load the model from submodule
    PATH = './cifar10/cifar_net.pth'

    # Load the state dictionary
    state_dict = torch.load(PATH, weights_only=True)

    # Load the state dictionaryinto the model
    model = Net()
    model.load_state_dict(state_dict)
    model.eval()

    output = model(pytorch_tensor)
    # Convert the result back to text
    pred_index = output.argmax(dim=1).item()
    classes = ('plane', 'car', 'bird', 'cat',
            'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    pred_label = classes[pred_index]
    result = {
        'predict_result' : pred_label
    }
    return jsonify(result)
