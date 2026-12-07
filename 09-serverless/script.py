import onnxruntime as ort
from io import BytesIO
from urllib import request

import numpy as np
from PIL import Image

onnx_model_path = "hair_classifier_v1.onnx"
session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])

inputs = session.get_inputs()
outputs = session.get_outputs()

input_name = inputs[0].name
output_name = outputs[0].name

print(output_name)

def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]

def download_local_img(url):
    return Image.open(url).convert("RGB")

SAMPLE_URL = "./sample.jpeg"
img = download_local_img(SAMPLE_URL)
prepared_img = prepare_image(img)
print( round( float(prepared_img[0,0,0,0]), 3 ) )

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)

output = session.run(
    ["output"],
    {"input": prepare_image(download_local_img(SAMPLE_URL))},
)[0]

print(round(output[0][0], 3))
