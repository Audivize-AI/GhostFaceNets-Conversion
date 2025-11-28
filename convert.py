import coremltools as ct
import numpy as np
from GhostFaceNets import buildin_models, convert_to_mixed_float16
from tensorflow.keras.models import load_model

model = load_model("GhostFaceNet.h5")

coreml_model = ct.convert(
    model,
    inputs=[ct.ImageType(name="input",
                         shape=(1, 112, 112, 3),
                         color_layout=ct.colorlayout.BGR,
                         scale=1 / 128.0,
                         bias=[-127.5 / 128.0] * 3)],
    outputs=[ct.TensorType(name="embedding", dtype=np.float32)],
    convert_to="mlprogram",
)
coreml_model.author = "Alansari, Mohamad and Hay, Oussama Abdul and Javed, Sajid and Shoufan, Abdulhadi and Zweiri, Yahya and Werghi, Naoufel"
coreml_model.license = "Apache-2.0"
coreml_model.short_description = "GhostFaceNet is a lightweight face recognition model based on GhostNet architecture."
coreml_model.save("GhostFaceNet.mlpackage")