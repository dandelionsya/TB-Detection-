# ==============================
# 1. IMPORT LIBRARIES
# ==============================
from flask import Flask, render_template, request
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing import image

# ==============================
# 2. INIT APP
# ==============================
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==============================
# 3. LOAD MODEL
# ==============================
model = load_model("xray_resnet50.h5")

# ==============================
# 4. GRAD-CAM SETTINGS
# ==============================
last_conv_layer_name = "conv5_block3_out"

# ==============================
# 5. GRAD-CAM FUNCTION
# ==============================
def get_gradcam(img_array, model):

    grad_model = Model(
        inputs=model.input,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        if isinstance(predictions, list):
            predictions = predictions[0]

        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)

    if np.max(heatmap) != 0:
        heatmap = heatmap / np.max(heatmap)

    return heatmap

# ==============================
# 6. HEATMAP OVERLAY
# ==============================
def overlay_heatmap(img, heatmap):

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    return overlay

# ==============================
# 🎯 7. CIRCLE DETECTION (IMPORTANT)
# ==============================
def draw_circle_from_heatmap(img, heatmap):

    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_uint8 = cv2.GaussianBlur(heatmap_uint8, (9, 9), 0)

    _, _, _, max_loc = cv2.minMaxLoc(heatmap_uint8)

    output = img.copy()

    # 🔴 hollow red circle (NO fill)
    cv2.circle(
        output,
        max_loc,
        50,
        (0, 0, 255),   # red (BGR)
        3              # thickness only (IMPORTANT)
    )

    # ⚪ white border for visibility (optional but recommended)
    cv2.circle(
        output,
        max_loc,
        50,
        (255, 255, 255),
        1
    )

    # label
    cv2.putText(
        output,
        "TB Suspicion",
        (max_loc[0] + 10, max_loc[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    return output

# ==============================
# 8. HOME PAGE
# ==============================
@app.route('/')
def home():
    return render_template("index.html")

# ==============================
# 9. PREDICT ROUTE
# ==============================
@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # ==============================
    # IMAGE PREPROCESS
    # ==============================
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)

    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # ==============================
    # PREDICTION
    # ==============================
    pred = model.predict(img_array)[0][0]

    if pred > 0.5:
        result = "TB Positive"
        confidence = pred
    else:
        result = "Normal"
        confidence = 1 - pred

    # ==============================
    # GRAD-CAM
    # ==============================
    heatmap = get_gradcam(img_array, model)

    img_cv = cv2.imread(filepath)

    cam_img = overlay_heatmap(img_cv, heatmap)
    cam_path = os.path.join(UPLOAD_FOLDER, "cam_" + file.filename)
    cv2.imwrite(cam_path, cam_img)

    # ==============================
    # 🎯 CIRCLE DETECTION
    # ==============================
    circle_img = draw_circle_from_heatmap(img_cv, heatmap)

    circle_path = os.path.join(UPLOAD_FOLDER, "circle_" + file.filename)
    cv2.imwrite(circle_path, circle_img)

    # ==============================
    # 🎯 CIRCLE DETECTION (ONLY IF TB POSITIVE)
    # ==============================

    if result == "TB Positive":
        circle_img = draw_circle_from_heatmap(img_cv, heatmap)
        circle_path = os.path.join(UPLOAD_FOLDER, "circle_" + file.filename)
        cv2.imwrite(circle_path, circle_img)
    else:
        # No circle for normal case → just use original image
        circle_path = filepath

    # ==============================
    # RETURN RESULT
    # ==============================
    return render_template(
        "index.html",
        result=result,
        confidence=round(confidence * 100, 2),
        image=filepath,
        cam_image=cam_path,
        circle_image=circle_path
    )

# ==============================
# 10. RUN APP
# ==============================
if __name__ == "__main__":
    app.run(debug=True)