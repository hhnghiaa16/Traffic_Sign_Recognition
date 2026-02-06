#NghiaDH-B22DCCN601

import os
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import io

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Tạo thư mục uploads nếu chưa có
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Đường dẫn đến model (thử cả hai file có thể có)
MODEL_PATH_FINAL = Path(__file__).parent / "traffic_sign_model_final.h5"
MODEL_PATH_BEST = Path(__file__).parent / "best_traffic_sign_model.h5"

# Chọn model nào có sẵn
if MODEL_PATH_FINAL.exists():
    MODEL_PATH = MODEL_PATH_FINAL
elif MODEL_PATH_BEST.exists():
    MODEL_PATH = MODEL_PATH_BEST
else:
    MODEL_PATH = None

# Dictionary mapping Class ID (0-42) sang tên biển báo
TRAFFIC_SIGN_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of speed + passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}

# Load model khi khởi động app
print("Đang tải model...")
model = None
if MODEL_PATH and MODEL_PATH.exists():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"✓ Đã tải model thành công từ: {MODEL_PATH}")
    except Exception as e:
        print(f"✗ Lỗi khi tải model: {e}")
        model = None
else:
    print(f"✗ Không tìm thấy model tại: {MODEL_PATH_FINAL} hoặc {MODEL_PATH_BEST}")
    print("  Vui lòng đảm bảo model đã được train và lưu.")


def allowed_file(filename):
    """Kiểm tra file có đúng định dạng không"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def preprocess_image(image):
    """
    Tiền xử lý ảnh: resize về 30x30 và normalize về [0, 1]
    """
    # Resize về 30x30
    image = image.resize((30, 30), Image.Resampling.LANCZOS)
    # Chuyển sang numpy array
    img_array = np.array(image, dtype=np.float32)
    # Normalize về [0, 1]
    if img_array.max() > 1.0:
        img_array = img_array / 255.0
    # Thêm batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


@app.route('/')
def index():
    """Trang chủ với form upload ảnh"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Xử lý upload ảnh"""
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file được upload'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'Không có file được chọn'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Đọc và xử lý ảnh
        try:
            image = Image.open(filepath)
            # Chuyển sang RGB nếu cần
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Lưu ảnh đã xử lý
            image.save(filepath)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'message': 'Upload thành công!'
            })
        except Exception as e:
            return jsonify({'error': f'Lỗi khi xử lý ảnh: {str(e)}'}), 500
    else:
        return jsonify({'error': 'Định dạng file không hợp lệ. Chỉ chấp nhận PNG, JPG, JPEG'}), 400


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Phục vụ file ảnh đã upload"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/predict', methods=['POST'])
def predict():
    """Dự đoán biển báo từ ảnh"""
    if model is None:
        return jsonify({'error': 'Model chưa được tải. Vui lòng kiểm tra lại.'}), 500
    
    data = request.get_json()
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'Không có tên file'}), 400
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    if not os.path.exists(filepath):
        return jsonify({'error': 'File không tồn tại'}), 404
    
    try:
        # Đọc ảnh
        image = Image.open(filepath)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Tiền xử lý
        img_array = preprocess_image(image)
        
        # Dự đoán
        predictions = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        # Lấy tên biển báo
        sign_name = TRAFFIC_SIGN_NAMES.get(predicted_class, f"Unknown (Class {predicted_class})")
        
        # Top 3 predictions
        top3_indices = np.argsort(predictions[0])[-3:][::-1]
        top3_predictions = [
            {
                'class_id': int(idx),
                'name': TRAFFIC_SIGN_NAMES.get(idx, f"Unknown (Class {idx})"),
                'confidence': float(predictions[0][idx])
            }
            for idx in top3_indices
        ]
        
        return jsonify({
            'success': True,
            'predicted_class': int(predicted_class),
            'sign_name': sign_name,
            'confidence': confidence,
            'top3': top3_predictions
        })
    
    except Exception as e:
        return jsonify({'error': f'Lỗi khi dự đoán: {str(e)}'}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Ứng dụng Flask đã sẵn sàng!")
    print("="*60)
    print(f"Model path: {MODEL_PATH}")
    print(f"Model loaded: {model is not None}")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)

