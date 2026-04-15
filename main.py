import cv2
import os
import numpy as np
import time # Thêm thư viện thời gian để kiểm soát chụp ảnh
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Cấu hình hệ thống
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Tạo thư mục lưu ảnh vi phạm nếu chưa có
if not os.path.exists("vi_pham"):
    os.makedirs("vi_pham")

def main():
    # 2. Nạp các mô hình AI
    face_net = cv2.dnn.readNetFromCaffe("deploy.prototxt", "res10_300x300_ssd_iter_140000.caffemodel")
    mask_model = load_model("mask_detector.h5")

    # Biến kiểm soát việc chụp ảnh
    last_captured_time = 0 
    capture_cooldown = 5 # Giây (Khoảng cách giữa 2 lần chụp để không bị trùng)

    # 3. Mở Webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("[INFO] Hệ thống đang chạy... Nhấn 'q' để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        (h, w) = frame.shape[:2]
        
        # Phát hiện khuôn mặt bằng DNN
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > 0.4:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                # Padding 20 pixel
                padding = 20
                startX, startY = max(0, startX - padding), max(0, startY - padding)
                endX, endY = min(w - 1, endX + padding), min(h - 1, endY + padding)

                face = frame[startY:endY, startX:endX]
                if face.size == 0: continue
                
                # Tiền xử lý cho MobileNetV2
                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face_resized = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_LANCZOS4)
                face_array = img_to_array(face_resized)
                face_input = preprocess_input(face_array)
                face_input = np.expand_dims(face_input, axis=0)

                # Dự đoán xác suất
                (mask, withoutMask) = mask_model.predict(face_input, verbose=0)[0]

                if mask > withoutMask:
                    label = "DA DEO KHAU TRANG"
                    color = (0, 255, 0)
                else:
                    label = "KHOMG DEO KHAU TRANG"
                    color = (0, 0, 255)
                    
                    # --- LOGIC CHỤP ẢNH VI PHẠM ---
                    current_time = time.time()
                    if current_time - last_captured_time > capture_cooldown:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"vi_pham/nguoi_vi_pham_{timestamp}.jpg"
                        
                        # Lưu ảnh toàn cảnh (frame) để làm bằng chứng tốt hơn
                        cv2.imwrite(filename, frame) 
                        print(f"[📷] Đã lưu ảnh vi phạm: {filename}")
                        last_captured_time = current_time
                    # -----------------------------

                accuracy = max(mask, withoutMask) * 100
                text = f"{label} - {accuracy:.1f}%"
                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
                cv2.putText(frame, text, (startX, startY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow("He thong Giam sat", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()