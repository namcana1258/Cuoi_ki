import os
# Tắt các cảnh báo không cần thiết của TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

def main():
    # 1. CÀI ĐẶT THÔNG SỐ (Hyperparameters)
    INIT_LR = 1e-4        # Tốc độ học (Learning Rate) ban đầu
    EPOCHS = 20           # Số vòng lặp huấn luyện (Đọc đi đọc lại bộ ảnh 20 lần)
    BS = 32               # Số lượng ảnh đưa vào AI mỗi lần (Batch Size)
    DIRECTORY = "dataset" # Tên thư mục chứa ảnh

    print("[INFO] Đang nạp dữ liệu hình ảnh...")

    # 2. XỬ LÝ ẢNH (Data Augmentation)
    # Tự động tạo ra các biến thể của ảnh (xoay, zoom, lật) để AI học thông minh hơn, chống học vẹt
    train_datagen = ImageDataGenerator(
        rescale=1./255,          # Chuẩn hóa giá trị điểm ảnh về khoảng [0, 1]
        rotation_range=20,       # Xoay ảnh tối đa 20 độ
        zoom_range=0.15,         # Phóng to/thu nhỏ 15%
        width_shift_range=0.2,   # Dịch chuyển ngang
        height_shift_range=0.2,  # Dịch chuyển dọc
        shear_range=0.15,        # Làm méo ảnh
        horizontal_flip=True,    # Lật ảnh ngang (vì mặt người lật ngang vẫn là mặt)
        validation_split=0.2     # Trích ra 20% dữ liệu để "Thi thử" (Đánh giá độ chính xác)
    )

    print("[INFO] Đang phân loại thư mục...")
    # Nạp tập dữ liệu để HỌC (80%)
    train_generator = train_datagen.flow_from_directory(
        DIRECTORY,
        target_size=(224, 224),  # Ép tất cả ảnh về chung kích thước 224x224
        batch_size=BS,
        class_mode="categorical",
        subset='training'
    )

    # Nạp tập dữ liệu để THI THỬ (20%)
    val_generator = train_datagen.flow_from_directory(
        DIRECTORY,
        target_size=(224, 224),
        batch_size=BS,
        class_mode="categorical",
        subset='validation'
    )

    print("[INFO] Đang xây dựng mạng nơ-ron (MobileNetV2)...")

    # 3. XÂY DỰNG MÔ HÌNH (Transfer Learning)
    # Lấy "bộ não" MobileNetV2 của Google (nhưng cắt bỏ phần đuôi cũ)
    baseModel = MobileNetV2(weights="imagenet", include_top=False,
                            input_tensor=Input(shape=(224, 224, 3)))

    # Tạo ra một phần đuôi mới chuyên dùng để phân loại 2 lớp: Khẩu trang / Không khẩu trang
    headModel = baseModel.output
    headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
    headModel = Flatten(name="flatten")(headModel)
    headModel = Dense(128, activation="relu")(headModel)
    headModel = Dropout(0.5)(headModel) # Cắt ngẫu nhiên 50% nơ-ron để chống Overfitting
    headModel = Dense(2, activation="softmax")(headModel) # 2 lớp đầu ra

    # Ghép Đầu và Đuôi lại thành mô hình hoàn chỉnh
    model = Model(inputs=baseModel.input, outputs=headModel)

    # Khóa (Freeze) toàn bộ các lớp của Google lại, chỉ dạy cho phần "Đuôi" mới tạo
    for layer in baseModel.layers:
        layer.trainable = False

    # 4. BẮT ĐẦU HUẤN LUYỆN
    print("[INFO] Đang biên dịch mô hình...")
    opt = Adam(learning_rate=INIT_LR) # Không dùng decay trong Keras mới
    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])

    print("[INFO] Bắt đầu quá trình Training (Hãy kiên nhẫn nhé!)...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BS,
        validation_data=val_generator,
        validation_steps=val_generator.samples // BS,
        epochs=EPOCHS
    )

    # 5. LƯU THÀNH QUẢ
    print("[INFO] Đang lưu mô hình ra file 'mask_detector.h5'...")
    model.save("mask_detector.h5") # Keras 3 sẽ tự hiểu định dạng qua đuôi file .h5
    print("[INFO] HOÀN TẤT CÔNG VIỆC! BẠN ĐÃ CÓ FILE MÔ HÌNH CỦA RIÊNG MÌNH.")

if __name__ == "__main__":
    main()