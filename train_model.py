import cv2 as cv
import numpy as np
import os

# 1. Sửa data_path thành thư mục hiện tại để tìm các folder data_...
data_path = "." 

# Khởi tạo công cụ nhận diện
try:
    reg_tool = cv.face.LBPHFaceRecognizer_create()
except AttributeError:
    print("Lỗi: Bạn cần cài đặt 'pip install opencv-contrib-python' để dùng tính năng này.")
    exit()

faces = []
labels = []
label_dict = {}
current_label = 0

# Duyệt qua các mục trong thư mục hiện tại
for user in os.listdir(data_path):
    user_path = os.path.join(data_path, user)
    
    # 2. CHỈ ĐỌC các thư mục bắt đầu bằng "data_"
    if os.path.isdir(user_path) and user.startswith("data_"):
        print(f"Đang xử lý dữ liệu cho: {user}")
        label_dict[current_label] = user
        
        for img in os.listdir(user_path):
            if img.endswith(('.jpg', '.jpeg', '.png')): # Đảm bảo chỉ đọc file ảnh
                img_path = os.path.join(user_path, img)
                face_img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
                
                if face_img is not None:
                    faces.append(face_img)
                    labels.append(current_label)
        
        current_label += 1

# Kiểm tra xem có dữ liệu nào được quét không
if len(faces) == 0:
    print("Không tìm thấy dữ liệu ảnh nào trong các thư mục data_! Hãy kiểm tra lại.")
    exit()

print(f"Tổng số ảnh tìm thấy: {len(faces)}")
print(f"Cấu trúc ảnh đầu tiên: {faces[0].shape}")

# Huấn luyện Model
reg_tool.train(faces, np.array(labels))
reg_tool.write("face_recognizer_model.yml")

# Lưu Model
reg_tool.write("face_recognizer_model.yml") # Dùng .write() hoặc .save() đều được
np.save("label_dict.npy", label_dict)

print("---")
print("Model đã được huấn luyện và lưu thành công vào file 'face_recognizer_model.yml'.")
print(f"Danh sách nhãn: {label_dict}")