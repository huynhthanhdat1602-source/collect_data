import os
import cv2 as cv

user_name = input("Enter your name: ")
# 1. Sửa save_path thành chuỗi (String) đơn giản
save_path = f"data_{user_name}"

if os.path.exists(save_path):
    print(f"Thư mục {save_path} đã tồn tại. Vui lòng chọn tên khác.")
    exit()
else:
    os.makedirs(save_path)

cap = cv.VideoCapture(0)
face_reg = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')

dem = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    bw = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    dbw = cv.GaussianBlur(bw, (5, 5), 0)
    faces = face_reg.detectMultiScale(dbw, 1.3, 5)

    for (x, y, w, h) in faces:
        cv.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # Cắt vùng khuôn mặt
        face_img = dbw[y:y + h, x:x + w]
        
        # 2. Lưu ảnh vào thư mục chính xác
        img_name = f"{save_path}/{dem}.jpg"
        cv.imwrite(img_name, face_img)
        dem += 1
        
        # Hiển thị số lượng ảnh đã thu thập lên màn hình cho dễ theo dõi
        cv.putText(frame, f"Count: {dem}", (50, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv.imshow('Collecting Data', frame)
    
    # Bấm 'q' để dừng hoặc dừng khi đủ 100 ảnh
    if cv.waitKey(1) & 0xFF == ord('q') or dem >= 100:
        break

cap.release()
cv.destroyAllWindows()
print(f"Hoàn tất! Đã lưu {dem} ảnh vào thư mục {save_path}")