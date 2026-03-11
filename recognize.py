import cv2 as cv
import numpy as np
import os
import smtplib
import threading

# --- 1. CẤU HÌNH ---
email_nhan = input("Nhap email cua ban de nhan thong bao: ")
EMAIL_GUI = "huynhthanhdat1602@gmail.com" 
# Mã 16 ký tự bạn đã tạo thành công
MAT_KHAU_APP = "pimf sxea sqmj feoa" 

# Biến chốt chặn: Chỉ cho phép gửi 1 lần duy nhất trong suốt quá trình chạy
da_gui_xong = False

def gui_mail_mot_lan(ten):
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(EMAIL_GUI, MAT_KHAU_APP)
        chu_de = "Subject: Mo khoa thanh cong\n\n"
        noi_dung = f"He thong xac nhan: {ten} da mo khoa thanh cong!"
        server.sendmail(EMAIL_GUI, email_nhan, (chu_de + noi_dung).encode('utf-8'))
        server.quit()
        print(f">>> DA GUI EMAIL THANH CONG CHO {ten}.")
    except Exception as e:
        print(f"Loi gui mail: {e}")

# --- 2. NAP DU LIEU ---
# Đảm bảo các file này đã được tạo từ bước train
model_file = "face_recognizer_model.yml"
label_file = "label_dict.npy"

recog_tool = cv.face.LBPHFaceRecognizer_create()
recog_tool.read(model_file)
label_dict = np.load(label_file, allow_pickle=True).item()
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
        
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    dgray = cv.GaussianBlur(gray, (5, 5), 0)
    faces = face_cascade.detectMultiScale(dgray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = dgray[y:y+h, x:x+w]
        label_id, confidence = recog_tool.predict(face_img)
        
        # Ngưỡng nhận diện (càng thấp càng chính xác)
        if confidence < 85: 
            name = label_dict.get(label_id, "Unknown")
            color = (0, 255, 0)
            
            # KIỂM TRA: Nếu chưa gửi lần nào thì mới gửi
            if not da_gui_xong:
                da_gui_xong = True # Khóa vĩnh viễn cho đến khi tắt app
                threading.Thread(target=gui_mail_mot_lan, args=(name,)).start()
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv.putText(frame, f"{name} ({int(confidence)})", (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv.imshow("Nhan dien - Gui 1 lan duy nhat", frame)
    if cv.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv.destroyAllWindows()