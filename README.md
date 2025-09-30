# CCCD Detector

Ứng dụng web trích xuất thông tin từ căn cước công dân (CCCD) gắn chip (VN). Hỗ trợ nhận diện khung thẻ, góc, khuôn mặt và OCR các trường thông tin chính.

## Tính năng
- Phát hiện và căn chỉnh thẻ CCCD (YOLOv5)
- Trích xuất văn bản (OCR)
- Giao diện web tải ảnh và xem kết quả

## Yêu cầu
- Python 3.8+
- pip/venv

## Cài đặt
```bash
python -m venv .venv
. .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

Docker (tùy chọn):
```bash
docker build -t cccd-detector .
```

## Chạy ứng dụng
```bash
python run.py
# hoặc Docker
docker run -p 8080:8080 cccd-detector
```

Ứng dụng mặc định chạy cổng 8080.

## Cấu trúc thư mục
```
cccd-detector/
  sources/
    Controllers/   # route + logic
    Models/        # model/data layer
    Views/         # templates
    static/        # css/js/assets/results
    Database/      # db, uploads, weights (ignored)
  yolov5/          # YOLOv5 code (vendor)
  run.py           # entry point
```

## Lưu ý
- Không đẩy file trọng lượng lớn (weights: *.pt, *.pth) lên Git. Repo đã cấu hình `.gitignore` để bỏ qua. Nếu cần theo dõi, hãy dùng Git LFS.
- Thư mục `yolov5/` được đưa thẳng mã nguồn vào dự án để tiện dùng, không giữ liên kết Git cũ.

## Giấy phép
Mã nguồn trong thư mục này thuộc dự án nội bộ. Vui lòng liên hệ chủ kho mã để biết điều khoản sử dụng.
