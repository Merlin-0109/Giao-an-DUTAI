# Bài tập coding Bài 08: Xây dựng pipeline chuẩn hóa đa luồng

## Chủ đề

Dự đoán giá nhà trên bộ dữ liệu **California Housing** bằng KNN Regression. Bài tập yêu cầu chọn scaler khác nhau cho từng nhóm cột, đặt toàn bộ quá trình trong `Pipeline` và kiểm tra ảnh hưởng của data leakage.

## Mục tiêu

Sau bài tập, người học có thể:

- phân tích nhanh thang đo và độ lệch của từng cột;
- chọn `StandardScaler`, `RobustScaler` hoặc `PowerTransformer` theo đặc điểm dữ liệu;
- dùng `ColumnTransformer` để xử lý nhiều nhóm cột trong cùng một pipeline;
- đánh giá mô hình bằng cross-validation và R²;
- giải thích vì sao phải `fit` tiền xử lý trên train thay vì toàn bộ dữ liệu.

## Dữ liệu

Sử dụng California Housing như trong notebook `Chuan_hoa_du_lieu.ipynb`:

```python
from sklearn.datasets import fetch_california_housing

cal = fetch_california_housing(as_frame=True, data_home="data").frame
X = cal.drop(columns="MedHouseVal")
y = cal["MedHouseVal"]
```

Các nhóm cột gợi ý:

| Nhóm | Cột | Xử lý |
|---|---|---|
| Gần phân phối chuẩn | `HouseAge`, `Latitude`, `Longitude` | `StandardScaler` |
| Có nhiều ngoại lai | `AveRooms`, `AveBedrms`, `AveOccup` | `RobustScaler` |
| Lệch phải mạnh | `MedInc`, `Population` | `PowerTransformer(method="yeo-johnson")` |

## Yêu cầu thực hiện

### Phần 1. Khảo sát dữ liệu

1. In kích thước dữ liệu, kiểu dữ liệu và số giá trị thiếu.
2. Tính `skewness` của từng cột và sắp xếp từ nhỏ đến lớn.
3. Vẽ boxplot hoặc histogram cho ít nhất ba cột: một cột gần chuẩn, một cột có ngoại lai và một cột lệch phải.
4. Viết ngắn gọn lý do vì sao mỗi nhóm cột được ghép với scaler tương ứng.

### Phần 2. Xây dựng ba mô hình so sánh

Dùng `KNeighborsRegressor` và cùng một thiết lập cross-validation cho cả ba mô hình:

1. **Không chuẩn hóa:** đưa dữ liệu gốc vào KNN.
2. **Một scaler cho tất cả:** dùng `StandardScaler` cho toàn bộ cột.
3. **Chuẩn hóa đa luồng:** dùng `ColumnTransformer` theo bảng gợi ý ở trên.

Với mỗi mô hình, ghi lại:

- R² trung bình;
- độ lệch chuẩn R² giữa các fold;
- thời gian chạy;
- nhận xét về sự khác biệt giữa ba cách.

### Phần 3. Kiểm tra quy trình train/test

Chia dữ liệu thành train/test với `test_size=0.2` và `random_state=42`. Thực hiện hai cách:

- Cách đúng: đặt `ColumnTransformer` trong `Pipeline`, sau đó gọi `fit` trên train và đánh giá trên test.
- Cách sai để minh họa: `fit_transform` scaler trên toàn bộ `X` trước khi chia dữ liệu.

Không cần cố tạo ra chênh lệch lớn về điểm số. Điều quan trọng là giải thích vì sao cách sai làm test bị nhìn thấy trong bước học thống kê.

### Phần 4. Hoàn thiện pipeline

Khung code bắt đầu:

```python
import time
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler

cal = fetch_california_housing(as_frame=True, data_home="data").frame
X = cal.drop(columns="MedHouseVal")
y = cal["MedHouseVal"]

cot_standard = ["HouseAge", "Latitude", "Longitude"]
cot_robust = ["AveRooms", "AveBedrms", "AveOccup"]
cot_lech = ["MedInc", "Population"]

tien_xu_ly = ColumnTransformer([
    ("standard", StandardScaler(), cot_standard),
    ("robust", RobustScaler(), cot_robust),
    ("power", PowerTransformer(method="yeo-johnson"), cot_lech),
])

mo_hinh_da_luong = make_pipeline(
    tien_xu_ly,
    KNeighborsRegressor(n_neighbors=5),
)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
diem = cross_val_score(mo_hinh_da_luong, X, y, cv=cv, scoring="r2")
print(f"R² trung bình: {diem.mean():.3f} +/- {diem.std():.3f}")
```

## Sản phẩm cần nộp

1. Một notebook chạy được từ đầu đến cuối.
2. Bảng so sánh ba mô hình.
3. Ít nhất hai biểu đồ phân phối trước/sau biến đổi.
4. Một đoạn kết luận khoảng 250–400 từ, trả lời:
   - Vì sao KNN nhạy với scaling?
   - Vì sao RobustScaler phù hợp với các cột có ngoại lai?
   - Vì sao PowerTransformer khác StandardScaler?
   - Vì sao pipeline là cách an toàn hơn khi cross-validation?

## Tiêu chí đánh giá

| Nội dung | Điểm |
|---|---:|
| Khảo sát và giải thích dữ liệu | 2 |
| Xây dựng đúng ba mô hình | 3 |
| Dùng đúng `ColumnTransformer` và `Pipeline` | 2 |
| Đánh giá, bảng kết quả và biểu đồ | 2 |
| Kết luận về leakage và lựa chọn scaler | 1 |

## Mở rộng

Thử `n_neighbors` bằng các giá trị 3, 5, 11, 21. Báo cáo xem lựa chọn scaler có còn ảnh hưởng khi thay đổi số láng giềng hay không.
