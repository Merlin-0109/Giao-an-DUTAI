# Bài tập coding Bài 09: Dự đoán khách hàng rời bỏ bằng Feature Engineering

## Chủ đề

Xây dựng mô hình dự đoán khách hàng Telco Churn. Người học phải bắt đầu từ giả thuyết nghiệp vụ, tạo các đặc trưng mới, so sánh với baseline và kiểm tra xem đặc trưng nào thực sự mang thêm thông tin.

## Mục tiêu

Sau bài tập, người học có thể:

- đọc dữ liệu nghiệp vụ và chuyển câu hỏi kinh doanh thành giả thuyết;
- tạo đặc trưng tỉ lệ, cờ Boolean, đặc trưng tổng hợp và đặc trưng nhóm dịch vụ;
- xử lý `TotalCharges` dạng chuỗi, giá trị trống và phép chia cho 0;
- xây dựng pipeline tiền xử lý cho biến số và biến phân loại;
- đánh giá bài toán mất cân bằng lớp bằng ROC-AUC, F1, precision và recall.

## Dữ liệu

File: `data/telco_churn.csv`. Cột mục tiêu là `Churn` với hai giá trị `Yes` và `No`. Một số cột quan trọng gồm `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`, `InternetService` và các cột dịch vụ.

```python
import pandas as pd

df = pd.read_csv("data/telco_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df["Churn"] = (df["Churn"] == "Yes").astype(int)
```

## Yêu cầu thực hiện

### Phần 1. Đặt giả thuyết nghiệp vụ

Đặt ít nhất năm giả thuyết, trong đó phải có các chủ đề sau:

1. Khách hàng mới có thể dễ rời bỏ hơn khách hàng lâu năm.
2. Khách hàng hợp đồng theo tháng có thể dễ rời bỏ hơn khách hàng hợp đồng dài hạn.
3. Khách hàng dùng nhiều dịch vụ có thể khó rời bỏ hơn.
4. Khách hàng trả phí cao so với số dịch vụ có thể có nguy cơ rời bỏ.
5. Phương thức thanh toán `Electronic check` có thể liên quan đến rời bỏ.

Với mỗi giả thuyết, ghi rõ:

- đặc trưng cần tạo;
- chiều tác động dự kiến;
- biểu đồ hoặc phép tổng hợp dùng để kiểm tra;
- liệu đặc trưng có thể tạo tại thời điểm dự đoán hay không.

### Phần 2. Tạo ít nhất tám đặc trưng mới

Có thể dùng các gợi ý sau, nhưng cần tự giải thích ý nghĩa:

| Đặc trưng | Gợi ý cách tạo |
|---|---|
| `is_new_customer` | `tenure <= 6` |
| `is_month_to_month` | `Contract == "Month-to-month"` |
| `is_electronic_check` | `PaymentMethod == "Electronic check"` |
| `total_services` | Đếm số dịch vụ có giá trị `Yes` |
| `has_online_security` | `OnlineSecurity == "Yes"` |
| `has_partner_or_dependents` | `Partner == "Yes"` hoặc `Dependents == "Yes"` |
| `monthly_charge_per_service` | `MonthlyCharges / total_services` với xử lý mẫu số 0 |
| `total_charge_per_month` | `TotalCharges / max(tenure, 1)` |
| `has_streaming` | Có `StreamingTV` hoặc `StreamingMovies` |

Không bắt buộc dùng tất cả, nhưng phải tạo tối thiểu tám đặc trưng và tránh tạo các biến dùng thông tin sau thời điểm dự đoán.

### Phần 3. Xây dựng baseline

Baseline sử dụng bốn cột số:

```python
cot_baseline = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
```

Huấn luyện Logistic Regression với `StandardScaler`, đánh giá bằng cross-validation 5-fold và ghi lại ROC-AUC. Đây là mốc để xem Feature Engineering có cải thiện mô hình hay không.

### Phần 4. Xây dựng mô hình có đặc trưng mới

Khung code gợi ý:

```python
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def tao_dac_trung_telco(df):
    out = df.copy()
    out["is_new_customer"] = (out["tenure"] <= 6).astype(int)
    out["is_month_to_month"] = (out["Contract"] == "Month-to-month").astype(int)
    out["is_electronic_check"] = (out["PaymentMethod"] == "Electronic check").astype(int)

    cot_dich_vu = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    out["total_services"] = (out[cot_dich_vu] == "Yes").sum(axis=1)
    out["has_streaming"] = (
        (out["StreamingTV"] == "Yes") |
        (out["StreamingMovies"] == "Yes")
    ).astype(int)
    out["has_partner_or_dependents"] = (
        (out["Partner"] == "Yes") |
        (out["Dependents"] == "Yes")
    ).astype(int)
    out["monthly_charge_per_service"] = (
        out["MonthlyCharges"] / out["total_services"].replace(0, np.nan)
    ).fillna(0)
    out["total_charge_per_month"] = (
        out["TotalCharges"] / out["tenure"].clip(lower=1)
    )
    return out

df_fe = tao_dac_trung_telco(df)
y = df_fe.pop("Churn")
df_fe = df_fe.drop(columns=["customerID"], errors="ignore")

cot_so = df_fe.select_dtypes(include="number").columns.tolist()
cot_cat = df_fe.select_dtypes(exclude="number").columns.tolist()
tien_xu_ly = ColumnTransformer([
    ("so", StandardScaler(), cot_so),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cot_cat),
])
mo_hinh = make_pipeline(
    tien_xu_ly,
    LogisticRegression(max_iter=5000, class_weight="balanced"),
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
roc_auc = cross_val_score(mo_hinh, df_fe, y, cv=cv, scoring="roc_auc")
print(f"ROC-AUC: {roc_auc.mean():.3f} +/- {roc_auc.std():.3f}")
```

### Phần 5. Đánh giá và giải thích

So sánh baseline với mô hình có đặc trưng mới bằng cùng các fold:

- ROC-AUC;
- F1 của lớp `Churn = 1`;
- recall của lớp rời bỏ;
- confusion matrix trên tập test;
- số lượng đặc trưng gốc và đặc trưng mới.

Vẽ ít nhất ba biểu đồ:

1. Tỉ lệ rời bỏ theo nhóm `tenure`.
2. Tỉ lệ rời bỏ theo `Contract` hoặc `PaymentMethod`.
3. Phân phối `MonthlyCharges` hoặc `monthly_charge_per_service` theo nhãn Churn.

## Sản phẩm cần nộp

1. Notebook chạy được.
2. Bảng năm giả thuyết, đặc trưng và kết quả kiểm chứng.
3. Bảng baseline so với mô hình Feature Engineering.
4. Phần kết luận 300–500 từ: đặc trưng nào cải thiện rõ nhất, đặc trưng nào không giúp thêm và vì sao không nên chỉ dùng accuracy.

## Tiêu chí đánh giá

| Nội dung | Điểm |
|---|---:|
| Giả thuyết nghiệp vụ và kiểm tra dữ liệu | 2 |
| Tạo đúng tối thiểu 8 đặc trưng | 3 |
| Pipeline số + phân loại và xử lý dữ liệu sạch | 2 |
| So sánh bằng ROC-AUC, F1, recall và biểu đồ | 2 |
| Giải thích kết quả, tránh leakage | 1 |

## Mở rộng

Thử một mô hình cây như Random Forest để so sánh với Logistic Regression. Kiểm tra xem những đặc trưng có ích cho mô hình tuyến tính có còn đứng đầu khi dùng mô hình cây hay không.
