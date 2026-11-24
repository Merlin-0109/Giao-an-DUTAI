# Bài tập coding Bài 10: Lọc đặc trưng trong dữ liệu có nhiễu

## Chủ đề

Xây dựng và đánh giá một quy trình lựa chọn đặc trưng trên bộ dữ liệu Breast Cancer có thêm các cột nhiễu. Bài tập yêu cầu so sánh Filter, Wrapper và Embedded, đồng thời bảo đảm không có rò rỉ dữ liệu trong cross-validation.

## Mục tiêu

Sau bài tập, người học có thể:

- giải thích tác động của lời nguyền số chiều và đặc trưng rác;
- tạo dữ liệu có đặc trưng thật và đặc trưng nhiễu để kiểm chứng phương pháp;
- dùng `SelectKBest`, `RFE` hoặc `RFECV`, `SelectFromModel`;
- đặt bước chọn đặc trưng bên trong `Pipeline`;
- so sánh hiệu năng, thời gian và số lượng đặc trưng được giữ;
- kiểm tra độ ổn định của tập đặc trưng qua nhiều fold.

## Dữ liệu

Sử dụng Breast Cancer có sẵn trong scikit-learn. Dữ liệu gốc có 569 mẫu và 30 đặc trưng. Tạo thêm 80 đặc trưng rác ngẫu nhiên để thu được 100 cột.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

bc = load_breast_cancer(as_frame=True)
X_that = bc.data.copy()
y = bc.target.copy()

rng = np.random.default_rng(0)
X_rac = pd.DataFrame(
    rng.normal(size=(len(X_that), 80)),
    columns=[f"rac_{i:02d}" for i in range(80)],
    index=X_that.index,
)
X = pd.concat([X_that, X_rac], axis=1)
```

## Yêu cầu thực hiện

### Phần 1. Tạo baseline

1. Chia train/test theo `test_size=0.25`, `stratify=y`, `random_state=42`.
2. Huấn luyện Logistic Regression và KNN trên toàn bộ 100 cột.
3. Đặt `StandardScaler` trong pipeline cho hai mô hình.
4. Ghi lại accuracy, ROC-AUC, thời gian train và khoảng cách giữa train score với test score.

Giải thích vì sao KNN có thể bị ảnh hưởng nhiều hơn Logistic Regression khi thêm cột rác: KNN tính khoảng cách trong không gian nhiều chiều, còn Logistic Regression có cơ chế điều chuẩn và trọng số cho từng cột.

### Phần 2. So sánh ba phương pháp

Triển khai ít nhất ba selector:

1. **Filter:** `SelectKBest(f_classif, k=15)`.
2. **Wrapper:** `RFE(LogisticRegression(...), n_features_to_select=15)`.
3. **Embedded:** `SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1), threshold="mean")`.

Mỗi selector phải được đặt sau scaler và bên trong pipeline. Không được gọi `.fit_transform(X, y)` trên toàn bộ dữ liệu trước khi chia train/test.

Khung code gợi ý:

```python
import time
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

selector_filter = SelectKBest(f_classif, k=15)
selector_wrapper = RFE(
    LogisticRegression(max_iter=5000),
    n_features_to_select=15,
)
selector_embedded = SelectFromModel(
    LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=0.1,
        max_iter=5000,
    ),
    threshold="mean",
)

selectors = {
    "Filter - SelectKBest": selector_filter,
    "Wrapper - RFE": selector_wrapper,
    "Embedded - L1": selector_embedded,
}

for ten, selector in selectors.items():
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", selector),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    bat_dau = time.perf_counter()
    pipe.fit(X_train, y_train)
    thoi_gian = time.perf_counter() - bat_dau
    proba = pipe.predict_proba(X_test)[:, 1]
    print(ten)
    print("  accuracy:", accuracy_score(y_test, pipe.predict(X_test)))
    print("  ROC-AUC:", roc_auc_score(y_test, proba))
    print("  thời gian:", thoi_gian)
```

### Phần 3. Đếm đặc trưng thật và đặc trưng rác

Sau khi fit từng pipeline, lấy selector bằng:

```python
selector_da_fit = pipe.named_steps["select"]
mask = selector_da_fit.get_support()
ten_cot_giu = X.columns[mask]
so_cot_rac = sum(cot.startswith("rac_") for cot in ten_cot_giu)
so_cot_that = len(ten_cot_giu) - so_cot_rac
print("Giữ:", len(ten_cot_giu))
print("Đặc trưng thật:", so_cot_that)
print("Đặc trưng rác:", so_cot_rac)
```

Lưu ý: Không kỳ vọng mọi phương pháp loại được chính xác 80 cột rác trong một lần chạy. Câu hỏi quan trọng là phương pháp nào giữ được test ROC-AUC tốt với số cột ít hơn và kết quả có ổn định hay không.

### Phần 4. Kiểm tra data leakage

Tạo một thí nghiệm với 100 mẫu, 5.000 cột ngẫu nhiên và nhãn 0/1 ngẫu nhiên:

1. Cách sai: chọn 20 cột trên toàn bộ dữ liệu rồi mới cross-validation.
2. Cách đúng: đặt `SelectKBest` bên trong `Pipeline` rồi cross-validation.

So sánh hai accuracy và giải thích vì sao cách sai có thể tạo điểm khoảng 0,91 dù dữ liệu không có tín hiệu thật, còn cách đúng chỉ gần mức đoán ngẫu nhiên 0,5.

### Phần 5. Độ ổn định của selector

Dùng `StratifiedKFold` với 5 fold. Ở mỗi fold:

- fit selector trên phần train;
- lưu tên các cột được chọn;
- đếm số lần mỗi cột xuất hiện trong các tập được chọn.

Báo cáo 10 cột có tần suất được chọn cao nhất. So sánh độ ổn định giữa Filter và Embedded.

## Sản phẩm cần nộp

1. Notebook chạy được.
2. Bảng so sánh baseline, Filter, Wrapper và Embedded.
3. Số lượng đặc trưng thật/rác được giữ ở mỗi phương pháp.
4. Thí nghiệm leakage có hai cách làm và giải thích.
5. Kết luận 300–500 từ về lựa chọn phương pháp phù hợp cho dữ liệu nhiều nhiễu.

## Tiêu chí đánh giá

| Nội dung | Điểm |
|---|---:|
| Tạo đúng dữ liệu 30 cột thật + 80 cột rác | 1 |
| Baseline và đánh giá đúng train/test | 2 |
| Triển khai Filter, Wrapper, Embedded | 3 |
| Đếm cột giữ lại và phân biệt cột thật/rác | 1 |
| Kiểm tra leakage và độ ổn định | 2 |
| Kết luận dựa trên test/cross-validation | 1 |

## Mở rộng

Thử `RFECV` để tự tìm số lượng đặc trưng tối ưu. Sau đó áp dụng cùng quy trình cho một trong hai dữ liệu: TF-IDF của UIT-VSFC hoặc 561 đặc trưng cảm biến UCI HAR.
