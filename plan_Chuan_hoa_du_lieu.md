# 📋 Giáo Án & Sườn Bài Chi Tiết — Bài 08: Chuẩn hóa Dữ liệu — Normalization & Scaling

- **Người phụ trách:** Lộc
- **Thời lượng dự kiến:** 3 giờ (Lý thuyết: 35% - Thực hành: 65%)
- **Mục tiêu:** Học viên hiểu rõ bản chất đại số tuyến tính và hình học của việc co giãn dữ liệu; phân biệt rõ khi nào cần và không cần Scaling; thành thạo MinMaxScaler, StandardScaler, RobustScaler và các phép biến đổi phân phối (Power transforms); nắm vững kỷ luật fit/transform.

---

## 1. Tại sao Phải Co giãn và Chuẩn hóa Dữ liệu (Feature Scaling)?
### 1.1. Vấn đề Chênh lệch Thang đo giữa các Đặc trưng
- Trong dữ liệu thực tế, các biến có đơn vị và thang đo hoàn toàn khác biệt:
  - Mức lương: $5,000,000 - 100,000,000$ (Thang đo hàng triệu).
  - Tuổi tác: $18 - 70$ (Thang đo hàng chục).
  - Số lượng thẻ tín dụng sở hữu: $1 - 5$ (Thang đo đơn vị).
- Nếu đưa trực tiếp vào mô hình, đặc trưng có độ lớn số học khổng lồ (Lương) sẽ hoàn toàn lấn át và triệt tiêu tiếng nói của đặc trưng có độ lớn nhỏ (Tuổi), dù tầm quan trọng của chúng đối với bài toán có thể là ngang nhau.

### 1.2. Tác động của Scaling lên Thuật toán Tính Khoảng cách (Distance-based)
- Các thuật toán dùng khoảng cách Euclidean: $d(p, q) = \sqrt{\sum (p_i - q_i)^2}$.
  - KNN (K-Nearest Neighbors): Điểm láng giềng gần nhất sẽ bị quyết định 100% bởi biến có giá trị lớn nhất.
  - SVM (Support Vector Machine): Siêu phẳng phân tách bị kéo lệch theo trục có độ phân tán lớn.
  - K-Means Clustering: Các cụm hình thành sẽ chỉ dựa trên đặc trưng có thang đo lớn.
  - PCA (Principal Component Analysis): Trục có phương sai số học lớn nhất sẽ chiếm trọn các thành phần chính đầu tiên.

### 1.3. Tác động của Scaling lên Thuật toán Tối ưu Gradient Descent
- Khi các biến có thang đo lệch nhau, hàm mất mát (Loss Surface) có hình dạng một thung lũng elip cực kỳ hẹp và dẹt.
  - Vector Gradient sẽ dao động zic-zac dữ dội qua lại giữa hai vách thung lũng.
  - Tốc độ hội tụ cực kỳ chậm chạp, đòi hỏi Learning Rate rất nhỏ để không bị phân kỳ.
- Sau khi được chuẩn hóa, Loss Surface trở thành hình lòng chảo tròn đối xứng (Spherical):
  - Gradient trỏ thẳng trực tiếp về điểm cực tiểu toàn cục.
  - Tốc độ hội tụ nhanh gấp hàng chục đến hàng trăm lần.

### 1.4. Nhóm Mô hình Bất biến với Co giãn Dữ liệu (Scale-invariant)
- Các mô hình dựa trên Cây Quyết định (Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost):
  - Bản chất thuật toán cây chỉ thực hiện các phép so sánh ngưỡng: *"Nếu Tuổi > 30 thì rẽ nhánh trái"*.
  - Dù bạn nhân biến đó với 1000 hay lấy log, thứ tự tương đối giữa các giá trị vẫn không hề thay đổi.
  - **Kết luận:** Mô hình cây KHÔNG CẦN và không bị ảnh hưởng bởi Feature Scaling!

---

## 2. Các Kỹ thuật Scaling Phổ biến
### 2.1. Min-Max Normalization (`MinMaxScaler`)
- **Công thức Toán học:**
  $$X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}$$
- **Đặc điểm:**
  - Co giãn toàn bộ dữ liệu về khoảng cố định $[0, 1]$ (hoặc $[-1, 1]$ nếu cần).
  - Giữ nguyên hình dạng phân phối gốc của dữ liệu.
- **Nhược điểm chí mạng:**
  - Cực kỳ nhạy cảm với Điểm Ngoại lai (Outliers)!
  - Nếu có một giá trị $X_{max}$ ngoại lai cực lớn, toàn bộ các điểm dữ liệu bình thường còn lại sẽ bị nén nghẹt lại trong một khoảng hẹp sát số 0 ($0.001 - 0.05$).

### 2.2. Chuẩn hóa Z-Score / Standardization (`StandardScaler`)
- **Công thức Toán học:**
  $$Z = \frac{X - \mu}{\sigma}$$
  Trong đó $\mu$ là giá trị trung bình (Mean), $\sigma$ là độ lệch chuẩn (Standard Deviation).
- **Đặc điểm:**
  - Biến đổi dữ liệu về phân phối có trung bình $\mu = 0$ và độ lệch chuẩn $\sigma = 1$.
  - Miền giá trị không bị giới hạn cứng trong $[0, 1]$ (thường dao động trong khoảng $[-3, 3]$).
  - Ít bị ảnh hưởng bởi Outlier hơn MinMaxScaler, nhưng Mean và Std vẫn bị Outlier kéo lệch.
  - Rất phù hợp cho các mô hình giả định dữ liệu xấp xỉ phân phối chuẩn (Linear/Logistic Regression, Neural Networks, PCA).

### 2.3. Co giãn Mạnh mẽ Kháng Ngoại lai (`RobustScaler`)
- **Công thức Toán học:**
  $$X_{scaled} = \frac{X - Median}{IQR} = \frac{X - Q2}{Q3 - Q1}$$
- **Đặc điểm:**
  - Sử dụng Trung vị (Median - đại lượng trung tâm kháng ngoại lai) và Khoảng tứ phân vị (IQR - độ phân tán kháng ngoại lai).
  - Điểm ngoại lai không thể làm biến dạng thước đo tỉ lệ của RobustScaler.
  - Là lựa chọn số 1 khi dữ liệu chứa nhiều Outlier mà ta không muốn hoặc không được phép xóa bỏ chúng.

---

## 3. Biến đổi Hình thái Phân phối (Power Transformations)
### 3.1. Hiện tượng Phân phối Lệch (Skewed Distributions)
- Nhiều biến trong thực tế (Thu nhập, Giá bất động sản, Doanh số bán hàng, Lượt xem video) có phân phối lệch phải nặng (Right-skewed / Long-tail).
- Các mô hình tuyến tính hoạt động kém hiệu quả khi phân phối bị lệch nặng.

### 3.2. Biến đổi Logarit (Log Transform)
- Công thức: $y = \log(x)$ hoặc an toàn hơn là $\log(1 + x)$ (`np.log1p`) để xử lý giá trị $x = 0$.
- Kéo dải đuôi dài bên phải co lại, giúp dữ liệu có hình chuông đối xứng hơn.

### 3.3. Biến đổi Tham số Nâng cao
- **Box-Cox Transform:** Tìm tham số tối ưu $\lambda$ để nắn dữ liệu về phân phối chuẩn gần nhất (Yêu cầu nghiêm ngặt: Dữ liệu phải hoàn toàn dương $x > 0$).
- **Yeo-Johnson Transform:** Bản nâng cấp hiện đại của Box-Cox, hoạt động tốt trên cả dữ liệu có số âm và số 0 (`PowerTransformer(method='yeo-johnson')`).

---

## 4. Kỷ luật Triển khai Sống còn (The Golden Rules)
### 4.1. Quy tắc Cách ly Tập Train - Test
- **ĐÚNG:**
  ```python
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train) # Học mu và sigma từ Train
  X_test_scaled  = scaler.transform(X_test)      # DÙNG LẠI mu và sigma của Train cho Test
  ```
- **SAI LẦM CHẾT NGƯỜI:**
  - `scaler.fit_transform(X_test)` $\rightarrow$ Vi phạm nguyên tắc khách quan, áp đặt thống kê của Test.
  - `scaler.fit_transform(X)` trước khi split $\rightarrow$ Data Leakage nghiêm trọng!

### 4.2. Có nên Scale Cột nhị phân One-Hot (0/1) không?
- Thông thường KHÔNG scale các cột nhị phân sau khi One-Hot Encoding vì bản chất chúng đã nằm trong khoảng $[0, 1]$.
- Ngoại lệ: Khi chạy PCA, tất cả các cột bắt buộc phải được đưa về cùng một thang đo phương sai.

---

## 5. Thực hành Hands-on & Trực quan hóa So sánh
### 5.1. So sánh Trực quan 4 Bộ Scaler trên Cùng 1 Phân phối Dữ liệu
- Tạo dữ liệu giả lập có phân phối chuẩn bị ô nhiễm bởi 5% điểm Outlier cực lớn.
- Cho dữ liệu lần lượt đi qua: `MinMaxScaler`, `StandardScaler`, `RobustScaler`, `PowerTransformer`.
- Vẽ 4 biểu đồ KDE/Boxplot cạnh nhau để học viên trực quan hóa sự khác biệt rõ rệt.

### 5.2. Đo lường Hiệu năng Thuật toán
- Huấn luyện mô hình KNN trên tập dữ liệu chưa scale $\rightarrow$ Đánh giá độ chính xác.
- Huấn luyện mô hình KNN trên tập dữ liệu sau khi scale chuẩn $\rightarrow$ Chứng kiến độ chính xác tăng vọt.
- Huấn luyện Linear Regression với Gradient Descent: So sánh số bước lặp hội tụ giữa 2 trường hợp.

---

## 6. Tổng kết & Bài tập
### 6.1. Bảng Tra cứu Nhanh Bộ Scaler Cần Dùng
| Tình huống Dữ liệu | Bộ Scaler Khuyên dùng |
| :--- | :--- |
| Dữ liệu có giới hạn cận cứng (Hình ảnh 0-255, Tỉ lệ) | `MinMaxScaler` |
| Dữ liệu xấp xỉ phân phối chuẩn, ít Outlier | `StandardScaler` |
| Dữ liệu chứa nhiều Outlier không thể xóa | `RobustScaler` |
| Dữ liệu bị lệch phải nặng (Long-tail) | `Log Transform` hoặc `PowerTransformer` |
| Mô hình là Random Forest / XGBoost | **Không cần Scale** |

### 6.2. Đề Bài tập Về Nhà
- Viết script thực hiện chuẩn hóa đa luồng trên dataset phức tạp:
  - Cột có phân phối chuẩn $\rightarrow$ Dùng `StandardScaler`.
  - Cột có nhiều outlier $\rightarrow$ Dùng `RobustScaler`.
  - Cột bị lệch nặng $\rightarrow$ Dùng `PowerTransformer`.
  - Đóng gói toàn bộ vào `ColumnTransformer` của Scikit-learn.