# 📋 Giáo Án & Sườn Bài Chi Tiết — Bài 10: Lựa chọn Đặc trưng (Feature Selection)

- **Người phụ trách:** Giảng viên phụ trách Phase 1
- **Thời lượng dự kiến:** 3 giờ (Lý thuyết: 35% - Thực hành: 65%)
- **Mục tiêu:** Học viên hiểu rõ nguy cơ của hiện tượng bùng nổ số chiều; làm chủ 3 trường phái chọn lọc đặc trưng: Filter, Wrapper, và Embedded Methods; xây dựng được Pipeline tự động tinh lọc các đặc trưng cốt lõi giúp mô hình chạy nhanh hơn, đơn giản hơn mà không làm giảm độ chính xác.

---

## 1. Tại sao Phải Lọc bớt Đặc trưng (Feature Selection)?
### 1.1. Lời nguyền Số chiều (The Curse of Dimensionality)
- Khái niệm: Khi số lượng đặc trưng $D$ tăng lên, thể tích không gian đa chiều tăng theo cấp số nhân, khiến dữ liệu trở nên cực kỳ thưa thớt (Sparse).
- Hậu quả:
  - Khái niệm "khoảng cách gần/xa" trong không gian đa chiều bị triệt tiêu (khoảng cách giữa các điểm dữ liệu trở nên gần như bằng nhau).
  - Đòi hỏi số lượng mẫu huấn luyện khổng lồ theo cấp số nhân để lấp đầy không gian.

### 1.2. Mối đe dọa của Các Đặc trưng Nhiễu và Trùng lặp
- **Đặc trưng Nhiễu (Irrelevant Features):** Hoàn toàn không có bất kỳ mối liên hệ nào với biến mục tiêu (ví dụ: Số may mắn của khách hàng không liên quan đến khả năng vỡ nợ). Khiến mô hình học vẹt các tương quan ngẫu nhiên $\rightarrow$ Gây Overfitting.
- **Đặc trưng Trùng lặp (Redundant Features):** Chứa thông tin y hệt nhau (ví dụ: Chiều dài đo bằng Mét và Chiều dài đo bằng Centimet). Làm tăng chi phí tính toán vô ích và gây bẫy đa cộng tuyến.

### 1.3. Lợi ích Toàn diện của Feature Selection
- **Tăng độ chính xác:** Loại bỏ nhiễu giúp mô hình tập trung vào tín hiệu thực.
- **Giảm thời gian huấn luyện và suy luận:** Giúp mô hình phản hồi nhanh trong hệ thống Production thực tế.
- **Tăng khả năng giải thích được (Explainability / Interpretability):** Một mô hình có 15 biến rõ ràng sẽ dễ dàng thuyết phục ban giám đốc và cơ quan quản lý hơn một mô hình "hộp đen" có 500 biến.
- **Nguyên lý Dao cạo Occam (Occam's Razor):** *"Trong các giả thuyết có cùng năng lực dự đoán, hãy luôn luôn chọn giả thuyết đơn giản nhất."*

---

## 2. Nhóm Phương pháp Lọc (Filter Methods)
### 2.1. Bản chất của Filter Methods
- Đánh giá và chấm điểm từng đặc trưng độc lập dựa trên các đặc tính thống kê nội tại của dữ liệu.
- Hoàn toàn KHÔNG phụ thuộc vào bất kỳ thuật toán Machine Learning nào.
- Ưu điểm: Tốc độ tính toán cực kỳ nhanh, phù hợp làm tầng lọc đầu tiên cho dữ liệu khổng lồ hàng ngàn cột.

### 2.2. Lọc theo Ngưỡng Phương sai Thấp (`VarianceThreshold`)
- Giả định: Một đặc trưng có giá trị hầu như không đổi qua tất cả các hàng (phương sai $\approx 0$) thì không chứa đựng bất kỳ thông tin phân tách nào.
- Ví dụ: Cột `Country` có 99.9% là "Vietnam".
- Triển khai: `from sklearn.feature_selection import VarianceThreshold`.

### 2.3. Lọc theo Ma trận Tương quan (Correlation Filter)
- Đo lường mức độ tương quan tuyến tính giữa từng cặp đặc trưng bằng hệ số Pearson/Spearman.
- Nếu hai đặc trưng có tương quan quá cao ($|r| > 0.85 - 0.9$): Loại bỏ 1 trong 2 biến để giải trừ hiện tượng đa cộng tuyến (Multicollinearity).

### 2.4. Lọc theo Kiểm định Thống kê với Biến Mục tiêu
- **Chi-Square Test (`chi2`):** Đo lường sự độc lập giữa biến phân loại đầu vào và nhãn phân loại mục tiêu.
- **ANOVA F-Test (`f_classif` / `f_regression`):** So sánh phương sai giữa các nhóm biến liên tục đối với nhãn mục tiêu. Đo lường quan hệ tuyến tính.
- **Thông tin Tương hỗ (Mutual Information - `mutual_info_classif` / `mutual_info_regression`):**
  - Dựa trên lý thuyết thông tin của Claude Shannon: Đo lường mức độ giảm độ bất định (Entropy) của biến $Y$ khi đã biết biến $X$.
  - Ưu điểm vượt trội của Mutual Information: Bắt được cả các mối quan hệ PHI TUYẾN TÍNH phức tạp mà Correlation và F-test hoàn toàn bỏ sót.

### 2.5. Lựa chọn Top $K$ Đặc trưng với Scikit-learn
- `SelectKBest(score_func=mutual_info_classif, k=15)`: Giữ lại đúng $K$ đặc trưng có điểm số cao nhất.
- `SelectPercentile(percentile=20)`: Giữ lại top 20% đặc trưng tốt nhất.

---

## 3. Nhóm Phương pháp Bao bọc (Wrapper Methods)
### 3.1. Bản chất của Wrapper Methods
- Sử dụng một mô hình Machine Learning thực tế làm thước đo đánh giá chất lượng của tập hợp các đặc trưng.
- Đánh giá khả năng phối hợp đồng đội giữa các biến (một biến đứng một mình có thể yếu, nhưng khi ghép với biến khác lại cực kỳ mạnh).
- Nhược điểm: Chi phí tính toán rất lớn do phải huấn luyện mô hình lặp đi lặp lại hàng trăm lần.

### 3.2. Đào thải Đặc trưng Đệ quy (RFE - Recursive Feature Elimination)
- **Thuật toán từng bước:**
  1. Huấn luyện mô hình ban đầu trên toàn bộ tập đặc trưng.
  2. Trích xuất mức độ quan trọng của các đặc trưng (thông qua hệ số `coef_` trong mô hình tuyến tính hoặc `feature_importances_` trong mô hình cây).
  3. Loại bỏ đặc trưng có mức độ quan trọng thấp nhất.
  4. Lặp lại bước 1 cho đến khi số lượng đặc trưng còn lại đạt đúng mục tiêu định trước.
- Triển khai: `from sklearn.feature_selection import RFE`.

### 3.3. RFE kết hợp Kiểm định Chéo (RFECV)
- Tự động hóa hoàn toàn việc tìm số lượng đặc trưng tối ưu nhất!
- Chạy RFE kết hợp K-Fold Cross-Validation: Vẽ đồ thị số lượng features vs điểm số CV $\rightarrow$ Tự động dừng tại điểm mà mô hình đạt hiệu năng cao nhất.
- Triển khai: `from sklearn.feature_selection import RFECV`.

### 3.4. Chọn lọc Tuần tự (Sequential Feature Selection - SFS)
- **Forward Selection:** Bắt đầu từ tập rỗng (0 feature) $\rightarrow$ Lần lượt thử thêm từng feature vào, chọn feature nào làm tăng điểm nhiều nhất $\rightarrow$ Lặp lại.
- **Backward Selection:** Bắt đầu từ toàn bộ features $\rightarrow$ Lần lượt thử gỡ từng feature ra, bỏ feature nào ít làm giảm điểm nhất.

---

## 4. Nhóm Phương pháp Nhúng (Embedded Methods)
### 4.1. Bản chất của Embedded Methods
- Quá trình chọn lọc đặc trưng được tích hợp tự nhiên bên trong chính quá trình huấn luyện của mô hình.
- Cân bằng hoàn hảo giữa tốc độ của Filter Methods và độ chính xác của Wrapper Methods.

### 4.2. Điều chuẩn L1 (Lasso Regularization)
- Thêm thành phần phạt tổng độ lớn tuyệt đối của các trọng số vào hàm mất mát:
  $$\text{Loss} = \text{MSE} + \lambda \sum |w_i|$$
- Cơ chế hình học của khối cầu $L_1$: Tự động triệt tiêu các trọng số của những đặc trưng kém quan trọng về ĐÚNG BẰNG 0.
- Những đặc trưng có trọng số $w_i = 0$ sẽ tự động bị loại bỏ hoàn toàn khỏi mô hình!

### 4.3. Độ quan trọng Đặc trưng từ Mô hình Cây (Tree-based Importance)
- Random Forest / Extra Trees tự động đo lường:
  - **MDI (Mean Decrease in Impurity / Gini Importance):** Mỗi đặc trưng giúp giảm bao nhiêu độ vẩn đục (Gini Impurity) trong quá trình phân tách nút cây.
- Triển khai bộ lọc tự động:
  ```python
  from sklearn.feature_selection import SelectFromModel
  selector = SelectFromModel(estimator=RandomForestClassifier(), threshold='mean')
  X_selected = selector.fit_transform(X, y)
  ```

---

## 5. Chiến lược Lựa chọn Toàn diện Chuẩn Công Nghiệp
### 5.1. Bảng So sánh Tổng kết 3 Trường phái
| Tiêu chí | Filter Methods | Wrapper Methods | Embedded Methods |
| :--- | :--- | :--- | :--- |
| **Tốc độ tính toán** | Cực kỳ nhanh | Rất chậm | Nhanh - Vừa |
| **Xem xét tương tác nhóm** | Không | Rất tốt | Tốt |
| **Nguy cơ Overfitting** | Thấp | Cao (nếu ít dữ liệu) | Trung bình |
| **Phụ thuộc mô hình** | Độc lập hoàn toàn | Phụ thuộc hoàn toàn | Phụ thuộc thuật toán |

### 5.2. Pipeline Tinh lọc 3 Tầng Chuẩn mực (Multi-stage Selection)
- **Tầng 1 (Filter thô):** Dùng `VarianceThreshold` loại bỏ các cột không đổi.
- **Tầng 2 (Filter tương quan):** Loại bỏ các cặp đặc trưng có tương quan $> 0.9$.
- **Tầng 3 (Embedded / Wrapper tinh):** Dùng `RFECV` hoặc `Lasso / SelectFromModel` để gạn lọc ra Top 15 - 20 đặc trưng tinh túy nhất.

---

## 6. Thực hành Hands-on & Đo lường
### 6.1. Thực hành tại Lớp: "The Noisy Dataset Challenge"
- Giảng viên cung cấp bộ dữ liệu ung thư hoặc phân loại khách hàng chứa 20 đặc trưng thực tế cộng thêm 80 đặc trưng "rác" (random noise).
- Huấn luyện mô hình trên toàn bộ 100 đặc trưng $\rightarrow$ Ghi nhận thời gian train và điểm ROC-AUC.
- Xây dựng Pipeline tinh lọc 3 tầng để đào thải toàn bộ 80 đặc trưng rác.
- Huấn luyện lại trên tập 15 đặc trưng tinh lọc $\rightarrow$ Chứng kiến thời gian chạy giảm $6\times$, mô hình không còn Overfitting và điểm Test ROC-AUC tăng vọt!

### 6.2. Đề Bài tập Về Nhà
- Xây dựng một class Python `AutomatedFeatureSelector`:
  - Cho phép người dùng lựa chọn chiến lược ('filter', 'wrapper', 'embedded', hoặc 'multi-stage').
  - Trả về danh sách tên các đặc trưng được giữ lại và biểu đồ trực quan hóa mức độ quan trọng (Feature Importance Plot).