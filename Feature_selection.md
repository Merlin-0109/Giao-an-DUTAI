# Bài 10: Lựa chọn Đặc trưng (Feature Selection)

- **Thời lượng:** 3 giờ (lý thuyết 35%, thực hành 65%)
- **Notebook thực hành:** `Feature_selection.ipynb` (dữ liệu trong thư mục `data/`)
- **Mục tiêu:** hiểu nguy cơ của bùng nổ số chiều; làm chủ 3 trường phái Filter, Wrapper, Embedded; xây dựng pipeline tự động tinh lọc các đặc trưng cốt lõi, giúp mô hình nhanh hơn, đơn giản hơn mà không giảm độ chính xác.

Bộ dữ liệu chính: **Breast Cancer** (569 khối u, 30 đặc trưng, có sẵn trong scikit-learn). Độ chính xác với đủ 30 đặc trưng: **0.981**.

---

## 1. Tại sao phải lọc bớt đặc trưng?

### 1.1. Lời nguyền số chiều (The Curse of Dimensionality)

- **Khái niệm:** khi số đặc trưng D tăng, thể tích không gian tăng theo cấp số nhân, nên dữ liệu trở nên cực kỳ **thưa thớt**.
- **Hậu quả:**
  - Khái niệm "gần/xa" bị triệt tiêu: khoảng cách giữa các điểm gần như bằng nhau.
  - Cần số lượng mẫu huấn luyện tăng theo cấp số nhân để lấp đầy không gian.

**Thí nghiệm trong notebook:** rải 500 điểm ngẫu nhiên trong không gian D chiều, đo độ tương phản giữa khoảng cách xa nhất và gần nhất:

$$
\text{Độ tương phản} = \frac{d_{max} - d_{min}}{d_{min}}
$$

| D | 2 | 10 | 100 | 1000 |
|---|---|---|---|---|
| Độ tương phản | khoảng 40 | khoảng 4.7 | khoảng 0.36 | **khoảng 0.1** |

Với D = 1000, điểm xa nhất chỉ xa hơn điểm gần nhất khoảng 10%, nên KNN không còn phân biệt được láng giềng.

![Lời nguyền số chiều: số chiều càng lớn, khoảng cách xa nhất và gần nhất càng như nhau](images/b10_feature_selection/1.1_a.png)
*Hình: Lời nguyền số chiều: số chiều càng lớn, khoảng cách xa nhất và gần nhất càng như nhau*

### 1.2. Mối đe dọa của đặc trưng nhiễu và trùng lặp

- **Đặc trưng nhiễu (Irrelevant):** không liên quan đến biến mục tiêu (ví dụ: số may mắn của khách hàng). Mô hình học vẹt tương quan ngẫu nhiên, dẫn đến **overfitting**.
- **Đặc trưng trùng lặp (Redundant):** chứa thông tin y hệt nhau (chiều dài theo mét và theo centimet). Tăng chi phí tính toán, gây **đa cộng tuyến**.

**Thí nghiệm:** thêm cột rác vào Breast Cancer (Logistic Regression với C = 100, tức điều chuẩn yếu):

| Số cột rác | 0 | 10 | 100 | 1000 |
|---|---|---|---|---|
| Train | khoảng 1.00 | 1.00 | 1.00 | 1.00 |
| Test (Logistic) | 0.96 | 0.98 | 0.92 | 0.92 |
| Test (KNN) | 0.95 | 0.95 | 0.89 | **0.80** |

Train luôn đạt 100%, còn test giảm dần: đó là overfitting. Thêm một cột **bản sao** (`mean radius` × 10) không làm thay đổi độ chính xác, vì nó không mang thông tin mới.

![Thêm cột rác: train vẫn đạt 100% nhưng test giảm dần (overfitting), KNN giảm mạnh nhất](images/b10_feature_selection/1.2_a.png)
*Hình: Thêm cột rác: train vẫn đạt 100% nhưng test giảm dần (overfitting), KNN giảm mạnh nhất*

### 1.3. Lợi ích toàn diện

| Lợi ích | Giải thích |
|---|---|
| **Tăng độ chính xác** | Loại nhiễu, mô hình tập trung vào tín hiệu thật |
| **Giảm thời gian** huấn luyện và suy luận | Phản hồi nhanh trong hệ thống thực tế |
| **Dễ giải thích** | Mô hình 15 biến dễ thuyết phục ban giám đốc và cơ quan quản lý hơn mô hình "hộp đen" 500 biến |
| **Dao cạo Occam** | *"Trong các giả thuyết có cùng năng lực dự đoán, hãy luôn chọn giả thuyết đơn giản nhất."* |

---

## 2. Nhóm phương pháp lọc (Filter Methods)

### 2.1. Bản chất

- Chấm điểm **từng đặc trưng độc lập** dựa trên đặc tính thống kê.
- **Không phụ thuộc** vào thuật toán học máy nào.
- **Cực kỳ nhanh**, phù hợp làm tầng lọc đầu tiên cho dữ liệu hàng nghìn cột.

![Ba trường phái lựa chọn đặc trưng: Filter, Wrapper, Embedded](images/b10_feature_selection/so_do_3_truong_phai.png)
*Hình: Ba trường phái lựa chọn đặc trưng: Filter, Wrapper, Embedded*

### 2.2. Lọc theo ngưỡng phương sai thấp (`VarianceThreshold`)

Đặc trưng **gần như không đổi** (phương sai ≈ 0) không chứa thông tin phân tách. Ví dụ: cột `Country` có 99.9% là "Vietnam" có phương sai chỉ 0.0008.

```python
from sklearn.feature_selection import VarianceThreshold

vt = VarianceThreshold(threshold=0.01)
X_moi = vt.fit_transform(X)
```

> ⚠️ **Phương sai phụ thuộc đơn vị đo.** Trên Breast Cancer chưa chuẩn hóa, ngưỡng 0.01 loại nhầm **16/30 cột thật** chỉ vì giá trị của chúng nhỏ, làm độ chính xác giảm từ 0.981 xuống 0.949. Chỉ dùng phương pháp này để loại cột hằng số hoặc gần hằng số.

![VarianceThreshold loại cột gần như không đổi (country_vietnam 99.9%) và cột hằng số](images/b10_feature_selection/2.2_a.png)
*Hình: VarianceThreshold loại cột gần như không đổi (country_vietnam 99.9%) và cột hằng số*

![Cảnh báo: trên dữ liệu chưa chuẩn hóa, ngưỡng 0.01 loại nhầm 16 cột thật (màu đỏ) chỉ vì giá trị nhỏ](images/b10_feature_selection/2.2_b.png)
*Hình: Cảnh báo: trên dữ liệu chưa chuẩn hóa, ngưỡng 0.01 loại nhầm 16 cột thật (màu đỏ) chỉ vì giá trị nhỏ*

### 2.3. Lọc theo ma trận tương quan

| Hệ số | Đo | Ghi chú |
|---|---|---|
| **Pearson** | Quan hệ tuyến tính | Nhạy với ngoại lai |
| **Spearman** | Quan hệ đơn điệu (tính trên thứ hạng) | Ví dụ y = eˣ: Pearson ≈ 0.86 nhưng Spearman = 1 |

Nếu hai đặc trưng có tương quan quá cao (trị tuyệt đối > 0.85 đến 0.9) thì loại một trong hai, để tránh **đa cộng tuyến**.

```python
def loc_tuong_quan(X, nguong=0.9, method="spearman"):
    tq = X.corr(method=method).abs()
    giu = []
    for cot in X.columns:
        if all(tq.loc[cot, c] <= nguong for c in giu):
            giu.append(cot)
    return giu
```

Breast Cancer có **26 cặp** đặc trưng với tương quan Spearman > 0.9. Lọc ở ngưỡng 0.9 thì giữ **18/30 cột**, độ chính xác 0.970.

![y = eˣ: quan hệ đơn điệu nhưng cong, Spearman = 1 còn Pearson thấp hơn](images/b10_feature_selection/2.3_a.png)
*Hình: y = eˣ: quan hệ đơn điệu nhưng cong, Spearman = 1 còn Pearson thấp hơn*

![Ma trận tương quan Spearman của Breast Cancer: các khối đỏ là nhóm cột trùng thông tin](images/b10_feature_selection/2.3_b.png)
*Hình: Ma trận tương quan Spearman của Breast Cancer: các khối đỏ là nhóm cột trùng thông tin*

### 2.4. Lọc theo kiểm định thống kê với biến mục tiêu

| Phương pháp | Hàm sklearn | Dùng khi | Bắt được |
|---|---|---|---|
| **Chi-Square** | `chi2` | Biến phân loại / không âm (One-Hot, số đếm, TF-IDF) | Sự phụ thuộc |
| **ANOVA F-Test** | `f_classif` / `f_regression` | Biến liên tục | Quan hệ tuyến tính |
| **Mutual Information** | `mutual_info_classif` / `mutual_info_regression` | Mọi loại | Cả quan hệ **phi tuyến** |

**Mutual Information** dựa trên lý thuyết thông tin của Claude Shannon: đo mức giảm độ bất định (entropy) của Y khi đã biết X.

**Ví dụ trong notebook:** y = x² + nhiễu, tức là một quan hệ rất rõ nhưng **không tuyến tính**.

| | Pearson | F-test | Mutual Information |
|---|---|---|---|
| x (y = x²) | 0.03 | 1.06 | **1.52** |
| Cột nhiễu | 0.00 | 0.01 | 0.05 |

Pearson và F-test **hoàn toàn bỏ sót** quan hệ này, còn Mutual Information phát hiện được.

**Chi² trên Titanic:** `Sex` (170), `Title_Mr` (113), `Title_Mrs`, `Title_Miss` và `Pclass` có điểm chi² cao nhất. Các tầng boong hiếm (`Deck_A`, `Deck_F`, `Deck_G`, `Deck_T`) không có ý nghĩa thống kê (p > 0.05).

![y = x²: Pearson và F-test không thấy quan hệ, Mutual Information thì thấy](images/b10_feature_selection/2.4_b.png)
*Hình: y = x²: Pearson và F-test không thấy quan hệ, Mutual Information thì thấy*

![Chi² trên các biến phân loại của Titanic: xanh là có ý nghĩa thống kê (p < 0.05)](images/b10_feature_selection/2.4_a.png)
*Hình: Chi² trên các biến phân loại của Titanic: xanh là có ý nghĩa thống kê (p < 0.05)*

![Top 10 đặc trưng Breast Cancer theo tương quan, ANOVA F và Mutual Information](images/b10_feature_selection/2.4_c.png)
*Hình: Top 10 đặc trưng Breast Cancer theo tương quan, ANOVA F và Mutual Information*

### 2.5. Lựa chọn top K với scikit-learn

```python
from sklearn.feature_selection import SelectKBest, SelectPercentile, mutual_info_classif

SelectKBest(score_func=mutual_info_classif, k=15)       # giữ đúng 15 đặc trưng điểm cao nhất
SelectPercentile(score_func=f_classif, percentile=20)   # giữ top 20%
```

![SelectKBest: độ chính xác theo số đặc trưng K giữ lại](images/b10_feature_selection/2.5_a.png)
*Hình: SelectKBest: độ chính xác theo số đặc trưng K giữ lại*

---

## 3. Nhóm phương pháp bao bọc (Wrapper Methods)

### 3.1. Bản chất

- Dùng **chính mô hình học máy** làm thước đo chất lượng của một tập đặc trưng.
- Đánh giá được khả năng **phối hợp đồng đội**: một biến đứng một mình có thể yếu, nhưng ghép với biến khác lại rất mạnh.
- **Nhược điểm:** chi phí tính toán rất lớn, vì phải huấn luyện mô hình lặp đi lặp lại nhiều lần.

### 3.2. RFE: Recursive Feature Elimination

1. Huấn luyện mô hình trên toàn bộ đặc trưng.
2. Lấy độ quan trọng (`coef_` với mô hình tuyến tính, `feature_importances_` với mô hình cây).
3. Loại đặc trưng có độ quan trọng thấp nhất.
4. Lặp lại cho đến khi đạt số lượng mục tiêu.

```python
from sklearn.feature_selection import RFE

rfe = RFE(LogisticRegression(max_iter=5000), n_features_to_select=5).fit(X_scaled, y)
```

![RFE: thứ tự bị loại của 30 đặc trưng; màu xanh là 5 đặc trưng được giữ](images/b10_feature_selection/3.2_a.png)
*Hình: RFE: thứ tự bị loại của 30 đặc trưng; màu xanh là 5 đặc trưng được giữ*

### 3.3. RFECV: RFE kết hợp kiểm định chéo

Tự động tìm **số lượng đặc trưng tối ưu**: chạy RFE với K-Fold cross-validation cho mọi số lượng, rồi vẽ đồ thị số đặc trưng theo điểm CV.

```python
from sklearn.feature_selection import RFECV

rfecv = RFECV(LogisticRegression(max_iter=5000), step=1, cv=5, scoring="accuracy").fit(X_scaled, y)
rfecv.n_features_                         # số đặc trưng tối ưu
rfecv.cv_results_["mean_test_score"]      # điểm theo từng số lượng
```

Trên Breast Cancer, RFECV chọn đủ 30 đặc trưng (0.981, điểm cao nhất tuyệt đối). Nhưng chỉ với khoảng **12 đặc trưng**, điểm đã đạt 0.972, kém chưa tới 1%. Trong thực tế, nên chọn điểm "khuỷu tay" này để có mô hình gọn hơn nhiều.

![RFECV: điểm cross-validation theo số đặc trưng; khoảng 12 đặc trưng đã gần đạt điểm cao nhất](images/b10_feature_selection/3.3_a.png)
*Hình: RFECV: điểm cross-validation theo số đặc trưng; khoảng 12 đặc trưng đã gần đạt điểm cao nhất*

### 3.4. Sequential Feature Selection (SFS)

- **Forward:** bắt đầu từ tập rỗng; mỗi bước thêm đặc trưng làm điểm **tăng nhiều nhất**.
- **Backward:** bắt đầu từ toàn bộ; mỗi bước bỏ đặc trưng mà khi bỏ đi thì điểm **giảm ít nhất**.

```python
from sklearn.feature_selection import SequentialFeatureSelector

sfs = SequentialFeatureSelector(mo_hinh, n_features_to_select=5, direction="forward", cv=5).fit(X, y)
```

| Hướng | Thời gian | 5 đặc trưng được chọn | Độ chính xác |
|---|---|---|---|
| Forward | 3.5 giây | `mean symmetry`, `concavity error`, `worst texture`, `worst perimeter`, `worst smoothness` | **0.974** |
| Backward | 14.9 giây | `mean texture`, `mean concave points`, `worst area`, `worst smoothness`, `worst concavity` | 0.968 |

![Forward và Backward: độ chính xác tương đương, nhưng Backward chậm hơn khoảng 4 lần](images/b10_feature_selection/3.4_a.png)
*Hình: Forward và Backward: độ chính xác tương đương, nhưng Backward chậm hơn khoảng 4 lần*

---

## 4. Nhóm phương pháp nhúng (Embedded Methods)

### 4.1. Bản chất

Việc chọn đặc trưng được tích hợp ngay trong quá trình huấn luyện. Phương pháp này cân bằng giữa tốc độ của Filter và độ chính xác của Wrapper.

### 4.2. Điều chuẩn L1 (Lasso Regularization)

$$
\text{Loss} = \text{MSE} + \lambda \sum_i |w_i|
$$

**Cơ chế hình học:** vùng ràng buộc L1 là một **hình thoi** có đỉnh nằm trên các trục. Các đường đồng mức của loss (hình elip) thường chạm hình thoi **tại đỉnh**, tức là có một trọng số **đúng bằng 0**. Vùng ràng buộc L2 là hình tròn, nên điểm chạm thường không nằm trên trục: trọng số chỉ nhỏ đi chứ không về 0.

📓 *Notebook vẽ minh họa hình thoi L1 và hình tròn L2 cùng các đường đồng mức.*

```python
mo_hinh = make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", solver="liblinear", C=0.1))
```

| C (= 1/λ) | 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 |
|---|---|---|---|---|---|---|---|
| Số trọng số khác 0 | 4 | 4 | 8 | 11 | 16 | 20 | 24 |

![Hình học L1 và L2: đường đồng mức chạm hình thoi L1 tại đỉnh nên một trọng số bằng 0](images/b10_feature_selection/4.2_a.png)
*Hình: Hình học L1 và L2: đường đồng mức chạm hình thoi L1 tại đỉnh nên một trọng số bằng 0*

![L1: C càng nhỏ (phạt càng nặng) thì càng ít đặc trưng được giữ](images/b10_feature_selection/4.2_b.png)
*Hình: L1: C càng nhỏ (phạt càng nặng) thì càng ít đặc trưng được giữ*

### 4.3. Độ quan trọng từ mô hình cây (Tree-based Importance)

**MDI (Mean Decrease in Impurity / Gini Importance):** mỗi đặc trưng giúp giảm bao nhiêu độ vẩn đục khi tách nút.

```python
from sklearn.feature_selection import SelectFromModel

selector = SelectFromModel(estimator=RandomForestClassifier(), threshold="mean")
X_selected = selector.fit_transform(X, y)
```

Trên Breast Cancer, `SelectFromModel` giữ **8/30** đặc trưng, độ chính xác 0.953.

> ⚠️ Khi nhiều cột trùng thông tin (`worst radius`, `worst perimeter`, `worst area`), cây **chia** độ quan trọng cho tất cả, nên cả nhóm cùng được giữ. MDI cũng thiên vị các cột có nhiều giá trị khác nhau.

![Độ quan trọng (MDI) từ Random Forest; màu xanh là các đặc trưng SelectFromModel giữ lại (≥ trung bình)](images/b10_feature_selection/4.3_a.png)
*Hình: Độ quan trọng (MDI) từ Random Forest; màu xanh là các đặc trưng SelectFromModel giữ lại (≥ trung bình)*

---

## 5. Chiến lược lựa chọn toàn diện chuẩn công nghiệp

### 5.1. Bảng so sánh 3 trường phái

| Tiêu chí | Filter | Wrapper | Embedded |
|---|---|---|---|
| **Tốc độ tính toán** | Cực kỳ nhanh | Rất chậm | Nhanh đến vừa |
| **Xem xét tương tác nhóm** | Không | Rất tốt | Tốt |
| **Nguy cơ overfitting** | Thấp | Cao (nếu ít dữ liệu) | Trung bình |
| **Phụ thuộc mô hình** | Độc lập hoàn toàn | Phụ thuộc hoàn toàn | Phụ thuộc thuật toán |

**So sánh trên Breast Cancer:**

| Cách | Số đặc trưng | Độ chính xác |
|---|---|---|
| Đủ 30 đặc trưng | 30 | 0.981 |
| Filter: tương quan < 0.9 | 18 | 0.970 |
| Filter: SelectKBest | 5 | 0.951 |
| Wrapper: RFE | 5 | 0.961 |
| Wrapper: Forward | 5 | **0.974** |
| Embedded: SelectFromModel (RF) | 8 | 0.953 |

![Breast Cancer: độ chính xác theo từng cách chọn đặc trưng](images/b10_feature_selection/5.1_a.png)
*Hình: Breast Cancer: độ chính xác theo từng cách chọn đặc trưng*

### 5.2. Pipeline tinh lọc 3 tầng (Multi-stage Selection)

| Tầng | Phương pháp | Mục đích |
|---|---|---|
| 1. Filter thô | `VarianceThreshold` | Loại cột không đổi |
| 2. Filter tương quan | Loại cặp có tương quan > 0.9 | Loại cột trùng lặp |
| 3. Embedded / Wrapper | `RFECV` hoặc Lasso / `SelectFromModel` | Giữ top đặc trưng tinh túy |

Để đặt tầng 2 vào **trong** `Pipeline`, ta viết một lớp tự tạo có `fit` và `transform`:

```python
from sklearn.base import BaseEstimator, TransformerMixin

class LocTuongQuan(BaseEstimator, TransformerMixin):
    def __init__(self, nguong=0.9):
        self.nguong = nguong

    def fit(self, X, y=None):
        tq = np.abs(np.corrcoef(np.asarray(X, dtype=float), rowvar=False))
        self.giu_ = []
        for j in range(tq.shape[0]):
            if all(tq[j, k] <= self.nguong for k in self.giu_):
                self.giu_.append(j)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.giu_]

pipeline_3_tang = make_pipeline(
    VarianceThreshold(threshold=0),                                     # tầng 1
    LocTuongQuan(nguong=0.9),                                           # tầng 2
    SelectFromModel(RandomForestClassifier(n_estimators=300), threshold="mean"),  # tầng 3
    StandardScaler(),
    LogisticRegression(max_iter=5000),
)
```

> 💡 Trên Breast Cancer (**không có đặc trưng rác**), pipeline 3 tầng chỉ giữ 5/30 cột và đạt 0.923, thấp hơn dùng đủ 30 cột. Muốn giữ nhiều hơn thì nới ngưỡng (tầng 2 dùng 0.95; tầng 3 dùng `threshold="median"` hoặc `RFECV`). Pipeline này phát huy tác dụng rõ nhất khi dữ liệu có **nhiều nhiễu** (mục 6).

![Pipeline tinh lọc 3 tầng, đặt toàn bộ trong một Pipeline của scikit-learn](images/b10_feature_selection/so_do_pipeline_3_tang.png)
*Hình: Pipeline tinh lọc 3 tầng, đặt toàn bộ trong một Pipeline của scikit-learn*

### 5.3. Cạm bẫy: rò rỉ dữ liệu khi chọn đặc trưng

**Thí nghiệm:** dữ liệu **hoàn toàn ngẫu nhiên** gồm 100 mẫu và 5.000 cột, với nhãn 0/1 ngẫu nhiên.

| Cách | Độ chính xác |
|---|---|
| ❌ Chọn 20 cột trên toàn bộ dữ liệu, rồi mới cross-validation | **0.91** (ảo) |
| ✅ Đặt bước chọn đặc trưng trong pipeline | 0.48 (đúng: đoán ngẫu nhiên) |

👉 Mọi bước **học từ dữ liệu** (chuẩn hóa, chọn đặc trưng, PCA) phải nằm **trong pipeline** và chỉ `fit` trên tập train.

![Dữ liệu hoàn toàn ngẫu nhiên: chọn đặc trưng trên toàn bộ dữ liệu cho kết quả ảo 0.91; làm đúng chỉ được khoảng 0.5](images/b10_feature_selection/5.3_a.png)
*Hình: Dữ liệu hoàn toàn ngẫu nhiên: chọn đặc trưng trên toàn bộ dữ liệu cho kết quả ảo 0.91; làm đúng chỉ được khoảng 0.5*

---

## 6. Thực hành: "The Noisy Dataset Challenge"

### 6.1. Thử thách tại lớp

- Lấy **20 đặc trưng thật** của Breast Cancer, cộng thêm **80 đặc trưng rác**, được tổng cộng 100 đặc trưng.
- Huấn luyện trên đủ 100 đặc trưng, ghi nhận thời gian huấn luyện và ROC-AUC trên tập test.
- Chạy pipeline 3 tầng, huấn luyện lại trên các đặc trưng còn lại.

**Kết quả từng tầng (chạy trên tập train):**

| Tầng | Số cột còn lại |
|---|---|
| Ban đầu | 100 (20 thật, 80 rác) |
| Sau tầng 1 (`VarianceThreshold`) | 100 (20 thật, 80 rác) |
| Sau tầng 2 (tương quan > 0.9) | 95 (15 thật, 80 rác) |
| Sau tầng 3 (`SelectFromModel`) | **12 (12 thật, 0 rác)** |

**Kết quả huấn luyện lại:**

| Mô hình | Dữ liệu | Train acc | Test ROC-AUC | Thời gian train |
|---|---|---|---|---|
| KNN | 100 cột | 0.922 | 0.901 | khoảng 7 ms |
| KNN | 12 cột | 0.970 | **0.974** | khoảng 4 ms |
| Logistic (C = 100) | 100 cột | **1.000** (overfit) | 0.952 | khoảng 8 ms |
| Logistic (C = 100) | 12 cột | 0.977 | **0.988** | khoảng 17 ms |
| Random Forest | 100 cột | 1.000 | 0.965 | khoảng 980 ms |
| Random Forest | 12 cột | 1.000 | **0.982** | khoảng 770 ms |

**Nhận xét:**
- Pipeline 3 tầng loại được **toàn bộ** 80 đặc trưng rác.
- **ROC-AUC trên test tăng ở cả 3 mô hình.** KNN được lợi nhiều nhất (0.90 → 0.97), vì lời nguyền số chiều.
- Logistic Regression với 100 cột đạt 100% trên train (overfit). Sau khi lọc, khoảng cách giữa train và test thu hẹp.
- **Thời gian:** Random Forest giảm khoảng 1.3 lần. Với KNN và Logistic, thời gian chỉ vài mili giây, nên chênh lệch chủ yếu do sai số đo. Với dữ liệu hàng triệu dòng và mô hình phức tạp, mức tiết kiệm sẽ lớn hơn nhiều.

![Noisy Dataset: số cột thật và cột rác còn lại sau mỗi tầng lọc, cuối cùng còn 12 thật và 0 rác](images/b10_feature_selection/6.1_a.png)
*Hình: Noisy Dataset: số cột thật và cột rác còn lại sau mỗi tầng lọc, cuối cùng còn 12 thật và 0 rác*

![ROC-AUC trên test và thời gian huấn luyện trước và sau khi lọc](images/b10_feature_selection/6.1_b.png)
*Hình: ROC-AUC trên test và thời gian huấn luyện trước và sau khi lọc*

### 6.2. Bài tập về nhà

Xây dựng lớp Python `AutomatedFeatureSelector`:
- Cho phép chọn chiến lược `'filter'`, `'wrapper'`, `'embedded'` hoặc `'multi-stage'`
- Có hàm `fit(X, y)` và `transform(X)`
- Trả về danh sách tên đặc trưng được giữ và vẽ **biểu đồ độ quan trọng** (Feature Importance Plot)
- Thử trên Noisy Dataset: chiến lược nào loại được nhiều đặc trưng rác nhất?

*Notebook có sẵn khung lớp với các TODO.*

---

## 7. Mở rộng: chọn đặc trưng cho các loại dữ liệu khác

📓 *Notebook mục 7.*

### 7.1. Văn bản: chi² trên TF-IDF (UIT-VSFC)

TF-IDF luôn **không âm** nên rất hợp với `chi2`, và `chi2` tính cực nhanh trên ma trận thưa.

```python
sel = SelectKBest(chi2, k=3000).fit(A_train, y_train)    # A_train: ma trận TF-IDF
```

| Số đặc trưng giữ lại | 100 | 1.000 | 3.000 | 10.000 | 26.852 (tất cả) |
|---|---|---|---|---|---|
| Độ chính xác | 0.845 | 0.885 | 0.897 | 0.902 | 0.906 |

Giữ khoảng 10% số đặc trưng đã gần bằng dùng tất cả. Các từ điểm chi² cao đều mang **cảm xúc rõ ràng**.

![UIT-VSFC: chi² + SelectKBest; 20 từ/cụm từ có điểm chi² cao nhất](images/b10_feature_selection/7.1_a.png)
*Hình: UIT-VSFC: chi² + SelectKBest; 20 từ/cụm từ có điểm chi² cao nhất*

### 7.2. Ảnh: pixel nào thật sự cần? (Fashion-MNIST)

| Cách | Số pixel | KNN |
|---|---|---|
| Tất cả | 784 | 0.795 |
| `VarianceThreshold(0.01)`: bỏ pixel góc luôn đen | 692 | 0.796 |
| `SelectPercentile(f_classif, 10%)` | 79 | 0.673 |
| `SelectPercentile(f_classif, 25%)` | 196 | 0.771 |
| `SelectPercentile(f_classif, 50%)` | 392 | **0.800** |

📓 *Notebook vẽ bản đồ phương sai, mặt nạ pixel được giữ, và bản đồ điểm ANOVA F của từng pixel.*

![Fashion-MNIST: phương sai từng pixel, pixel được VarianceThreshold giữ lại, và điểm ANOVA F của từng pixel](images/b10_feature_selection/7.2_a.png)
*Hình: Fashion-MNIST: phương sai từng pixel, pixel được VarianceThreshold giữ lại, và điểm ANOVA F của từng pixel*

### 7.3. Tín hiệu cảm biến: UCI HAR (561 đặc trưng)

561 đặc trưng được tính sẵn từ gia tốc kế và con quay hồi chuyển. Có tới **8.206 cặp** với tương quan > 0.9, tức là rất nhiều đặc trưng trùng lặp.

| Cách | Số đặc trưng | Độ chính xác (Random Forest) | Thời gian train |
|---|---|---|---|
| Tất cả | 561 | 0.975 | khoảng 1.0 s |
| `SelectFromModel(threshold="mean")` | 129 | 0.975 | khoảng 0.8 s |
| Lọc tương quan > 0.9 | 229 | **0.980** | khoảng 0.8 s |

Các đặc trưng quan trọng nhất đều liên quan đến **trọng lực** (`tGravityAcc`, `angle(X, gravityMean)`), vì tư thế ngồi, đứng, nằm khác nhau chủ yếu ở hướng trọng lực so với điện thoại.

![UCI HAR: 15 đặc trưng quan trọng nhất đều liên quan đến trọng lực](images/b10_feature_selection/7.3_a.png)
*Hình: UCI HAR: 15 đặc trưng quan trọng nhất đều liên quan đến trọng lực*

---

## 8. Tổng kết

| Nhóm | Công cụ scikit-learn |
|---|---|
| **Filter** | `VarianceThreshold`, `chi2`, `f_classif`, `mutual_info_classif`, `SelectKBest`, `SelectPercentile` |
| **Wrapper** | `RFE`, `RFECV`, `SequentialFeatureSelector` |
| **Embedded** | `LogisticRegression(penalty="l1")`, `Lasso`, `SelectFromModel` |

**Ghi nhớ:**
1. Lời nguyền số chiều: càng nhiều cột vô ích, mô hình dựa trên khoảng cách càng kém.
2. Dùng **pipeline 3 tầng**: loại cột hằng số → loại cột trùng lặp → Embedded/Wrapper.
3. Chọn đặc trưng **bên trong pipeline**, chỉ trên tập train.
4. Văn bản → `chi2`; ảnh → `VarianceThreshold` cho pixel viền; tín hiệu nhiều đặc trưng trùng → lọc tương quan và `SelectFromModel`.

---

## 9. Quy trình lựa chọn đặc trưng có kiểm soát

### 9.1. Bắt đầu từ mục tiêu và chi phí sai lầm

Không nên hỏi “giữ lại bao nhiêu cột là tốt nhất?” trước khi xác định mục tiêu. Một hệ thống cần giải thích cho bác sĩ, cơ quan quản lý hoặc ban giám đốc có thể ưu tiên ít đặc trưng và dễ giải thích. Một hệ thống dự báo cần độ chính xác cao có thể chấp nhận nhiều đặc trưng hơn nếu cross-validation và kiểm thử ngoài mẫu cho thấy lợi ích thật.

Trước khi chọn đặc trưng, cần xác định:

- mô hình cuối cùng là mô hình tuyến tính, cây, khoảng cách hay mô hình khác;
- thước đo chính là accuracy, F1, ROC-AUC, R² hay thời gian suy luận;
- chi phí của false positive và false negative;
- yêu cầu giải thích và khả năng thu thập cột khi triển khai;
- dữ liệu mới có cùng phân phối với dữ liệu huấn luyện hay không.

Một tập nhỏ hơn không tự động tốt hơn. Mục tiêu là loại thông tin dư thừa và nhiễu, nhưng vẫn giữ đủ tín hiệu cần thiết cho bài toán.

### 9.2. Cách chọn ngưỡng theo từng phương pháp

Các tham số như ngưỡng phương sai, ngưỡng tương quan, `k` của `SelectKBest`, số cột của RFE hoặc `threshold` của `SelectFromModel` không nên chọn chỉ vì một con số quen thuộc. Có thể khảo sát nhiều giá trị trong cross-validation:

| Tham số | Các giá trị có thể khảo sát | Câu hỏi cần trả lời |
|---|---|---|
| `VarianceThreshold` | 0, rất nhỏ, hoặc ngưỡng dựa trên miền dữ liệu | Có đang loại cột gần hằng số hay loại nhầm cột thật? |
| Ngưỡng tương quan | 0,85; 0,90; 0,95 | Giảm trùng lặp bao nhiêu nhưng mất bao nhiêu tín hiệu? |
| `SelectKBest` | 5; 10; 15; 20; toàn bộ | Điểm có đạt “khuỷu tay” trước khi dùng hết cột không? |
| RFE/RFECV | số cột mục tiêu hoặc số bước | Tập nhỏ hơn có điểm gần bằng tập đầy đủ không? |
| L1/SelectFromModel | C hoặc threshold | Độ thưa có làm mô hình dễ giải thích nhưng quá yếu không? |

Nên ưu tiên điểm ổn định qua nhiều fold thay vì một kết quả cao bất thường ở một lần chia dữ liệu.

### 9.3. Vì sao thứ tự ba tầng có ý nghĩa?

Pipeline ba tầng trong bài là một quy trình giảm dần chi phí:

1. **Loại cột hằng số:** rất rẻ và gần như không cần mô hình.
2. **Loại cột trùng lặp:** giảm đa cộng tuyến và số cột trước khi chạy bước đắt hơn.
3. **Embedded hoặc Wrapper:** dùng mối quan hệ với biến mục tiêu và khả năng phối hợp giữa các biến để chọn tập cuối.

Nếu chạy Wrapper ngay trên hàng chục nghìn cột, thời gian có thể tăng mạnh. Nếu chỉ dùng Filter, ta có thể bỏ sót nhóm đặc trưng mà từng cột riêng lẻ yếu nhưng khi kết hợp lại hữu ích.

### 9.4. Ổn định của tập đặc trưng

Một đặc trưng được chọn trong một lần chia dữ liệu chưa chắc là đặc trưng ổn định. Có thể kiểm tra bằng cách lặp lại cross-validation hoặc dùng nhiều seed, sau đó đếm số lần mỗi cột được giữ. Những cột được giữ ở hầu hết các fold thường đáng tin cậy hơn một cột chỉ xuất hiện một lần.

Ví dụ, thay vì chỉ lưu `selector.get_support()`, có thể lưu danh sách tên cột sau mỗi fold:

```python
tap_da_chon = []
for train_idx, valid_idx in cv.split(X, y):
    selector.fit(X.iloc[train_idx], y.iloc[train_idx])
    tap_da_chon.append(set(X.columns[selector.get_support()]))

tan_suat = pd.Series(
    [cot for tap in tap_da_chon for cot in tap]
).value_counts(normalize=True)
print(tan_suat.head(10))
```

Đo độ ổn định không thay thế đánh giá hiệu năng, nhưng giúp nhận biết một tập đặc trưng quá phụ thuộc vào cách chia dữ liệu.

### 9.5. Rò rỉ dữ liệu trong toàn bộ chuỗi tiền xử lý

Không chỉ bước chọn đặc trưng gây rò rỉ. Nếu chuẩn hóa, điền giá trị thiếu, mã hóa, PCA và chọn đặc trưng đều được `fit` trên toàn bộ dữ liệu trước cross-validation, điểm đánh giá đều có thể bị thổi phồng. Tất cả bước học tham số từ dữ liệu nên nằm trong `Pipeline` hoặc `ColumnTransformer`.

Quy trình đúng là:

```text
Tách fold train/validation
        ↓
fit imputer, scaler, selector và model trên train
        ↓
transform validation bằng các tham số đã học từ train
        ↓
đánh giá trên validation
```

Mục tiêu của pipeline không chỉ là viết code gọn hơn mà là bảo đảm thứ tự học và đánh giá giống môi trường triển khai.

### 9.6. Bài thực hành mở rộng

Trên Noisy Dataset, hãy so sánh ba cấu hình: dùng đủ 100 cột, chỉ dùng Filter, và dùng pipeline ba tầng. Với mỗi cấu hình, ghi lại số cột, train accuracy, test ROC-AUC, thời gian train và danh sách cột được giữ.

Sau đó trả lời ba câu hỏi:

1. Cấu hình nào loại được nhiều đặc trưng rác nhất mà không làm giảm test ROC-AUC?
2. Vì sao KNN thường được lợi nhiều hơn khi loại cột rác?
3. Vì sao kết quả trên Breast Cancer nguyên bản có thể không tăng khi lọc quá mạnh, trong khi Noisy Dataset lại cải thiện rõ?

Kết luận nên dựa trên test hoặc cross-validation đúng quy trình, không dựa riêng vào train accuracy.
