# Bài 08: Chuẩn hóa Dữ liệu (Normalization & Scaling)

- **Thời lượng:** 3 giờ (lý thuyết 35%, thực hành 65%)
- **Notebook thực hành:** `Chuan_hoa_du_lieu.ipynb` (dữ liệu trong thư mục `data/`)
- **Mục tiêu:** hiểu bản chất hình học của việc co giãn dữ liệu; phân biệt khi nào cần và không cần scaling; thành thạo `MinMaxScaler`, `StandardScaler`, `RobustScaler` và các phép biến đổi phân phối (`PowerTransformer`); nắm vững kỷ luật `fit`/`transform`.

---

## 1. Tại sao phải co giãn và chuẩn hóa dữ liệu (Feature Scaling)?

### 1.1. Vấn đề chênh lệch thang đo giữa các đặc trưng

Trong dữ liệu thực tế, các biến có đơn vị và thang đo hoàn toàn khác nhau:
- Mức lương: 5.000.000 đến 100.000.000 (hàng triệu)
- Tuổi: 18 đến 70 (hàng chục)
- Số thẻ tín dụng: 1 đến 5 (đơn vị)

Nếu đưa trực tiếp vào mô hình, đặc trưng có độ lớn khổng lồ (lương) sẽ **lấn át hoàn toàn** đặc trưng nhỏ (tuổi), dù tầm quan trọng của chúng có thể ngang nhau.

**Ví dụ trong notebook (mục 1.1):**

| Khách | Lương | Tuổi | Số thẻ |
|---|---|---|---|
| A | 20.000.000 | 25 | 1 |
| B | 20.500.000 | 60 | 5 |
| C | 25.000.000 | 26 | 1 |

| | Khoảng cách A–B | Khoảng cách A–C | Kết luận |
|---|---|---|---|
| Trước chuẩn hóa | 500.000 | 5.000.000 | A "gần" B hơn (sai trực giác) |
| Sau Z-score | 3.61 | 0.19 | A gần C hơn (đúng trực giác) |

Trước chuẩn hóa, **lương chiếm 100%** khoảng cách A–B. Sau chuẩn hóa, lương chỉ còn chiếm 0.0025%, còn tuổi và số thẻ chiếm phần còn lại.

![Trước chuẩn hóa, lương chiếm gần 100% khoảng cách giữa khách A và B; sau Z-score, tuổi và số thẻ mới được tính đến](images/b08_chuan_hoa/1.1_a.png)
*Hình: Trước chuẩn hóa, lương chiếm gần 100% khoảng cách giữa khách A và B; sau Z-score, tuổi và số thẻ mới được tính đến*

### 1.2. Tác động lên thuật toán dựa trên khoảng cách

Khoảng cách Euclid:

$$
d(p, q) = \sqrt{\sum_i (p_i - q_i)^2}
$$

| Thuật toán | Bị ảnh hưởng thế nào |
|---|---|
| **KNN** | Láng giềng gần nhất bị quyết định gần như 100% bởi biến có giá trị lớn nhất |
| **SVM** | Siêu phẳng phân tách bị kéo lệch theo trục có độ phân tán lớn |
| **K-Means** | Các cụm chỉ được hình thành dựa trên đặc trưng có thang đo lớn |
| **PCA** | Trục có phương sai số học lớn nhất chiếm trọn các thành phần chính đầu tiên |

**Kết quả trên dataset Wine** (13 đặc trưng; `proline` từ 278 đến 1.680, `hue` từ 0.48 đến 1.71):

| Thuật toán | Không chuẩn hóa | Z-score |
|---|---|---|
| KNN (độ chính xác) | 0.691 | **0.949** |
| SVM (độ chính xác) | 0.663 | **0.983** |
| K-Means (ARI: độ khớp với nhãn thật) | 0.371 | **0.897** |
| PCA: PC1 giữ bao nhiêu phương sai | 99.8% (gần như chỉ là `proline`) | 36.2% (kết hợp nhiều cột) |

📓 *Notebook có biểu đồ PCA 2D: trước chuẩn hóa ba loại rượu trộn lẫn; sau chuẩn hóa tách thành ba cụm rõ ràng.*

![Wine: KNN, SVM và K-Means đều tốt lên rõ rệt sau khi chuẩn hóa Z-score](images/b08_chuan_hoa/1.2_a.png)
*Hình: Wine: KNN, SVM và K-Means đều tốt lên rõ rệt sau khi chuẩn hóa Z-score*

![PCA trước chuẩn hóa: PC1 gần như chỉ là proline, ba loại rượu trộn lẫn. Sau chuẩn hóa: tách thành ba cụm](images/b08_chuan_hoa/1.2_b.png)
*Hình: PCA trước chuẩn hóa: PC1 gần như chỉ là proline, ba loại rượu trộn lẫn. Sau chuẩn hóa: tách thành ba cụm*

### 1.3. Tác động lên Gradient Descent

- **Trước chuẩn hóa:** mặt hàm mất mát là một **thung lũng elip hẹp và dẹt**. Gradient dao động **zic-zac** giữa hai vách thung lũng. Learning rate phải rất nhỏ để không phân kỳ, nên hội tụ cực chậm.
- **Sau chuẩn hóa:** mặt hàm mất mát gần như **tròn**. Gradient chỉ thẳng về điểm cực tiểu, nên hội tụ nhanh gấp hàng chục lần.

**Thí nghiệm trong notebook (mục 1.3):** hai đặc trưng, đặc trưng thứ hai có thang đo gấp 10 lần đặc trưng thứ nhất.

| | Số bước để hội tụ |
|---|---|
| Trước chuẩn hóa | 453 |
| Sau chuẩn hóa | **13** |

📓 *Notebook vẽ đường đồng mức của hàm mất mát cùng đường đi của Gradient Descent cho cả hai trường hợp.*

![Mặt hàm mất mát và đường đi của Gradient Descent: thung lũng elip hẹp (453 bước) so với lòng chảo gần tròn (13 bước)](images/b08_chuan_hoa/1.3_a.png)
*Hình: Mặt hàm mất mát và đường đi của Gradient Descent: thung lũng elip hẹp (453 bước) so với lòng chảo gần tròn (13 bước)*

### 1.4. Nhóm mô hình bất biến với co giãn (Scale-invariant)

Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost:
- Cây chỉ so sánh với ngưỡng: *"Nếu Tuổi > 30 thì rẽ trái"*.
- Nhân biến với 1.000 hay lấy log thì **thứ tự** giữa các giá trị vẫn giữ nguyên.
- 👉 **Mô hình cây KHÔNG CẦN scaling.**

**Kiểm chứng trên Wine (độ chính xác cross-validation):**

| Mô hình | Gốc | Z-score | Min-Max | Log | Nhân 1000 |
|---|---|---|---|---|---|
| Decision Tree | 0.888 | 0.893 | 0.888 | 0.888 | 0.893 |
| Random Forest | 0.972 | 0.972 | 0.972 | 0.972 | 0.972 |
| KNN (so sánh) | 0.691 | 0.955 | 0.955 | 0.967 | 0.691 |

Decision Tree chênh lệch rất nhỏ (0.005) chỉ do cách chọn ngưỡng khi có giá trị bằng nhau, không phải do thang đo.

![Decision Tree và Random Forest gần như không đổi dù dữ liệu được biến đổi thế nào; KNN thay đổi rất mạnh](images/b08_chuan_hoa/1.4_a.png)
*Hình: Decision Tree và Random Forest gần như không đổi dù dữ liệu được biến đổi thế nào; KNN thay đổi rất mạnh*

---

## 2. Các kỹ thuật scaling phổ biến

Ví dụ chung: **x = [10, 20, 30, 40, 1000]**, trong đó 1000 là ngoại lai.

### 2.1. Min-Max Normalization (`MinMaxScaler`)

$$
X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}
$$

- Co giãn dữ liệu về khoảng cố định [0, 1] (hoặc [−1, 1] nếu cần), giữ nguyên hình dạng phân phối.
- **Nhược điểm chí mạng:** cực kỳ nhạy với ngoại lai. Chỉ một giá trị max cực lớn là các điểm bình thường bị nén sát số 0.
- Ví dụ: **[0, 0.0101, 0.0202, 0.0303, 1]**: 4 giá trị bình thường bị ép vào khoảng [0, 0.03].

![MinMaxScaler trên x = [10, 20, 30, 40, 1000]: ngoại lai chiếm hết khoảng [0, 1], 4 điểm thường bị nén sát 0](images/b08_chuan_hoa/2.1_minmax.png)
*Hình: MinMaxScaler trên x = [10, 20, 30, 40, 1000]: ngoại lai chiếm hết khoảng [0, 1], 4 điểm thường bị nén sát 0*

### 2.2. Z-Score / Standardization (`StandardScaler`)

$$
Z = \frac{X - \mu}{\sigma}
$$

Trong đó μ là trung bình, σ là độ lệch chuẩn.

- Đưa về μ = 0, σ = 1. Miền giá trị không giới hạn cứng, thường trong khoảng [−3, 3].
- Ít nhạy với ngoại lai hơn Min-Max, nhưng μ và σ **vẫn bị ngoại lai kéo lệch**.
- Phù hợp với Linear/Logistic Regression, mạng nơ-ron, PCA.
- Ví dụ: μ = 220, σ = 390.13 → **[−0.538, −0.513, −0.487, −0.461, 1.999]**

![StandardScaler: μ và σ bị ngoại lai kéo lệch, 4 điểm thường dồn quanh −0.5](images/b08_chuan_hoa/2.2_zscore.png)
*Hình: StandardScaler: μ và σ bị ngoại lai kéo lệch, 4 điểm thường dồn quanh −0.5*

### 2.3. Robust Scaling (`RobustScaler`)

$$
X_{scaled} = \frac{X - \text{Median}}{IQR} = \frac{X - Q_2}{Q_3 - Q_1}
$$

- Dùng **trung vị** và **khoảng tứ phân vị**, là hai đại lượng kháng ngoại lai.
- Ngoại lai không làm biến dạng được thước đo.
- **Lựa chọn số 1** khi dữ liệu chứa nhiều ngoại lai mà không muốn, hoặc không được phép, xóa.
- Ví dụ: Q1 = 20, median = 30, Q3 = 40 → **[−1, −0.5, 0, 0.5, 48.5]**: 4 giá trị thường trải đều, ngoại lai bị đẩy ra xa và dễ nhận ra.

![RobustScaler: 4 điểm thường trải đều trong [−1, 0.5], ngoại lai bị đẩy ra xa (48.5) nên dễ phát hiện](images/b08_chuan_hoa/2.3_robust.png)
*Hình: RobustScaler: 4 điểm thường trải đều trong [−1, 0.5], ngoại lai bị đẩy ra xa (48.5) nên dễ phát hiện*

![So sánh ba bộ scaler trên cùng dữ liệu: độ trải của 4 điểm bình thường](images/b08_chuan_hoa/2.3_a.png)
*Hình: So sánh ba bộ scaler trên cùng dữ liệu: độ trải của 4 điểm bình thường*

---

## 3. Biến đổi hình thái phân phối (Power Transformations)

### 3.1. Phân phối lệch

Thu nhập, giá bất động sản, doanh số, lượt xem video… thường **lệch phải nặng** (đuôi dài). Mô hình tuyến tính hoạt động kém với các biến như vậy.

Ví dụ: cột `Population` của California Housing có trung vị 1.166 nhưng max là 35.682; độ lệch (skewness) = **4.94** (0 là cân đối, lớn hơn 1 là lệch mạnh).

![Ba cột lệch phải của California Housing: đa số giá trị nhỏ, một số ít cực lớn](images/b08_chuan_hoa/3.1_phan_phoi_lech.png)
*Hình: Ba cột lệch phải của California Housing: đa số giá trị nhỏ, một số ít cực lớn*

### 3.2. Biến đổi logarit

$$
y = \log(1 + x)
$$

Dùng `np.log1p` để an toàn khi x = 0. Phép biến đổi này kéo đuôi dài co lại, giúp dữ liệu có dạng hình chuông đối xứng hơn.

![Log1p kéo đuôi dài lại, đưa Population từ rất lệch về gần cân đối](images/b08_chuan_hoa/3.2_log.png)
*Hình: Log1p kéo đuôi dài lại, đưa Population từ rất lệch về gần cân đối*

### 3.3. Biến đổi tham số nâng cao

- **Box-Cox:** tìm tham số λ tối ưu để đưa dữ liệu về gần phân phối chuẩn nhất. **Yêu cầu nghiêm ngặt: x > 0.**

$$
y = \begin{cases} \dfrac{x^\lambda - 1}{\lambda} & \lambda \neq 0 \\ \ln x & \lambda = 0 \end{cases}
$$

- **Yeo-Johnson:** bản nâng cấp của Box-Cox, hoạt động được cả với số âm và số 0: `PowerTransformer(method='yeo-johnson')`.

**Kết quả trên `Population`:**

| Phép biến đổi | Độ lệch (skewness) |
|---|---|
| Gốc | 4.94 |
| Z-score | 4.94 (không đổi: Z-score không sửa được độ lệch) |
| log1p | −1.04 |
| Box-Cox | **0.11** |
| Yeo-Johnson | **0.11** |

**Box-Cox lỗi khi có số 0:** cột `Fare` của Titanic có 15 vé giá 0, nên Box-Cox báo lỗi *"can only be applied to strictly positive data"*. Yeo-Johnson chạy bình thường và đưa độ lệch từ 4.79 về −0.04.

![Population qua các phép biến đổi: Z-score giữ nguyên độ lệch; Box-Cox và Yeo-Johnson đưa skew về khoảng 0.1](images/b08_chuan_hoa/3.3_a.png)
*Hình: Population qua các phép biến đổi: Z-score giữ nguyên độ lệch; Box-Cox và Yeo-Johnson đưa skew về khoảng 0.1*

![Cột Fare có 15 vé giá 0 nên Box-Cox báo lỗi; Yeo-Johnson vẫn chạy và làm phân phối cân đối](images/b08_chuan_hoa/3.3_b.png)
*Hình: Cột Fare có 15 vé giá 0 nên Box-Cox báo lỗi; Yeo-Johnson vẫn chạy và làm phân phối cân đối*

---

## 4. Kỷ luật triển khai (The Golden Rules)

### 4.1. Quy tắc cách ly tập Train và Test

**✅ ĐÚNG:**

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # học mu và sigma từ Train
X_test_scaled  = scaler.transform(X_test)        # DÙNG LẠI mu và sigma của Train cho Test
```

**❌ SAI LẦM CHẾT NGƯỜI:**
- `scaler.fit_transform(X_test)`: áp đặt thống kê riêng của tập test.
- `scaler.fit_transform(X)` **trước khi** chia train/test: rò rỉ dữ liệu (data leakage).

**Ví dụ:** train = [5, 6, 7, 8, 9] (mean = 7), test = [7, 8, 9]

| Cách | Kết quả cho test |
|---|---|
| ✅ `transform(test)` | [0, 0.707, 1.414]: điểm 7 → 0 vì bằng mean của train |
| ❌ `fit_transform(test)` | [−1.225, 0, 1.225]: điểm 7 bị biến thành −1.225 |

![Quy trình đúng: fit trên tập train, dùng lại μ và σ đó để transform cả train lẫn test](images/b08_chuan_hoa/so_do_fit_transform.png)
*Hình: Quy trình đúng: fit trên tập train, dùng lại μ và σ đó để transform cả train lẫn test*

![Cùng điểm 7: transform(test) cho ra 0 như ở train; fit_transform(test) cho ra −1.22, sai lệch so với train](images/b08_chuan_hoa/4.1_a.png)
*Hình: Cùng điểm 7: transform(test) cho ra 0 như ở train; fit_transform(test) cho ra −1.22, sai lệch so với train*

### 4.2. Có nên scale cột nhị phân One-Hot (0/1)?

- **Thông thường: KHÔNG**, vì chúng đã nằm trong [0, 1].
- **Ngoại lệ: PCA.** Mọi cột phải cùng thang đo phương sai.

**Ví dụ Titanic** (cột `Age`, `Fare` và các cột One-Hot của `Pclass`, `Sex`):

| | PC1 giữ | Trọng số PC1 |
|---|---|---|
| Không scale | 93.6% | Gần như chỉ có `Fare` (1.0); các cột One-Hot ≈ 0 |
| Scale tất cả | 34.9% | Kết hợp `Pclass` (0.46–0.48), `Fare` (0.43), `Sex` (0.41) |

![PCA với cột One-Hot: không scale thì PC1 chỉ là Fare; scale tất cả thì PC1 kết hợp hạng vé, giới tính và giá vé](images/b08_chuan_hoa/4.2_a.png)
*Hình: PCA với cột One-Hot: không scale thì PC1 chỉ là Fare; scale tất cả thì PC1 kết hợp hạng vé, giới tính và giá vé*

---

## 5. Thực hành và trực quan hóa so sánh

### 5.1. So sánh 4 bộ scaler trên cùng một phân phối

Dữ liệu giả lập gồm 950 điểm phân phối chuẩn (μ = 50, σ = 10), cộng thêm **5% ngoại lai** (200 đến 400). Notebook vẽ boxplot và histogram cho mỗi bộ scaler.

| Bộ scaler | Độ trải của 950 điểm bình thường | Nhận xét |
|---|---|---|
| `MinMaxScaler` | 0.18 | Điểm bình thường bị nén sát 0 |
| `StandardScaler` | 1.18 | Bị ngoại lai kéo lệch, dồn quanh −0.2 |
| `RobustScaler` | 4.65 | Điểm bình thường trải đều quanh 0; ngoại lai bị đẩy ra xa (10 đến 24), dễ phát hiện |
| `PowerTransformer` | 10.66 | Kéo ngoại lai sát lại (≈ 3) nhưng **làm méo phần thân**: đuôi trái bị kéo dài đến −9. Power transform dành cho dữ liệu **lệch**, không phải để xử lý ngoại lai |

![Bốn bộ scaler trên dữ liệu chuẩn có 5% ngoại lai: boxplot (trên) và histogram tách điểm thường và ngoại lai (dưới)](images/b08_chuan_hoa/5.1_a.png)
*Hình: Bốn bộ scaler trên dữ liệu chuẩn có 5% ngoại lai: boxplot (trên) và histogram tách điểm thường và ngoại lai (dưới)*

### 5.2. Đo lường hiệu năng thuật toán

**a) KNN trên Wine (tập test 30%):**

| Cách | Độ chính xác |
|---|---|
| Không chuẩn hóa | 0.722 |
| `MinMaxScaler` | **1.000** |
| `StandardScaler` | **1.000** |
| `RobustScaler` | 0.981 |

**b) Linear Regression bằng Gradient Descent trên California Housing:**

| | Learning rate tối đa không phân kỳ | Số bước để MSE đạt mức tối ưu (sai số 1%) |
|---|---|---|
| Trước chuẩn hóa | 1e-9 (vì `Population` lên tới 35.682) | **Chưa hội tụ** sau 3.000 bước |
| Sau chuẩn hóa | 0.1 | **108** bước |

![KNN trên Wine: từ 0.72 lên 1.00 sau chuẩn hóa](images/b08_chuan_hoa/5.2_a.png)
*Hình: KNN trên Wine: từ 0.72 lên 1.00 sau chuẩn hóa*

![Gradient Descent trên California Housing: trước chuẩn hóa không hội tụ sau 3.000 bước; sau chuẩn hóa hội tụ sau 108 bước](images/b08_chuan_hoa/5.2_b.png)
*Hình: Gradient Descent trên California Housing: trước chuẩn hóa không hội tụ sau 3.000 bước; sau chuẩn hóa hội tụ sau 108 bước*

---

## 6. Mở rộng: chuẩn hóa trên từng loại dữ liệu

📓 *Notebook mục 6.*

### 6.1. Dữ liệu bảng: `ColumnTransformer` (Titanic)

Mỗi loại cột dùng một bộ biến đổi phù hợp:

| Cột | Đặc điểm | Xử lý |
|---|---|---|
| `Age` | Gần chuẩn | `StandardScaler` |
| `SibSp`, `Parch` | Số đếm, có ngoại lai | `RobustScaler` |
| `Fare` | Lệch phải nặng, có giá 0 | `PowerTransformer` (Yeo-Johnson) |
| `Pclass`, `Sex`, `Embarked` | Phân loại | `OneHotEncoder` (không scale) |

```python
from sklearn.compose import ColumnTransformer

tien_xu_ly = ColumnTransformer([
    ("chuan",  StandardScaler(),                       ["Age"]),
    ("robust", RobustScaler(),                         ["SibSp", "Parch"]),
    ("lech",   PowerTransformer(method="yeo-johnson"), ["Fare"]),
    ("onehot", OneHotEncoder(handle_unknown="ignore"), ["Pclass", "Sex", "Embarked"]),
])
mo_hinh = make_pipeline(tien_xu_ly, KNeighborsClassifier())
```

KNN: chỉ One-Hot, không scale = 0.705 → `ColumnTransformer` đa luồng = **0.818**

![Titanic: các cột số trước và sau ColumnTransformer (Z-score, Robust, Yeo-Johnson)](images/b08_chuan_hoa/6.1_a.png)
*Hình: Titanic: các cột số trước và sau ColumnTransformer (Z-score, Robust, Yeo-Johnson)*

### 6.2. Dữ liệu ảnh (Fashion-MNIST)

| Kỹ thuật | Khi nào dùng | Kết quả |
|---|---|---|
| Chia 255 (về [0, 1]) | Luôn luôn | Logistic Regression: 0.772 → **0.809** |
| Z-score theo **từng ảnh** | Ảnh có độ sáng khác nhau | KNN với ảnh sáng tối khác nhau: 0.748 → **0.797** (ảnh gốc: 0.795) |
| Mean/std theo kênh của ImageNet: mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225] | Bắt buộc khi dùng mô hình pretrained | |

![Fashion-MNIST: hàng trên là ảnh có độ sáng khác nhau; hàng dưới là sau Z-score theo từng ảnh, độ sáng đồng đều](images/b08_chuan_hoa/6.2_a.png)
*Hình: Fashion-MNIST: hàng trên là ảnh có độ sáng khác nhau; hàng dưới là sau Z-score theo từng ảnh, độ sáng đồng đều*

### 6.3. Dữ liệu văn bản (UIT-VSFC)

| Tầng | Kỹ thuật |
|---|---|
| Ký tự | Unicode NFC: trong Python, `"hòa" == "hòa"` có thể là **False** nếu một bên ở dạng NFC (3 ký tự), bên kia ở dạng NFD (4 ký tự). Thêm chữ thường, bỏ dấu câu |
| Vector | TF-IDF chuẩn hóa **L2**: mọi câu có độ dài vector bằng 1, câu dài không có lợi thế hơn |

KNN: TF-IDF không chuẩn hóa = 0.784 → chuẩn hóa L2 = **0.824**

![UIT-VSFC: không chuẩn hóa thì câu càng dài vector càng dài; chuẩn hóa L2 đưa mọi vector về độ dài 1](images/b08_chuan_hoa/6.3_a.png)
*Hình: UIT-VSFC: không chuẩn hóa thì câu càng dài vector càng dài; chuẩn hóa L2 đưa mọi vector về độ dài 1*

### 6.4. Dữ liệu âm thanh (Free Spoken Digit Dataset)

Chuẩn hóa đỉnh:

$$
x' = \frac{x}{\max |x|}
$$

Sáu người đọc cùng số "3" với độ to chênh nhau hơn 10 lần. Sau chuẩn hóa đỉnh, cả 6 đều có biên độ [−1, 1].

![Số "3" do 6 người đọc: trước chuẩn hóa độ to chênh hơn 10 lần; sau chuẩn hóa đỉnh, biên độ đồng đều](images/b08_chuan_hoa/6.4_a.png)
*Hình: Số "3" do 6 người đọc: trước chuẩn hóa độ to chênh hơn 10 lần; sau chuẩn hóa đỉnh, biên độ đồng đều*

### 6.5. Tín hiệu cảm biến (UCI HAR)

Z-score **theo từng kênh** (gia tốc kế x, y, z; con quay hồi chuyển x, y, z). Kênh `total_acc_x` bị trọng lực kéo lệch lên khoảng 0.8. Sau chuẩn hóa, mọi kênh đều quanh 0 với độ rộng như nhau.

![UCI HAR: trước chuẩn hóa, acc_x bị trọng lực kéo lệch; sau Z-score theo kênh, mọi kênh cùng tâm và độ rộng](images/b08_chuan_hoa/6.5_a.png)
*Hình: UCI HAR: trước chuẩn hóa, acc_x bị trọng lực kéo lệch; sau Z-score theo kênh, mọi kênh cùng tâm và độ rộng*

---

## 7. Tổng kết và bài tập

### 7.1. Bảng tra cứu nhanh

| Tình huống dữ liệu | Bộ scaler khuyên dùng |
|---|---|
| Dữ liệu có giới hạn cứng (ảnh 0–255, tỉ lệ) | `MinMaxScaler` |
| Dữ liệu xấp xỉ phân phối chuẩn, ít ngoại lai | `StandardScaler` |
| Dữ liệu chứa nhiều ngoại lai không thể xóa | `RobustScaler` |
| Dữ liệu lệch phải nặng (đuôi dài) | Log hoặc `PowerTransformer` |
| Mô hình là Random Forest / XGBoost | **Không cần scale** |
| Ảnh | Chia 255; mean/std theo kênh; Z-score từng ảnh |
| Văn bản | NFC, chữ thường; TF-IDF chuẩn hóa L2 |
| Âm thanh | Chuẩn hóa đỉnh hoặc RMS |
| Cảm biến nhiều kênh | Z-score theo từng kênh |

![Sơ đồ quyết định: chọn bộ scaler nào cho dữ liệu của bạn](images/b08_chuan_hoa/so_do_chon_scaler.png)
*Hình: Sơ đồ quyết định: chọn bộ scaler nào cho dữ liệu của bạn*

### 7.2. Bài tập về nhà

Trên bộ **California Housing**, viết code chuẩn hóa "đa luồng":
- Cột gần chuẩn (`HouseAge`, `Latitude`, `Longitude`) → `StandardScaler`
- Cột nhiều ngoại lai (`AveRooms`, `AveBedrms`, `AveOccup`) → `RobustScaler`
- Cột lệch nặng (`MedInc`, `Population`) → `PowerTransformer`
- Gom tất cả vào `ColumnTransformer`, ghép với `KNeighborsRegressor` trong một `Pipeline`
- So sánh R² của 3 cách: (1) không chuẩn hóa; (2) dùng `StandardScaler` cho mọi cột; (3) dùng `ColumnTransformer` đa luồng

*Notebook có sẵn khung code và bảng độ lệch (skewness) của từng cột để gợi ý.*

![Gợi ý cho bài tập: độ lệch của từng cột California Housing và scaler đề xuất](images/b08_chuan_hoa/7.2_bai_tap.png)
*Hình: Gợi ý cho bài tập: độ lệch của từng cột California Housing và scaler đề xuất*

---

## 8. Giải thích sâu hơn và quy trình triển khai hoàn chỉnh

### 8.1. Phân biệt ba việc thường bị gọi chung là “chuẩn hóa”

Trong thực tế, “chuẩn hóa dữ liệu” có thể chỉ ba thao tác khác nhau:

1. **Scaling theo thang đo:** dùng Min-Max, Z-score hoặc RobustScaler để các cột có độ lớn tương đương hơn.
2. **Biến đổi hình dạng phân phối:** dùng log, Box-Cox hoặc Yeo-Johnson để kéo đuôi dài, giảm độ lệch phải.
3. **Chuẩn hóa theo ngữ cảnh của dữ liệu:** ví dụ chia pixel cho 255, chuẩn hóa L2 vector TF-IDF, chuẩn hóa đỉnh của âm thanh hoặc Z-score riêng cho từng kênh cảm biến.

Ba việc này không thay thế hoàn toàn cho nhau. Ví dụ, StandardScaler có thể đưa trung bình về 0 nhưng không làm skewness 4,94 trở thành 0; ngược lại, log có thể sửa độ lệch nhưng chưa chắc đưa các cột khác về cùng thang đo. Vì vậy cần nhìn vào cả **thang đo**, **hình dạng phân phối** và **thuật toán** trước khi chọn phép biến đổi.

### 8.2. Quy trình ra quyết định theo từng cột

Có thể dùng quy trình sau khi gặp một bộ dữ liệu mới:

| Câu hỏi | Cách xử lý gợi ý |
|---|---|
| Cột có phải biến phân loại không? | Mã hóa One-Hot; thường không scale tiếp các cột 0/1 |
| Cột có giới hạn cứng như pixel 0–255 hay tỉ lệ phần trăm không? | Dùng Min-Max hoặc chia theo giới hạn đã biết |
| Cột gần phân phối chuẩn và ít ngoại lai không? | Dùng StandardScaler |
| Cột có nhiều ngoại lai không thể xóa không? | Dùng RobustScaler |
| Cột lệch phải nặng hoặc có đuôi dài không? | Dùng log hoặc PowerTransformer; kiểm tra điều kiện x > 0 của Box-Cox |
| Mô hình có dựa trên khoảng cách, tích vô hướng hoặc gradient không? | Thường cần scaling |
| Mô hình là cây quyết định hoặc rừng cây không? | Thường không cần scaling |

Đây là điểm khởi đầu, không phải quy tắc cứng. Cuối cùng vẫn cần đánh giá bằng cross-validation trên pipeline đúng cách.

### 8.3. Vì sao phải đặt scaler bên trong Pipeline?

Một pipeline gói cả bước học thống kê và mô hình vào cùng một quy trình. Khi dùng cross-validation, mỗi fold chỉ `fit` scaler trên phần train của fold đó, sau đó dùng cùng scaler để `transform` phần validation. Cách này ngăn thông tin của validation lọt vào bước tiền xử lý.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

mo_hinh = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5),
)
diem_cv = cross_val_score(mo_hinh, X, y, cv=5, scoring="accuracy")
print("Accuracy từng fold:", diem_cv)
print("Accuracy trung bình:", diem_cv.mean())
```

Nếu tự `fit_transform` toàn bộ `X` trước khi gọi `cross_val_score`, scaler đã nhìn thấy cả những mẫu sẽ đóng vai trò validation. Với một pipeline, việc fit và transform được thực hiện riêng trong từng fold, đúng với quy trình triển khai thực tế.

### 8.4. Kiểm tra sau khi biến đổi

Sau khi chọn scaler, không nên chỉ nhìn vào vài dòng đầu tiên. Cần kiểm tra:

- `mean`, `std`, median và IQR của từng cột sau biến đổi;
- min/max để phát hiện giá trị bất thường hoặc sai kiểu dữ liệu;
- skewness trước và sau nếu mục tiêu là sửa độ lệch;
- histogram hoặc boxplot để xem ngoại lai bị nén, giữ nguyên hay bị đẩy xa;
- điểm cross-validation của chính mô hình cần triển khai.

Một phép biến đổi có thể làm phân phối “đẹp” hơn nhưng không nhất thiết làm mô hình tốt hơn. Ngược lại, với mô hình cây, việc scale có thể gần như không thay đổi kết quả nhưng vẫn làm pipeline phức tạp hơn.

### 8.5. Bài tập củng cố có hướng dẫn

Trên California Housing, hãy lập một bảng gồm các cột: tên cột, skewness, scaler đề xuất, lý do và R² sau cross-validation. So sánh ba pipeline:

1. Không biến đổi dữ liệu.
2. `StandardScaler` cho tất cả cột.
3. `ColumnTransformer` đa luồng: StandardScaler cho cột gần chuẩn, RobustScaler cho cột có ngoại lai và Yeo-Johnson cho cột lệch nặng.

Khi kết luận, không chỉ ghi pipeline nào có R² cao nhất. Hãy giải thích vì sao một cột được xem là lệch, vì sao ngoại lai ảnh hưởng đến KNN, và vì sao thống kê của test không được dùng để `fit` scaler.
