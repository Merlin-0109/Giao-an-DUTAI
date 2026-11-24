# Bài 09: Kỹ thuật Tạo Đặc trưng (Feature Engineering)

- **Thời lượng:** 3.5 giờ (lý thuyết 30%, thực hành 70%)
- **Notebook thực hành:** `Feature_engineering.ipynb` (dữ liệu trong thư mục `data/`)
- **Mục tiêu:** lĩnh hội "nghệ thuật" quyết định thắng bại của một bài toán ML thực tế; nắm vững các kỹ thuật tạo đặc trưng tương tác toán học, đặc trưng thời gian, đặc trưng văn bản cơ bản và gom nhóm tổng hợp (Groupby Aggregations).

| Bộ dữ liệu | Dùng cho |
|---|---|
| Telco Churn (7.043 khách hàng nhà mạng) | Phương pháp đặt giả thuyết; bài tập về nhà |
| California Housing (20.640 khu dân cư) | Tỉ lệ, tương tác, đa thức |
| Bike Sharing (lượt thuê xe đạp mỗi giờ) | Đặc trưng thời gian |
| Online Retail (hơn 540.000 giao dịch) | Groupby, RFM |
| SMS Spam (5.574 tin nhắn) | Đặc trưng văn bản, regex |
| Titanic | Thực hành tổng hợp |
| UIT-VSFC, Fashion-MNIST, FSDD | Mở rộng: văn bản, ảnh, âm thanh |

---

## 1. Vị thế cốt lõi của Feature Engineering

### 1.1. Khái niệm

**Feature Engineering** là quá trình dùng **tri thức chuyên môn** (domain knowledge) và sự thấu hiểu dữ liệu để biến đổi, kết hợp hoặc tạo ra các đặc trưng mới từ thuộc tính thô ban đầu.

**Mục đích:** giúp thuật toán dễ dàng nắm bắt các quy luật phi tuyến phức tạp tiềm ẩn trong dữ liệu.

![Bản đồ các nhóm kỹ thuật tạo đặc trưng trong bài](images/b09_feature_engineering/so_do_tong_quan.png)
*Hình: Bản đồ các nhóm kỹ thuật tạo đặc trưng trong bài*

### 1.2. Câu nói kinh điển của Andrew Ng

> *"Coming up with features is difficult, time-consuming, requires expert knowledge. 'Applied machine learning' is basically feature engineering."*

Khác biệt giữa một Data Scientist nghiệp dư và một chuyên gia không nằm ở việc gọi XGBoost hay Deep Learning, mà nằm ở tư duy tạo ra những đặc trưng mang tính đột phá.

### 1.3. Phương pháp luận: đặt giả thuyết nghiệp vụ (Hypothesis-Driven Engineering)

Không tạo đặc trưng bừa bãi. Quy trình:

**Đặt câu hỏi nghiệp vụ → Đưa ra giả thuyết → Xây dựng công thức đặc trưng → Kiểm chứng hiệu năng mô hình**

**Ví dụ ngân hàng:** "Người vay có trả được nợ hay không phụ thuộc vào số tiền phải trả hằng tháng **so với** thu nhập thực tế" → đặc trưng **Tỉ lệ Nợ/Thu nhập** (Debt-to-Income Ratio).

**Ví dụ trong notebook (Telco Churn):**
- **Giả thuyết:** khách hàng mới chưa gắn bó nên dễ rời bỏ hơn.
- **Đặc trưng:** nhóm thâm niên (`tenure`).
- **Kiểm chứng:**

| Thâm niên | 0–6 tháng | 7–12 tháng | 1–2 năm | 2–4 năm | 4–6 năm |
|---|---|---|---|---|---|
| Tỉ lệ rời bỏ | **53%** | 36% | 29% | 20% | **10%** |

✅ Giả thuyết đúng: khách dưới 6 tháng có tỉ lệ rời bỏ cao gấp 5 lần khách trên 4 năm.

![Quy trình 4 bước: câu hỏi nghiệp vụ → giả thuyết → công thức đặc trưng → kiểm chứng](images/b09_feature_engineering/so_do_gia_thuyet.png)
*Hình: Quy trình 4 bước: câu hỏi nghiệp vụ → giả thuyết → công thức đặc trưng → kiểm chứng*

![Telco: tỉ lệ rời bỏ giảm dần theo thâm niên, xác nhận giả thuyết "khách mới dễ rời bỏ"](images/b09_feature_engineering/1.3_a.png)
*Hình: Telco: tỉ lệ rời bỏ giảm dần theo thâm niên, xác nhận giả thuyết "khách mới dễ rời bỏ"*

---

## 2. Kỹ thuật tạo đặc trưng toán học và tương tác

### 2.1. Phép toán tỉ lệ (Ratios)

Giúp chuẩn hóa thông tin theo một đại lượng tham chiếu.

| Lĩnh vực | Đặc trưng | Ý nghĩa |
|---|---|---|
| Bất động sản | Phòng ngủ / Tổng số phòng | Thông thoáng hay chật chội |
| Bất động sản | Giá / Diện tích | Giá mỗi m² |
| Thương mại điện tử | Clicks / Impressions (CTR) | Tỉ lệ nhấp chuột |
| Thương mại điện tử | Returns / Orders | Tỉ lệ hoàn hàng |

**Ví dụ California Housing:**

```python
X["ty_le_phong_ngu"] = X["AveBedrms"] / X["AveRooms"]
X["phong_moi_nguoi"] = X["AveRooms"] / X["AveOccup"]
X["so_ho"]           = X["Population"] / X["AveOccup"]
```

Số phòng ngủ đứng riêng gần như không liên quan đến giá (tương quan −0.05). Nhưng **tỉ lệ** phòng ngủ trên tổng số phòng có tương quan **−0.26**: nhà chật chội thường rẻ hơn.

![Số phòng ngủ đứng riêng gần như không liên quan đến giá (r = −0.05); tỉ lệ phòng ngủ trên tổng phòng thì có (r = −0.26)](images/b09_feature_engineering/2.1_a.png)
*Hình: Số phòng ngủ đứng riêng gần như không liên quan đến giá (r = −0.05); tỉ lệ phòng ngủ trên tổng phòng thì có (r = −0.26)*

### 2.2. Phép hiệu (Differences) và phần trăm thay đổi

| Đặc trưng | Công thức | Phát hiện |
|---|---|---|
| Lợi nhuận | Giá bán − Giá vốn | Âm: đang bán lỗ |
| Hạn mức còn lại | Hạn mức tín dụng − Số dư nợ | Gần 0: rủi ro tín dụng |
| Số ngày trễ | Ngày giao thực tế − Ngày giao dự kiến | Lớn hơn 0: giao hàng trễ |
| % thay đổi giá | (Giá mới − Giá cũ) / Giá cũ × 100 | Tăng hoặc giảm giá đột ngột |

```python
df["loi_nhuan"]   = df["gia_ban"] - df["gia_von"]
df["so_ngay_tre"] = (df["ngay_thuc_te"] - df["ngay_du_kien"]).dt.days
```

![Đặc trưng hiệu: màu đỏ là các đơn cần chú ý (bán lỗ, gần hết hạn mức, giao trễ)](images/b09_feature_engineering/2.2_a.png)
*Hình: Đặc trưng hiệu: màu đỏ là các đơn cần chú ý (bán lỗ, gần hết hạn mức, giao trễ)*

### 2.3. Phép tích và đa thức bậc cao (Polynomial Interactions)

Tích của 2 biến thể hiện **tương tác**: diện tích = dài × rộng; khối lượng công việc = số nhân sự × số giờ làm.

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_poly = poly.fit_transform(X)        # thêm tích của mọi cặp cột
poly.get_feature_names_out()          # ví dụ: ["dai", "rong", "so_tang", "dai rong", "dai so_tang", "rong so_tang"]
```

> ⚠️ **Phải xử lý ngoại lai trước khi nhân.** `AveOccup` có giá trị lên tới 1.243 người/hộ. Khi nhân các cột, ngoại lai bị khuếch đại: tạo tương tác trên dữ liệu **thô** cho R² = 0.482, **còn tệ hơn** mô hình gốc (0.593). Phải lấy log trước (xem Bài 08).

![PolynomialFeatures: tạo tương tác trên dữ liệu thô làm mô hình tệ hơn; lấy log trước rồi mới tạo tương tác thì tốt nhất](images/b09_feature_engineering/2.3_a.png)
*Hình: PolynomialFeatures: tạo tương tác trên dữ liệu thô làm mô hình tệ hơn; lấy log trước rồi mới tạo tương tác thì tốt nhất*

### 2.4. Phân nhóm dữ liệu số (Binning / Discretization)

Biến đổi biến liên tục thành nhóm theo ý nghĩa nghiệp vụ. Ví dụ: tuổi → thế hệ Gen Z (< 25), Millennials (25–40), Gen X (41–55), Boomers (> 55).

| Hàm | Cách chia | Kết quả |
|---|---|---|
| `pd.cut()` | Theo ngưỡng do mình đặt | Các nhóm có số lượng khác nhau |
| `pd.qcut()` | Theo phân vị | Các nhóm có số lượng bằng nhau |

```python
nhom_tuoi = pd.cut(df["Age"], bins=[0, 12, 18, 35, 60, 100],
                   labels=["Trẻ em", "Thiếu niên", "Thanh niên", "Trung niên", "Cao tuổi"])
nhom_4 = pd.qcut(df["Age"], q=4)      # 4 nhóm, mỗi nhóm khoảng 25%
```

Trên Titanic, nhóm **trẻ em** có tỉ lệ sống sót vượt trội. Quan hệ giữa tuổi và tỉ lệ sống sót không phải đường thẳng, nên gộp nhóm giúp mô hình tuyến tính nắm được điều này.

![pd.cut (theo ngưỡng) và pd.qcut (theo phân vị); tỉ lệ sống sót theo nhóm tuổi trên Titanic](images/b09_feature_engineering/2.4_a.png)
*Hình: pd.cut (theo ngưỡng) và pd.qcut (theo phân vị); tỉ lệ sống sót theo nhóm tuổi trên Titanic*

### 2.5. Kết quả trên California Housing

| Bước | R² (hồi quy tuyến tính) |
|---|---|
| 1. Gốc: 8 cột | 0.593 |
| 2. + 3 đặc trưng tỉ lệ | 0.617 |
| 3. + log cho các cột lệch | 0.663 |
| 4. + tương tác bậc 2 (66 cột) | **0.717** |

![California Housing: R² sau từng bước tạo đặc trưng](images/b09_feature_engineering/2.5_a.png)
*Hình: California Housing: R² sau từng bước tạo đặc trưng*

---

## 3. Đặc trưng thời gian (Temporal Engineering)

### 3.1. Bóc tách thành phần thời gian

Từ một cột `timestamp` (ví dụ `2026-11-01 14:30:00`):

```python
df["year"]        = df["ts"].dt.year
df["month"]       = df["ts"].dt.month
df["day"]         = df["ts"].dt.day
df["hour"]        = df["ts"].dt.hour
df["minute"]      = df["ts"].dt.minute
df["day_of_week"] = df["ts"].dt.dayofweek     # 0 = thứ Hai, 6 = Chủ nhật
df["quarter"]     = df["ts"].dt.quarter       # quý 1, 2, 3, 4
```

![Lượt thuê xe trung bình theo giờ, thứ, tháng, quý: mỗi thành phần thời gian mang một kiểu thông tin](images/b09_feature_engineering/3.1_a.png)
*Hình: Lượt thuê xe trung bình theo giờ, thứ, tháng, quý: mỗi thành phần thời gian mang một kiểu thông tin*

### 3.2. Cờ báo trạng thái thời gian (Boolean Flags)

| Cờ | Ý nghĩa nghiệp vụ |
|---|---|
| `is_weekend` | Cuối tuần: hành vi mua sắm, giải trí tăng |
| `is_month_start` / `is_month_end` | Nhận lương, chốt doanh số |
| `is_holiday` | Lễ, tết |
| `is_night_time` | 1h đến 5h sáng: giao dịch có rủi ro gian lận cao |
| `is_rush_hour` | Giờ cao điểm đi làm |

```python
df["is_weekend"]    = (df["day_of_week"] >= 5).astype(int)
df["is_month_end"]  = df["ts"].dt.is_month_end.astype(int)
df["is_night_time"] = df["hour"].between(1, 5).astype(int)
```

Trên Bike Sharing: giờ cao điểm có lượt thuê trung bình **365**, giờ thường chỉ 154; ban đêm (1h–5h) chỉ khoảng **19**.

![Lượt thuê trung bình khi cờ = 0 (xám) và cờ = 1 (xanh): giờ cao điểm gấp đôi, ban đêm gần như bằng 0](images/b09_feature_engineering/3.2_a.png)
*Hình: Lượt thuê trung bình khi cờ = 0 (xám) và cờ = 1 (xanh): giờ cao điểm gấp đôi, ban đêm gần như bằng 0*

### 3.3. Thời gian tương đối (Elapsed Time)

| Đặc trưng | Ý nghĩa |
|---|---|
| `days_since_account_created` | Thâm niên tài khoản |
| `days_since_last_purchase` | Bao lâu khách chưa quay lại (chính là R trong RFM) |
| `days_until_card_expires` | Còn bao lâu thẻ hết hạn |

```python
df["days_since_launch"] = (df["ts"] - df["ts"].min()).dt.days
```

![Tổng lượt thuê mỗi ngày theo số ngày kể từ khi ra mắt: xu hướng tăng và tính mùa vụ](images/b09_feature_engineering/3.3_a.png)
*Hình: Tổng lượt thuê mỗi ngày theo số ngày kể từ khi ra mắt: xu hướng tăng và tính mùa vụ*

### 3.4. Kết quả trên Bike Sharing

| Bước | R² |
|---|---|
| 1. Chỉ thời tiết | 0.261 |
| 2. + thành phần thời gian | 0.394 |
| 3. + cờ trạng thái | **0.590** |
| 4. + thời gian tương đối | 0.591 (không giúp thêm vì `year` đã chứa thông tin xu hướng) |
| 5. + giờ One-Hot × cuối tuần (mở rộng) | **0.788** |

**Mở rộng: mã hóa chu kỳ.** "Giờ" có tính chu kỳ (23h liền 0h). Có thể mã hóa bằng sin/cos:

$$
h_{sin} = \sin\left(\frac{2\pi h}{24}\right), \qquad h_{cos} = \cos\left(\frac{2\pi h}{24}\right)
$$

| Cách biểu diễn giờ | R² |
|---|---|
| Số thô (0–23) | 0.336 |
| sin/cos | 0.424 |
| One-Hot (24 cột) | 0.606 |

![Bike Sharing: R² sau từng nhóm đặc trưng thời gian](images/b09_feature_engineering/3.3_b.png)
*Hình: Bike Sharing: R² sau từng nhóm đặc trưng thời gian*

![Mã hóa sin/cos đặt 23h sát 0h; ngày thường có 2 đỉnh còn cuối tuần có 1 đỉnh (tương tác)](images/b09_feature_engineering/3.4_a.png)
*Hình: Mã hóa sin/cos đặt 23h sát 0h; ngày thường có 2 đỉnh còn cuối tuần có 1 đỉnh (tương tác)*

---

## 4. Gom nhóm và tổng hợp nâng cao (Groupby Aggregations)

### 4.1. Đặc trưng bối cảnh nhóm (Contextual Features)

Giao dịch 20 triệu đồng là lớn hay nhỏ? Với **sinh viên**: cực kỳ bất thường. Với **doanh nghiệp**: rất bình thường. Giá trị của một hành động chỉ có ý nghĩa khi so với **bối cảnh nhóm** của đối tượng.

**Công thức:**

$$
\text{Spend Ratio} = \frac{\text{Giao dịch hiện tại}}{\text{Chi tiêu trung bình của chính khách hàng đó}}
$$

```python
hoa_don["user_mean_spend"] = hoa_don.groupby("CustomerID")["tong_tien"].transform("mean")
hoa_don["spend_ratio"] = hoa_don["tong_tien"] / hoa_don["user_mean_spend"]
```

| Hàm | Kết quả |
|---|---|
| `groupby(...).agg(...)` | Mỗi nhóm **một dòng** (bảng tổng hợp) |
| `groupby(...).transform(...)` | **Giữ nguyên số dòng**; mỗi dòng nhận giá trị của nhóm mình |

Trên Online Retail, hóa đơn bất thường nhất có `spend_ratio` khoảng 12.6, tức là gấp 12 lần mức chi tiêu thường ngày của chính khách hàng đó.

![Giá trị hóa đơn tuyệt đối (trái) và spend_ratio so với chính khách hàng đó (phải): dễ thấy hóa đơn bất thường](images/b09_feature_engineering/4.1_a.png)
*Hình: Giá trị hóa đơn tuyệt đối (trái) và spend_ratio so với chính khách hàng đó (phải): dễ thấy hóa đơn bất thường*

### 4.2. Khung phân tích RFM

| Chỉ số | Ý nghĩa |
|---|---|
| **R**ecency | Số ngày từ giao dịch cuối đến ngày khảo sát |
| **F**requency | Số lần mua hàng |
| **M**onetary | Tổng số tiền đã chi |

```python
rfm = gd.groupby("CustomerID").agg(
    R=("InvoiceDate", lambda ngay: (ngay_khao_sat - ngay.max()).days),
    F=("InvoiceNo", "nunique"),
    M=("thanh_tien", "sum"),
)
```

**Chấm điểm 1 đến 4** theo phân vị (`pd.qcut`), rồi phân nhóm:

| Nhóm | Điều kiện | Số khách | % doanh thu |
|---|---|---|---|
| VIP | R ≥ 3, F ≥ 3, M ≥ 3 | 1.314 (30%) | **72.9%** |
| Sắp rời bỏ | R ≤ 2, F ≥ 3 | 655 | 11.8% |
| Thông thường | Còn lại | 1.393 | 10.1% |
| Ngủ đông | R = 1, F ≤ 2 | 904 | 4.9% |
| Khách mới | R = 4, F = 1 | 72 | 0.3% |

**Ứng dụng:** nhóm VIP cần chăm sóc đặc biệt. Nhóm **Sắp rời bỏ** (từng mua nhiều nhưng lâu không quay lại, trung bình 118 ngày) cần chiến dịch giữ chân **trước khi** thành khách ngủ đông.

![RFM: mỗi chấm là một khách hàng; nhóm VIP (30% số khách) đóng góp 73% doanh thu](images/b09_feature_engineering/4.2_a.png)
*Hình: RFM: mỗi chấm là một khách hàng; nhóm VIP (30% số khách) đóng góp 73% doanh thu*

---

## 5. Đặc trưng văn bản cơ bản

### 5.1. Các chỉ số thống kê cấu trúc văn bản

| Đặc trưng | Ý nghĩa | Trung vị: ham | Trung vị: spam |
|---|---|---|---|
| `text_length` | Tổng số ký tự | 52 | **149** |
| `word_count` | Tổng số từ | 11 | **25** |
| `uppercase_ratio` | Tỉ lệ chữ in hoa (spam, giận dữ) | 0.05 | **0.15** |
| `punctuation_count` | Số dấu `!` và `?` | 0 | **1** |
| `digit_count` | Số chữ số (số điện thoại, giá tiền) | 0 | **16** |

```python
df["text_length"]       = df["text"].str.len()
df["word_count"]        = df["text"].str.split().str.len()
df["punctuation_count"] = df["text"].str.count(r"[!?]")
df["digit_count"]       = df["text"].str.count(r"\d")
```

| Mô hình | Độ chính xác | F1 (spam) |
|---|---|---|
| Đoán tất cả là "ham" | 0.866 | 0 |
| 5 đặc trưng thống kê | 0.969 | 0.875 |
| + 2 đặc trưng regex (có số điện thoại, có link) | **0.972** | **0.890** |

> ⚠️ 87% tin nhắn là "ham", nên chỉ nhìn độ chính xác sẽ bị đánh lừa. Phải xem thêm F1 của lớp spam.

![SMS: tin spam dài hơn, nhiều chữ hoa, nhiều dấu chấm than và chữ số hơn tin bình thường](images/b09_feature_engineering/5.1_a.png)
*Hình: SMS: tin spam dài hơn, nhiều chữ hoa, nhiều dấu chấm than và chữ số hơn tin bình thường*

### 5.2. Trích xuất thực thể bằng biểu thức chính quy (Regex)

| Thông tin | Regex | Ví dụ |
|---|---|---|
| Danh xưng từ họ tên | `,\s*([^\.]+)\.` | "Braund, **Mr**. Owen Harris" → Mr |
| Tên miền email | `@(.+)$` | "binh@**dut.udn.vn**" → dut.udn.vn → Giáo dục |
| Đầu số điện thoại | `^(0\d{2})` | "**098**7654321" → 098 → Viettel |
| Có số điện thoại | `\d{10,11}` | 54% tin spam có, 0% tin ham có |
| Có đường link | `http\|www\.` | 14% tin spam có, 0% tin ham có |

```python
df["Title"]    = df["Name"].str.extract(r",\s*([^\.]+)\.")[0]
df["ten_mien"] = df["email"].str.extract(r"@(.+)$")[0]
df["dau_so"]   = df["so_dt"].str.replace(r"\D", "", regex=True).str.extract(r"^(0\d{2})")[0]
```

![Đặc trưng regex: 54% tin spam chứa số điện thoại, 14% chứa link; tin bình thường thì không có](images/b09_feature_engineering/5.2_a.png)
*Hình: Đặc trưng regex: 54% tin spam chứa số điện thoại, 14% chứa link; tin bình thường thì không có*

---

## 6. Thực hành và thử thách Kaggle

### 6.1. Case study Titanic: khai phóng sức mạnh Feature Engineering

| Bước | Đặc trưng | Giả thuyết | Độ chính xác |
|---|---|---|---|
| 0 | Baseline: 5 cột số (`Pclass`, `Age`, `SibSp`, `Parch`, `Fare`) | | 0.697 |
| | + `Sex` (0/1) | Phụ nữ được ưu tiên | 0.786 |
| 1 | + `Title` từ `Name` | Danh xưng → tuổi, địa vị | **0.817** |
| 2 | + `Family_Size = SibSp + Parch + 1` | Đi cùng gia đình | 0.817 |
| 3 | + `Is_Alone = (Family_Size == 1)` | Người đi một mình | 0.818 |
| 4 | + `Deck` = chữ cái đầu của `Cabin` | Tầng boong càng cao càng gần xuồng | 0.816 |
| 5 | + `Fare_Per_Person = Fare / Family_Size` | Giá vé thực mỗi người | 0.817 |

Logistic Regression, cross-validation 5-fold. Độ chính xác **tăng từ khoảng 70% lên khoảng 82%** nhờ Feature Engineering.

**Nhận xét:**
- `Sex` và `Title` tạo bước nhảy lớn nhất ("phụ nữ và trẻ em lên xuồng trước").
- Các đặc trưng còn lại gần như không thêm gì, vì thông tin **đã có một phần** ở cột khác (`Family_Size` từ `SibSp`/`Parch`; `Deck` liên quan chặt với `Pclass`). Đặc trưng mới phải mang **thông tin mới**.

![Titanic: độ chính xác sau từng đặc trưng mới (Logistic Regression, cross-validation 5-fold)](images/b09_feature_engineering/6.1_a.png)
*Hình: Titanic: độ chính xác sau từng đặc trưng mới (Logistic Regression, cross-validation 5-fold)*

![Tỉ lệ sống sót theo Title, Family_Size và Deck](images/b09_feature_engineering/6.1_b.png)
*Hình: Tỉ lệ sống sót theo Title, Family_Size và Deck*

### 6.2. Bài tập về nhà: Telco Churn

- **Dữ liệu:** `data/telco_churn.csv`, gồm 7.043 khách hàng, 21 cột, tỉ lệ rời bỏ 26.5%.
- **Yêu cầu:**
  1. Đặt ra ít nhất **5 giả thuyết nghiệp vụ**.
  2. Tạo tối thiểu **8 đặc trưng mới**.
  3. Chứng minh các đặc trưng mới cải thiện hiệu năng so với dữ liệu gốc. Baseline với 4 cột số có ROC-AUC = **0.8125**.
- **Gợi ý giả thuyết:** khách dùng nhiều dịch vụ khó rời bỏ hơn; khách hợp đồng theo tháng dễ rời bỏ; khách trả cước cao so với số dịch vụ dễ bất mãn; khách thanh toán bằng electronic check dễ rời bỏ…

![Gợi ý giả thuyết cho bài tập Telco: tỉ lệ rời bỏ theo loại hợp đồng, cách thanh toán, dịch vụ internet](images/b09_feature_engineering/6.2_a.png)
*Hình: Gợi ý giả thuyết cho bài tập Telco: tỉ lệ rời bỏ theo loại hợp đồng, cách thanh toán, dịch vụ internet*

---

## 7. Mở rộng: tạo đặc trưng cho các loại dữ liệu khác

📓 *Notebook mục 7.*

### 7.1. Văn bản: vector hóa (UIT-VSFC)

| Cách | Mỗi ô chứa | Số cột | Độ chính xác |
|---|---|---|---|
| Bag-of-Words | Số lần xuất hiện | 2.137 | 0.894 |
| TF-IDF | Tần suất × độ hiếm | 2.137 | 0.901 |
| TF-IDF + bigram | Thêm cặp từ ("không hay") | 26.852 | 0.905 |
| TF-IDF + bigram, `min_df=2` | Bỏ cụm quá hiếm | 10.055 | **0.907** |

$$
\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\frac{N}{\text{DF}(t)}
$$

![UIT-VSFC: độ chính xác của các cách vector hóa văn bản](images/b09_feature_engineering/7.1_a.png)
*Hình: UIT-VSFC: độ chính xác của các cách vector hóa văn bản*

### 7.2. Ảnh (Fashion-MNIST)

| Đặc trưng | Số chiều | KNN |
|---|---|---|
| Tự thiết kế (độ sáng, diện tích, chiều rộng, chiều cao, nửa trên/dưới) | 6 | 0.655 |
| PCA | 10 | 0.763 |
| PCA | 30 | 0.802 |
| PCA | 50 | **0.805** |
| Pixel thô | 784 | 0.795 |

Chỉ 6 con số tự thiết kế đã gấp 6.5 lần đoán ngẫu nhiên (0.10). PCA với 50 thành phần tốt ngang 784 pixel.

![Fashion-MNIST: chiều rộng và chiều cao vật thể đã phân biệt rõ quần, túi, dép, giày](images/b09_feature_engineering/7.2_a.png)
*Hình: Fashion-MNIST: chiều rộng và chiều cao vật thể đã phân biệt rõ quần, túi, dép, giày*

![Fashion-MNIST: đặc trưng tự thiết kế, PCA và pixel thô](images/b09_feature_engineering/7.2_b.png)
*Hình: Fashion-MNIST: đặc trưng tự thiết kế, PCA và pixel thô*

### 7.3. Âm thanh / tín hiệu (FSDD)

| Đặc trưng | Cách tính |
|---|---|
| Thời lượng | số điểm / tần số lấy mẫu |
| RMS | √(mean(x²)) |
| ZCR | Tỉ lệ số lần tín hiệu đổi dấu |
| Tần số chính | Tần số có năng lượng lớn nhất (FFT) |
| Trọng tâm phổ | Trung bình có trọng số của các tần số |

Chỉ 5 con số mỗi file: nhận diện người nói đạt **0.540** (ngẫu nhiên: 0.167); nhận diện chữ số đạt **0.521** (ngẫu nhiên: 0.100).

![FSDD: thời lượng, ZCR và trọng tâm phổ khác nhau giữa 6 người nói](images/b09_feature_engineering/7.3_a.png)
*Hình: FSDD: thời lượng, ZCR và trọng tâm phổ khác nhau giữa 6 người nói*

---

## 8. Tổng kết

| Nhóm kỹ thuật | Kết quả trong notebook |
|---|---|
| Tỉ lệ, hiệu, tích, đa thức | California: R² từ 0.59 lên 0.72 |
| Gộp nhóm | Trẻ em Titanic có tỉ lệ sống sót vượt trội |
| Thời gian (thành phần, cờ, tương đối, chu kỳ) | Bike Sharing: R² từ 0.26 lên 0.79 |
| Groupby (bối cảnh, RFM) | 30% khách VIP đóng góp 73% doanh thu |
| Văn bản cơ bản và regex | SMS Spam: F1 = 0.89 chỉ với 7 con số |
| Titanic tổng hợp | Độ chính xác từ 0.70 lên 0.82 |

**Ghi nhớ:**
1. Luôn bắt đầu từ **giả thuyết nghiệp vụ**.
2. Đặc trưng mới phải mang **thông tin mới**.
3. **Xử lý ngoại lai** trước khi nhân, chia các cột.
4. Luôn **đo trước và sau** khi thêm đặc trưng.

---

## 9. Quy trình tạo đặc trưng có kiểm soát

### 9.1. Từ câu hỏi nghiệp vụ đến cột dữ liệu

Một đặc trưng tốt không bắt đầu từ phép toán, mà bắt đầu từ câu hỏi: **mô hình cần biết điều gì để đưa ra dự đoán?** Có thể triển khai theo năm bước:

1. **Xác định mục tiêu và thời điểm dự đoán.** Ví dụ: dự đoán khách hàng sẽ rời bỏ trong tháng tới hay phân loại một tin nhắn ngay khi nhận được.
2. **Liệt kê thông tin có thể biết tại thời điểm dự đoán.** Không dùng dữ liệu chỉ xuất hiện sau kết quả, vì đó là rò rỉ dữ liệu.
3. **Đặt giả thuyết nghiệp vụ.** Ví dụ khách hàng có thâm niên thấp dễ rời bỏ, hoặc một hóa đơn lớn bất thường so với lịch sử của chính khách hàng.
4. **Viết công thức và xác định đơn vị.** Ghi rõ tử số, mẫu số, mốc thời gian, cách xử lý số 0 và giá trị thiếu.
5. **Đánh giá riêng hiệu quả của đặc trưng.** So sánh baseline với mô hình có thêm đặc trưng bằng cùng cách chia dữ liệu và cùng thước đo.

Quy trình này giúp phân biệt một đặc trưng có ý nghĩa với một cột chỉ tình cờ tương quan với nhãn trong tập huấn luyện.

### 9.2. Các lỗi thường gặp khi tạo đặc trưng

| Lỗi | Ví dụ | Cách phòng tránh |
|---|---|---|
| Chia cho 0 | `doanh_thu / so_don = ...` khi số đơn bằng 0 | Quy định giá trị thay thế, thêm cờ `so_don_bang_0`, hoặc xử lý trước khi chia |
| Dùng thông tin tương lai | Dùng tổng chi tiêu cả năm để dự đoán rời bỏ ở tháng thứ ba | Chỉ tổng hợp dữ liệu có trước thời điểm dự đoán |
| Ngoại lai bị khuếch đại | Nhân `AveOccup` bất thường với nhiều cột | Kiểm tra phân phối, lấy log hoặc xử lý ngoại lai trước |
| Nhóm có thứ tự sai | Tính `days_since_last_purchase` với mốc khảo sát khác nhau | Cố định mốc thời gian và kiểm tra dấu của phép trừ |
| Đánh giá bằng một thước đo | Accuracy cao do lớp đa số | Dùng thêm F1, precision, recall hoặc ROC-AUC phù hợp |
| Tạo quá nhiều cột không có giả thuyết | Thêm mọi tích và mọi biến đổi có thể | Giữ lại đặc trưng có lý do nghiệp vụ và kiểm chứng được |

### 9.3. Đặc trưng tỉ lệ, hiệu và thời gian cần có ngữ cảnh

Một tỉ lệ không tự động tốt hơn biến gốc. Tỉ lệ `Fare / Family_Size` có ý nghĩa vì nó gần với giá vé thực mỗi người; `spend_ratio` có ý nghĩa vì mẫu số là mức chi tiêu trung bình của đúng khách hàng. Nếu mẫu số không cùng ngữ cảnh, tỉ lệ có thể khó giải thích hoặc tạo nhiễu.

Tương tự, phép hiệu chỉ hữu ích khi hai đại lượng cùng đơn vị và có quan hệ rõ ràng: giá bán trừ giá vốn, ngày giao thực tế trừ ngày dự kiến, hoặc hạn mức trừ dư nợ. Khi tạo đặc trưng thời gian, cần ghi rõ mốc tham chiếu: “số ngày kể từ khi ra mắt” khác với “số ngày kể từ lần mua cuối”.

### 9.4. Đặc trưng chu kỳ và biến phân loại thời gian

Giờ, ngày trong tuần và tháng có thể được biểu diễn theo nhiều cách:

- **Số nguyên thô:** ít cột nhưng giả định khoảng cách 23–0 rất lớn.
- **One-Hot:** không áp đặt quan hệ tuyến tính giữa các giờ, nhưng tạo nhiều cột.
- **Sin/cos:** giữ tính liên tục và vòng lặp của chu kỳ, phù hợp khi mô hình cần một biểu diễn gọn.

Không có cách nào luôn tốt nhất. Notebook cho thấy One-Hot của `hour` có thể đạt R² cao hơn sin/cos trên Bike Sharing, nhưng đổi lại có 24 cột và thường cần xem xét thêm tương tác với `is_weekend`.

### 9.5. Kiểm tra rò rỉ trong Groupby và RFM

Khi tạo thống kê nhóm, cần hỏi: **tại thời điểm dự đoán, ta đã biết toàn bộ nhóm hay chưa?** Nếu dùng trung bình chi tiêu được tính từ cả những giao dịch xảy ra sau thời điểm dự đoán, `spend_ratio` đã nhìn thấy tương lai. Với RFM, mốc khảo sát phải được cố định; Recency phải tính từ giao dịch cuối **trước** mốc đó.

Một cách an toàn là chia dữ liệu theo thời gian trước, sau đó tính các thống kê nhóm trên phần lịch sử của tập train và áp dụng quy tắc tương ứng cho validation/test. Với dữ liệu không có trật tự thời gian, vẫn phải bảo đảm mọi bước học thống kê được đặt trong pipeline hoặc được fit riêng trên train.

### 9.6. Bài thực hành mở rộng

Chọn một bộ dữ liệu trong bài và lập “sổ đặc trưng” gồm:

- tên đặc trưng và công thức;
- câu hỏi nghiệp vụ mà nó trả lời;
- các cột nguồn và đơn vị;
- nguy cơ chia cho 0, giá trị thiếu, ngoại lai hoặc rò rỉ;
- thước đo dùng để so sánh với baseline;
- kết luận sau khi thêm đặc trưng.

Với Telco Churn, hãy tạo ít nhất một đặc trưng tỉ lệ, một đặc trưng nhóm dịch vụ, một đặc trưng liên quan hợp đồng và một đặc trưng thanh toán. Không chỉ báo cáo ROC-AUC; hãy giải thích đặc trưng nào thực sự mang thông tin mới và vì sao.
