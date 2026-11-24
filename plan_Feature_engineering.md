# 📋 Giáo Án & Sườn Bài Chi Tiết — Bài 09: Kỹ thuật Tạo Đặc trưng (Feature Engineering)

- **Người phụ trách:** Giảng viên phụ trách Phase 1
- **Thời lượng dự kiến:** 3.5 giờ (Lý thuyết: 30% - Thực hành: 70%)
- **Mục tiêu:** Học viên lĩnh hội "nghệ thuật" quan trọng nhất quyết định thắng bại của một bài toán ML thực tế; nắm vững các kỹ thuật tạo đặc trưng tương tác toán học, đặc trưng thời gian, đặc trưng văn bản cơ bản và kỹ thuật gom nhóm tổng hợp (Groupby Aggregations).

---

## 1. Vị thế Cốt lõi của Feature Engineering trong Data Science
### 1.1. Khái niệm Feature Engineering
- Feature Engineering là quá trình sử dụng tri thức chuyên môn nghiệp vụ (Domain Knowledge) và sự thấu hiểu dữ liệu để biến đổi, kết hợp hoặc tạo ra các đặc trưng mới từ các thuộc tính thô ban đầu.
- Mục đích: Giúp các thuật toán học máy dễ dàng nắm bắt được các quy luật phi tuyến tính phức tạp tiềm ẩn bên dưới dữ liệu.

### 1.2. Câu nói Kinh điển của Andrew Ng
- *"Coming up with features is difficult, time-consuming, requires expert knowledge. 'Applied machine learning' is basically feature engineering."*
- Sự khác biệt giữa một Data Scientist nghiệp dư và chuyên gia cấp cao không nằm ở việc bấm lệnh gọi thuật toán XGBoost hay Deep Learning, mà nằm ở tư duy kiến tạo nên các Features mang tính đột phá.

### 1.3. Phương pháp Luận Đặt Giả thuyết Nghiệp vụ (Hypothesis-Driven Engineering)
- Không tạo features bừa bãi không mục đích.
- Quy trình: Đặt câu hỏi nghiệp vụ $\rightarrow$ Đưa ra giả thuyết $\rightarrow$ Xây dựng công thức đặc trưng $\rightarrow$ Kiểm chứng hiệu năng mô hình.
- Ví dụ bài toán vỡ nợ ngân hàng: "Người vay có khả năng trả nợ hay không phụ thuộc vào số tiền họ phải trả hàng tháng so với thu nhập thực tế của họ" $\rightarrow$ Nảy sinh feature: Tỉ lệ Nợ / Thu nhập (Debt-to-Income Ratio).

---

## 2. Kỹ thuật Tạo Đặc trưng Toán học & Tương tác (Interaction Features)
### 2.1. Phép toán Tỉ lệ (Ratios)
- Giúp chuẩn hóa thông tin theo một đại lượng tham chiếu.
- Ví dụ Bất động sản:
  - $\text{Tỉ lệ phòng ngủ / Tổng số phòng} = \frac{\text{Bedrooms}}{\text{Total Rooms}}$ (Phản ánh độ thông thoáng hay chật chội).
  - $\text{Giá trên mỗi mét vuông} = \frac{\text{Price}}{\text{Area}}$.
- Ví dụ Thương mại điện tử:
  - $\text{Tỉ lệ nhấp chuột (CTR)} = \frac{\text{Clicks}}{\text{Impressions}}$.
  - $\text{Tỉ lệ hoàn hàng} = \frac{\text{Returns}}{\text{Orders}}$.

### 2.2. Phép toán Hiệu (Differences) & Phần trăm Thay đổi
- Đo lường khoảng cách hoặc sự chênh lệch:
  - $\text{Chênh lệch ngân sách} = \text{Hạn mức tín dụng} - \text{Số dư hiện tại}$.
  - $\text{Lợi nhuận} = \text{Giá bán} - \text{Giá vốn}$.
  - $\text{Chênh lệch thời gian} = \text{Ngày giao hàng dự kiến} - \text{Ngày giao hàng thực tế}$ (Phát hiện giao hàng trễ hạn).

### 2.3. Phép toán Tích và Đa thức Bậc cao (Polynomial Interactions)
- Kết hợp tương tác giữa 2 biến liên tục:
  - $\text{Diện tích nhà} = \text{Chiều dài} \times \text{Chiều rộng}$.
  - $\text{Khối lượng công việc} = \text{Số lượng nhân sự} \times \text{Số giờ làm việc}$.
- Tự động tạo tương tác với `PolynomialFeatures(degree=2, interaction_only=True)` từ Scikit-learn.

### 2.4. Phân nhóm Dữ liệu Số thành Khoảng (Binning / Discretization)
- Biến đổi biến liên tục thành biến phân loại theo khoảng giá trị nghiệp vụ.
- Ví dụ: Cột `Tuổi` $\rightarrow$ Phân thành các nhóm thế hệ: Gen Z ($<25$), Millennials ($25-40$), Gen X ($41-55$), Boomers ($>55$).
- Sử dụng hàm `pd.cut()` (chia đều độ rộng khoảng) hoặc `pd.qcut()` (chia đều số lượng mẫu theo phân vị).

---

## 3. Kỹ thuật Xử lý Đặc trưng Thời gian (Temporal Engineering)
### 3.1. Bóc tách Thành phần Thời gian Độc lập
- Từ một cột `timestamp` (ví dụ: `2026-11-01 14:30:00`), bóc tách thành:
  - `year`, `month`, `day`, `hour`, `minute`.
  - `day_of_week` (Thứ trong tuần: 0=Thứ 2, 6=Chủ nhật).
  - `quarter` (Quý trong năm: 1, 2, 3, 4).

### 3.2. Cờ Báo Trạng thái Thời gian (Boolean Flags)
- `is_weekend`: Cuối tuần (Thứ 7, CN) hành vi mua sắm giải trí thường tăng vọt.
- `is_month_end` / `is_month_start`: Thời điểm nhận lương, chốt doanh số.
- `is_holiday`: Các dịp lễ tết đặc biệt.
- `is_night_time`: Giao dịch phát sinh từ 1h đến 5h sáng có rủi ro gian lận cao hơn bình thường.

### 3.3. Thời gian Tương đối (Elapsed Time)
- Tính toán khoảng cách thời gian từ một mốc sự kiện quan trọng trong quá khứ đến hiện tại:
  - `days_since_account_created`: Độ thâm niên của tài khoản người dùng.
  - `days_since_last_purchase`: Đã bao nhiêu ngày rồi khách hàng không quay lại mua sắm?
  - `days_until_card_expires`: Còn bao nhiêu ngày nữa thẻ ngân hàng sẽ hết hạn?

---

## 4. Kỹ thuật Gom nhóm & Tổng hợp Nâng cao (Groupby Aggregations)
### 4.1. Tạo Đặc trưng Bối cảnh Nhóm (Contextual Features)
- Giá trị của một hành động chỉ có ý nghĩa khi so sánh với bối cảnh của nhóm mà đối tượng đó trực thuộc.
- Ví dụ: Giao dịch 20 triệu đồng là lớn hay nhỏ?
  - Nếu đối với một sinh viên: Cực kỳ bất thường!
  - Nếu đối với một doanh nghiệp: Rất bình thường.
- *Công thức:*
  - Tính mức chi tiêu trung bình của từng khách hàng: `user_mean_spend`.
  - Tính tỉ lệ lệch: $\text{Spend\_Ratio} = \frac{\text{Current\_Transaction}}{\text{user\_mean\_spend}}$.

### 4.2. Khung Phân tích RFM Kinh điển trong Dữ liệu Khách hàng
- **Recency (R):** Số ngày kể từ giao dịch cuối cùng của khách hàng đến ngày khảo sát.
- **Frequency (F):** Tổng số lần khách hàng đã mua hàng trong 1 năm qua.
- **Monetary (M):** Tổng số tiền khách hàng đã đóng góp cho doanh nghiệp.
- Từ 3 đặc trưng RFM này, mô hình có thể dễ dàng phân cụm và nhận diện khách hàng VIP, khách hàng ngủ đông, khách hàng sắp rời bỏ.

---

## 5. Kỹ thuật Đặc trưng Văn bản Cơ bản (Basic Text Features)
### 5.1. Các Chỉ số Thống kê Cấu trúc Văn bản
- Cho các bài toán chứa cột Text ngắn (Tiêu đề tin tức, Đánh giá sản phẩm, Tin nhắn SMS):
  - `text_length`: Tổng số ký tự trong đoạn văn.
  - `word_count`: Tổng số lượng từ.
  - `uppercase_ratio`: Tỉ lệ ký tự viết hoa (Phát hiện tin nhắn SPAM hoặc giận dữ).
  - `punctuation_count`: Số lượng dấu chấm than `!`, dấu hỏi chấm `?`.
  - `digit_count`: Số lượng con số xuất hiện (phát hiện số điện thoại, giá tiền).

### 5.2. Trích xuất Thực thể bằng Biểu thức Chính quy (Regex Extraction)
- Bóc tách danh xưng từ Họ tên: `Mr`, `Mrs`, `Miss`, `Master`, `Dr`.
- Bóc tách tên miền từ Email: `@gmail.com`, `@yahoo.com`, `@edu.vn`, `@company.com`.
- Bóc tách mã vùng từ Số điện thoại.

---

## 6. Thực hành Hands-on & Thử thách Kaggle
### 6.1. Case Study Kaggle Titanic: Khai phóng Sức mạnh Feature Engineering
- Phân tích dataset Titanic thô:
  1. Trích xuất danh xưng (Title) từ cột `Name` $\rightarrow$ Suy đoán được độ tuổi và địa vị xã hội của hành khách.
  2. Tạo đặc trưng kích thước gia đình: `Family_Size = SibSp + Parch + 1`.
  3. Tạo cờ đi một mình: `Is_Alone = (Family_Size == 1)`.
  4. Trích xuất số cabin và tầng boong tàu (Deck) từ ký tự đầu của cột `Cabin`.
  5. Tính toán giá vé trên mỗi người trong gia đình: `Fare_Per_Person = Fare / Family_Size`.
- Đưa vào một mô hình Baseline đơn giản: Chứng kiến điểm số tăng từ 72% lên 81% chỉ nhờ Feature Engineering!

### 6.2. Đề Bài tập Về Nhà
- Nhận bộ dữ liệu Churn dự đoán khách hàng rời bỏ mạng viễn thông.
- Yêu cầu: Đặt ra ít nhất 5 giả thuyết nghiệp vụ và tự tay kiến tạo tối thiểu 8 features mới; chứng minh các features này cải thiện được hiệu năng mô hình so với bộ dữ liệu gốc ban đầu.