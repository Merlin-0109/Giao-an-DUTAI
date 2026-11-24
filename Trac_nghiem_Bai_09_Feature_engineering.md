# Trắc nghiệm Bài 09: Kỹ thuật tạo đặc trưng

## Câu 1

Phát biểu nào mô tả đúng bản chất của Feature Engineering?

A. Chỉ là đổi tên các cột để code dễ đọc hơn.  
B. Dùng tri thức chuyên môn và hiểu biết dữ liệu để biến đổi, kết hợp hoặc tạo đặc trưng mới từ dữ liệu thô.  
C. Xóa toàn bộ biến đầu vào trước khi huấn luyện.  
D. Thay thế mọi mô hình học máy bằng một mô hình tuyến tính.

**Đáp án: B.** Feature Engineering chuyển thông tin thô thành các biến mà mô hình dễ sử dụng hơn. Mục tiêu không phải tạo thật nhiều cột, mà là làm cho quy luật nghiệp vụ trở nên rõ hơn đối với thuật toán.

## Câu 2

Quy trình Hypothesis-Driven Engineering nào dưới đây phù hợp với bài học?

A. Chọn mô hình → tạo ngẫu nhiên thật nhiều cột → đánh giá trên train.  
B. Đặt câu hỏi nghiệp vụ → đưa ra giả thuyết → xây dựng công thức đặc trưng → kiểm chứng hiệu năng.  
C. Xóa nhãn → chia dữ liệu → chọn cột đầu tiên → triển khai.  
D. Chuẩn hóa mọi cột → bỏ toàn bộ dữ liệu ngoại lai → đoán kết quả.

**Đáp án: B.** Bắt đầu từ câu hỏi nghiệp vụ giúp đặc trưng có ý nghĩa và giảm việc tạo biến một cách tùy tiện. Sau khi tạo, cần so sánh hiệu năng trước và sau để kiểm chứng giả thuyết.

## Câu 3

Trong dữ liệu Telco Churn, giả thuyết “khách hàng mới chưa gắn bó nên dễ rời bỏ hơn” được kiểm chứng bằng cách nào?

A. Chia `tenure` thành các nhóm và so sánh tỉ lệ rời bỏ giữa các nhóm.  
B. Xóa cột `tenure` rồi đo số dòng.  
C. Đổi `tenure` thành tên khách hàng.  
D. Chỉ nhìn accuracy của mô hình không có biến đầu vào.

**Đáp án: A.** Notebook dùng các nhóm thâm niên 0–6 tháng, 7–12 tháng, 1–2 năm, 2–4 năm và 4–6 năm. Tỉ lệ rời bỏ giảm từ khoảng 53% ở nhóm đầu xuống khoảng 10% ở nhóm lâu năm, ủng hộ giả thuyết.

## Câu 4

Đặc trưng Debt-to-Income Ratio trong ví dụ ngân hàng có ý nghĩa gì?

A. Số lượng tài khoản ngân hàng của khách hàng.  
B. Tỉ lệ số tiền phải trả hằng tháng so với thu nhập thực tế.  
C. Khoảng cách từ khách hàng đến ngân hàng.  
D. Số lần khách hàng thay đổi mật khẩu.

**Đáp án: B.** Cùng một khoản trả nợ có thể nhẹ với người thu nhập cao nhưng rất nặng với người thu nhập thấp. Tỉ lệ giúp mô hình nhìn thấy gánh nặng nợ tương đối thay vì chỉ nhìn giá trị tuyệt đối.

## Câu 5

Trong California Housing, tại sao `AveBedrms` đứng riêng có thể kém hữu ích hơn `AveBedrms / AveRooms`?

A. Vì phép chia luôn làm mô hình chạy nhanh hơn.  
B. Vì tỉ lệ cho biết số phòng ngủ chiếm bao nhiêu phần trong tổng số phòng, từ đó phản ánh mức độ chật chội tương đối.  
C. Vì `AveBedrms` không phải dữ liệu số.  
D. Vì tỉ lệ tự động loại bỏ mọi giá trị thiếu.

**Đáp án: B.** Số phòng ngủ tuyệt đối không nói rõ căn nhà có rộng hay chật. Trong bài, tương quan với giá của số phòng ngủ riêng chỉ khoảng -0,05, còn tỉ lệ phòng ngủ trên tổng phòng khoảng -0,26.

## Câu 6

Một đơn hàng có giá bán 99.000 và giá vốn 105.000. Nếu tạo `loi_nhuan = gia_ban - gia_von`, giá trị và ý nghĩa đúng là gì?

A. 6.000, tức là đang có lãi.  
B. -6.000, tức là đang bán lỗ.  
C. 204.000, tức là tổng doanh thu.  
D. 0,94, tức là tỉ lệ hoàn hàng.

**Đáp án: B.** Phép hiệu biến quan hệ giữa giá bán và giá vốn thành một tín hiệu trực tiếp. Giá trị âm cho biết giá bán thấp hơn chi phí.

## Câu 7

Nếu ngày giao thực tế muộn hơn ngày giao dự kiến 3 ngày, đặc trưng `so_ngay_tre = ngay_thuc_te - ngay_du_kien` nên có giá trị nào?

A. -3, nghĩa là giao sớm.  
B. 0, nghĩa là không có thông tin.  
C. 3, nghĩa là giao trễ 3 ngày.  
D. 6, vì phải cộng hai ngày.

**Đáp án: C.** Phép hiệu giữa hai ngày cho ra thời lượng trễ. Giá trị lớn hơn 0 biểu thị giao hàng muộn, còn giá trị âm biểu thị giao sớm.

## Câu 8

Vì sao notebook xử lý ngoại lai trước khi tạo các tích hoặc tương tác đa thức?

A. Phép nhân có thể khuếch đại ngoại lai, làm mô hình tệ hơn.  
B. `PolynomialFeatures` chỉ nhận dữ liệu phân loại.  
C. Ngoại lai sẽ tự động biến thành nhãn mục tiêu.  
D. Xử lý ngoại lai làm mất toàn bộ tương tác.

**Đáp án: A.** Trong California Housing, `AveOccup` có ngoại lai rất lớn. Tạo tương tác trên dữ liệu thô cho R² khoảng 0,482, thấp hơn mô hình gốc 0,593; lấy log trước rồi mới tạo tương tác cho kết quả tốt hơn.

## Câu 9

Với ba cột `dai`, `rong`, `so_tang`, `PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)` thêm những loại cột nào?

A. Chỉ thêm bình phương `dai²`, `rong²`, `so_tang²`.  
B. Thêm các tích từng cặp như `dai × rong`, `dai × so_tang`, `rong × so_tang`.  
C. Chỉ thêm một cột hằng số bằng 1.  
D. Xóa ba cột ban đầu.

**Đáp án: B.** `interaction_only=True` chỉ tạo các tích giữa các cột khác nhau, không tạo bình phương từng cột. Ví dụ `dai × rong` có thể biểu diễn diện tích sàn.

## Câu 10

Sự khác nhau chính giữa `pd.cut()` và `pd.qcut()` là gì?

A. `pd.cut()` chia theo các ngưỡng do người dùng đặt; `pd.qcut()` chia theo phân vị.  
B. `pd.cut()` chỉ dùng cho văn bản; `pd.qcut()` chỉ dùng cho ảnh.  
C. Cả hai luôn tạo nhóm có số lượng bằng nhau.  
D. `pd.qcut()` không thể dùng cho biến số.

**Đáp án: A.** `pd.cut()` phù hợp khi ngưỡng có ý nghĩa nghiệp vụ, chẳng hạn 0–12 tuổi. `pd.qcut()` phù hợp khi muốn các nhóm có số lượng gần bằng nhau, chẳng hạn chia thành bốn tứ phân vị.

## Câu 11

Trong bài Titanic, vì sao gộp tuổi thành các nhóm có thể giúp mô hình tuyến tính?

A. Vì quan hệ giữa tuổi và sống sót có thể không phải là đường thẳng; nhóm tuổi giúp mô hình biểu diễn các vùng khác nhau.  
B. Vì sau khi gộp, tuổi không còn là dữ liệu.  
C. Vì nhóm tuổi luôn có accuracy bằng 1.  
D. Vì gộp nhóm tự động điền mọi giá trị thiếu.

**Đáp án: A.** Trẻ em có tỉ lệ sống sót vượt trội so với một số nhóm tuổi khác. Binning biến quan hệ cong hoặc không tuyến tính thành các tín hiệu nhóm mà mô hình đơn giản có thể học.

## Câu 12

Với timestamp `2026-11-01 14:30:00`, giá trị `hour` và `day_of_week` theo quy ước của bài là gì?

A. `hour = 30`, `day_of_week = 14`.  
B. `hour = 14`; `day_of_week` được lấy bằng `.dt.dayofweek`, trong đó thứ Hai là 0 và Chủ nhật là 6.  
C. `hour = 11`; `day_of_week = 1` vì tháng 11.  
D. `hour = 2026`; `day_of_week = 30`.

**Đáp án: B.** Tách đúng các thành phần thời gian giúp tạo biến giờ, ngày trong tuần, tháng, quý… mà không làm mất thông tin từ timestamp gốc.

## Câu 13

Biểu thức nào tạo đúng cờ `is_night_time` cho khoảng 1 giờ đến 5 giờ sáng?

A. `df["hour"].between(1, 5).astype(int)`  
B. `df["hour"].between(5, 24).astype(int)`  
C. `(df["hour"] == 12).astype(int)`  
D. `df["hour"].astype(str)`

**Đáp án: A.** Cờ Boolean chuyển thông tin nghiệp vụ thành 0/1. Trong Bike Sharing, thời gian 1–5 giờ sáng có trung bình khoảng 19 lượt thuê, thấp hơn nhiều so với giờ cao điểm khoảng 365 lượt.

## Câu 14

Vì sao mã hóa giờ bằng sin/cos phù hợp với dữ liệu có tính chu kỳ?

A. Vì 23 giờ và 0 giờ được biểu diễn gần nhau, đúng với khoảng cách thực tế trên đồng hồ.  
B. Vì nó luôn tạo 24 cột nhị phân.  
C. Vì nó xóa thông tin ngày trong tuần.  
D. Vì nó biến giờ thành biến mục tiêu.

**Đáp án: A.** Số thô 0–23 xem 23 và 0 rất xa nhau, trong khi hai thời điểm này liền kề. Hai biến sin/cos giữ được vòng tròn của chu kỳ; trong bài, R² tăng từ khoảng 0,336 lên 0,424 so với giờ số thô.

## Câu 15

Trên Bike Sharing, kết quả nào phản ánh đúng vai trò của các nhóm đặc trưng thời gian?

A. Chỉ thời tiết đạt R² 0,261; thêm thành phần thời gian đạt 0,394; thêm cờ trạng thái đạt khoảng 0,590.  
B. Chỉ thời tiết đã đạt R² 0,788.  
C. Thêm mọi đặc trưng thời gian đều làm R² giảm về 0.  
D. Thành phần thời gian không thể dùng cho dữ liệu thuê xe.

**Đáp án: A.** Giờ, thứ, tháng, quý và các cờ như giờ cao điểm bổ sung những quy luật mà biến thời tiết không mô tả được. Tương tác giờ One-Hot với cuối tuần còn đưa R² lên khoảng 0,788.

## Câu 16

Giao dịch 20 triệu có thể là bất thường với sinh viên nhưng bình thường với doanh nghiệp. Đặc trưng nào giúp đặt giao dịch vào đúng bối cảnh của từng khách hàng?

A. `spend_ratio = giao_dịch_hiện_tại / chi_tiêu_trung_bình_của_chính_khách_hàng`.  
B. `spend_ratio = số_dòng / số_cột`.  
C. Chỉ dùng tổng chi tiêu của toàn bộ khách hàng.  
D. Đổi `CustomerID` thành số thứ tự.

**Đáp án: A.** Thống kê theo nhóm giúp phân biệt giá trị lớn tuyệt đối với giá trị lớn bất thường so với thói quen của chính đối tượng. Trong Online Retail, hóa đơn bất thường nhất có `spend_ratio` khoảng 12,6.

## Câu 17

Khi cần gắn `user_mean_spend` trở lại từng giao dịch mà vẫn giữ nguyên số dòng ban đầu, nên dùng thao tác nào?

A. `groupby(...).agg("mean")` rồi bỏ bảng giao dịch.  
B. `groupby(...).transform("mean")`.  
C. `OneHotEncoder`.  
D. `pd.qcut()`.

**Đáp án: B.** `agg()` tạo bảng tổng hợp, thường mỗi nhóm một dòng. `transform()` trả thống kê theo nhóm với số dòng giữ nguyên, nên phù hợp để tạo đặc trưng bối cảnh cho từng giao dịch.

## Câu 18

Trong RFM, cách hiểu nào đúng về ba chữ cái R, F và M?

A. R là Recency (số ngày từ lần mua cuối), F là Frequency (số lần mua), M là Monetary (tổng tiền đã chi).  
B. R là Ratio, F là Fare, M là Model.  
C. R là Regression, F là Filter, M là Mean.  
D. R là Random, F là Feature, M là Matrix.

**Đáp án: A.** RFM tóm tắt ba mặt quan trọng của khách hàng. Trong bài, nhóm VIP chiếm khoảng 30% số khách nhưng đóng góp khoảng 72,9% doanh thu.

## Câu 19

Vì 87% tin nhắn SMS trong bài là “ham”, tại sao mô hình đoán tất cả là ham vẫn có accuracy khoảng 0,866 nhưng F1 của spam bằng 0?

A. Vì mô hình phát hiện được toàn bộ spam.  
B. Vì lớp ham chiếm đa số nên accuracy cao, nhưng mô hình không dự đoán đúng spam nào; precision/recall của spam dẫn đến F1 bằng 0.  
C. Vì F1 chỉ dùng cho hồi quy.  
D. Vì dữ liệu không có nhãn.

**Đáp án: B.** Đây là ví dụ mất cân bằng lớp. Năm đặc trưng thống kê nâng F1 spam lên khoảng 0,875; thêm hai đặc trưng regex về số điện thoại và đường link nâng lên khoảng 0,890.

## Câu 20

Phát biểu nào mô tả đúng sự kết hợp Feature Engineering trong các phần mở rộng của bài?

A. TF-IDF với bigram và `min_df=2` đạt accuracy khoảng 0,907 trên UIT-VSFC; với FSDD, năm đặc trưng âm thanh như RMS, ZCR và tần số chính vẫn nhận diện được người nói tốt hơn đoán ngẫu nhiên.  
B. Bag-of-Words luôn tốt hơn mọi dạng TF-IDF; âm thanh không thể chuyển thành đặc trưng số.  
C. Ảnh Fashion-MNIST chỉ có thể dùng toàn bộ 784 pixel, không thể dùng đặc trưng tự thiết kế hoặc PCA.  
D. Regex chỉ dùng để định dạng văn bản, không thể tạo đặc trưng.

**Đáp án: A.** Notebook minh họa rằng văn bản có thể dùng TF-IDF và n-gram, ảnh có thể dùng đặc trưng hình học hoặc PCA, còn âm thanh có thể tóm tắt bằng các đại lượng như thời lượng, RMS, ZCR, tần số chính và trọng tâm phổ.
