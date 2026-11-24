# Trắc nghiệm Bài 10: Lựa chọn đặc trưng

## Câu 1

“Lời nguyền số chiều” giải thích vấn đề nào khi số đặc trưng tăng rất lớn?

A. Không gian dữ liệu thưa hơn nhanh, khoảng cách gần nhất và xa nhất trở nên khó phân biệt.  
B. Mọi mô hình đều tự động chính xác hơn.  
C. Số lượng nhãn mục tiêu luôn tăng theo số cột.  
D. Dữ liệu tự động chuyển thành dữ liệu thời gian.

**Đáp án: A.** Thể tích không gian tăng theo cấp số nhân, nhưng số mẫu thường không tăng tương ứng. Trong thí nghiệm, độ tương phản khoảng cách giảm từ khoảng 40 ở D = 2 xuống khoảng 0,1 ở D = 1000, khiến KNN khó xác định láng giềng.

## Câu 2

Đâu là ví dụ đúng về đặc trưng nhiễu và đặc trưng trùng lặp?

A. Số may mắn không liên quan đến mục tiêu là nhiễu; chiều dài theo mét và theo centimet là trùng lặp.  
B. Cả hai đều là cột hằng số.  
C. Nhiễu luôn là ảnh còn trùng lặp luôn là văn bản.  
D. Nhiễu là cột có tên dài, trùng lặp là cột có tên ngắn.

**Đáp án: A.** Đặc trưng nhiễu có thể làm mô hình học tương quan ngẫu nhiên và overfit. Đặc trưng trùng lặp không thêm thông tin mới, nhưng làm tăng chi phí và có thể gây đa cộng tuyến.

## Câu 3

Khi thêm nhiều cột rác vào Breast Cancer, kết quả nào là dấu hiệu overfitting?

A. Train và test cùng giảm như nhau về 0.  
B. Train vẫn gần 1,00 nhưng test giảm, đặc biệt KNN giảm mạnh khi có rất nhiều cột rác.  
C. Train giảm còn test luôn bằng 1,00.  
D. Thêm cột rác không thể ảnh hưởng KNN.

**Đáp án: B.** Mô hình có thể học các tương quan ngẫu nhiên trong train nên train accuracy vẫn cao. Nhưng trên dữ liệu chưa thấy, đặc trưng rác làm dự đoán kém; với 1000 cột rác, test KNN trong thí nghiệm giảm khoảng 0,80.

## Câu 4

Đặc điểm nào đúng với Filter Methods?

A. Chấm điểm từng đặc trưng bằng thống kê, độc lập với mô hình học máy và thường rất nhanh.  
B. Luôn cần huấn luyện mô hình hàng nghìn lần.  
C. Chỉ dùng được với Random Forest.  
D. Luôn xét đầy đủ tương tác giữa mọi nhóm đặc trưng.

**Đáp án: A.** Filter phù hợp làm tầng lọc đầu tiên khi có hàng nghìn cột. Đổi lại, vì thường đánh giá từng đặc trưng riêng lẻ, nó có thể bỏ sót một nhóm biến chỉ hữu ích khi kết hợp với nhau.

## Câu 5

`VarianceThreshold` phù hợp nhất với trường hợp nào?

A. Loại cột hằng số hoặc gần như không thay đổi, chẳng hạn một cột 0/1 gần như luôn bằng 1.  
B. Tìm quan hệ phi tuyến giữa X và y.  
C. Tự động chọn số lượng đặc trưng tối ưu bằng cross-validation.  
D. Tạo tương tác bậc hai.

**Đáp án: A.** Cột gần như không thay đổi thường ít có khả năng phân tách mẫu. Tuy nhiên, phương sai phụ thuộc đơn vị đo, nên không nên dùng ngưỡng tùy ý để loại các cột số chưa chuẩn hóa.

## Câu 6

Vì sao dùng `VarianceThreshold(threshold=0.01)` trên Breast Cancer chưa chuẩn hóa có thể loại nhầm nhiều cột thật?

A. Một số cột có giá trị nhỏ theo đơn vị đo nên phương sai số học nhỏ, dù vẫn chứa thông tin.  
B. `VarianceThreshold` không đọc được dữ liệu số.  
C. Ngưỡng 0,01 luôn giữ tất cả cột.  
D. Breast Cancer không có nhãn.

**Đáp án: A.** Notebook cho thấy ngưỡng này có thể loại nhầm 16/30 cột thật và làm accuracy giảm từ 0,981 xuống 0,949. Vì vậy tầng này nên chủ yếu dùng để loại cột hằng số hoặc gần hằng số.

## Câu 7

Pearson và Spearman khác nhau như thế nào khi lọc theo tương quan?

A. Pearson đo quan hệ tuyến tính; Spearman đo quan hệ đơn điệu dựa trên thứ hạng.  
B. Pearson đo phương sai; Spearman đo số lượng dòng.  
C. Pearson chỉ dùng cho biến phân loại; Spearman chỉ dùng cho ảnh.  
D. Hai hệ số luôn cho cùng một giá trị.

**Đáp án: A.** Với quan hệ `y = e^x`, quan hệ luôn tăng nhưng cong: Spearman có thể bằng 1 trong khi Pearson thấp hơn. Vì thế cần chọn hệ số phù hợp với dạng quan hệ muốn phát hiện.

## Câu 8

Trong các phương pháp `chi2`, ANOVA F-test và Mutual Information, phương pháp nào phù hợp nhất để phát hiện quan hệ phi tuyến như `y = x² + nhiễu`?

A. `chi2` trong mọi trường hợp.  
B. Mutual Information.  
C. Chỉ dùng Pearson.  
D. `VarianceThreshold`.

**Đáp án: B.** Với `y = x²`, Pearson gần 0 và F-test thấp vì quan hệ không tuyến tính. Mutual Information vẫn cho điểm cao vì đo mức giảm độ bất định của y khi biết x.

## Câu 9

Phát biểu nào mô tả đúng điều kiện sử dụng các phép kiểm định trong bài?

A. `chi2` phù hợp với đặc trưng phân loại hoặc không âm như One-Hot, số đếm và TF-IDF; ANOVA F thường dùng cho biến liên tục; Mutual Information bắt được cả phi tuyến.  
B. `chi2` bắt buộc dùng cho mọi cột có số âm.  
C. ANOVA F chỉ dùng để loại cột hằng số.  
D. Mutual Information chỉ hoạt động với ảnh.

**Đáp án: A.** Đây là cách phân biệt theo loại dữ liệu và dạng quan hệ mà mỗi điểm số có thể phát hiện. Chọn sai hàm chấm điểm có thể làm mất những đặc trưng hữu ích.

## Câu 10

`SelectKBest(score_func=mutual_info_classif, k=15)` có tác dụng gì?

A. Giữ đúng 15 mẫu đầu tiên.  
B. Giữ 15 đặc trưng có điểm Mutual Information cao nhất.  
C. Tạo thêm 15 cột tương tác.  
D. Chọn 15 mô hình có accuracy cao nhất.

**Đáp án: B.** `SelectKBest` chấm điểm các cột bằng `score_func`, sắp xếp và giữ đúng K đặc trưng đứng đầu. `SelectPercentile` cũng tương tự nhưng giữ theo phần trăm, chẳng hạn top 20%.

## Câu 11

Wrapper Methods khác Filter ở điểm quan trọng nào?

A. Wrapper dùng chính mô hình học máy để đánh giá chất lượng của một tập đặc trưng, nên có thể xem xét khả năng phối hợp giữa các biến.  
B. Wrapper không cần nhãn mục tiêu trong mọi trường hợp.  
C. Wrapper luôn nhanh hơn Filter.  
D. Wrapper chỉ dựa trên tên cột.

**Đáp án: A.** Một đặc trưng yếu khi đứng riêng vẫn có thể hữu ích khi đi cùng biến khác. Nhược điểm là Wrapper phải huấn luyện và đánh giá lặp lại nhiều lần nên chi phí tính toán lớn.

## Câu 12

Trình tự cơ bản của RFE là gì?

A. Bắt đầu với tập rỗng rồi thêm ngẫu nhiên từng cột.  
B. Huấn luyện trên toàn bộ đặc trưng, lấy độ quan trọng, loại cột yếu nhất và lặp lại đến số lượng cần giữ.  
C. Chỉ tính phương sai một lần rồi dừng.  
D. Chọn cột theo thứ tự alphabet.

**Đáp án: B.** RFE dùng `coef_` của mô hình tuyến tính hoặc `feature_importances_` của mô hình cây. Tham số `n_features_to_select=5` yêu cầu quá trình kết thúc khi còn 5 cột.

## Câu 13

RFECV giải quyết hạn chế nào của RFE thông thường?

A. RFE cần biết trước số đặc trưng cần giữ; RFECV dùng cross-validation để tìm số lượng phù hợp.  
B. RFE không dùng mô hình; RFECV mới bắt đầu dùng mô hình.  
C. RFECV chỉ giữ một cột.  
D. RFECV chỉ dùng cho dữ liệu không có nhãn.

**Đáp án: A.** RFECV chạy RFE với nhiều kích thước tập đặc trưng và so sánh điểm CV. Trong Breast Cancer, 30 cột cho điểm cao nhất tuyệt đối, nhưng khoảng 12 cột đã gần đạt mức đó, thể hiện điểm “khuỷu tay” có thể hữu ích để mô hình gọn hơn.

## Câu 14

Trong Sequential Feature Selection hướng forward, thuật toán hoạt động như thế nào?

A. Bắt đầu với toàn bộ cột rồi bỏ cột làm điểm giảm ít nhất.  
B. Bắt đầu với tập rỗng rồi mỗi bước thêm cột làm điểm tăng nhiều nhất.  
C. Chọn tất cả cột có phương sai bằng 0.  
D. Luôn chọn các cột có tên đứng đầu alphabet.

**Đáp án: B.** Hướng backward mới bắt đầu với toàn bộ đặc trưng và loại dần. Trong ví dụ, forward nhanh hơn backward vì backward phải khởi đầu với 30 cột.

## Câu 15

Vì sao điều chuẩn L1 có khả năng thực hiện lựa chọn đặc trưng?

A. Vùng ràng buộc L1 có hình thoi với các đỉnh trên trục; đường đồng mức thường chạm tại đỉnh làm một số trọng số bằng 0.  
B. L1 luôn đặt mọi trọng số bằng 1.  
C. L1 không có thành phần phạt.  
D. L1 dùng khoảng cách Euclid để xóa dòng.

**Đáp án: A.** Trọng số bằng 0 có nghĩa là mô hình không sử dụng đặc trưng tương ứng. Đây là điểm khác về hình học so với L2, nơi trọng số thường nhỏ đi nhưng không nhất thiết bằng 0.

## Câu 16

Trong Logistic Regression dùng L1, mối quan hệ giữa `C` và mức phạt nào đúng?

A. `C = 1/λ`; C càng nhỏ thì phạt càng mạnh và thường giữ ít trọng số khác 0 hơn.  
B. C càng nhỏ thì phạt càng yếu và luôn giữ nhiều cột hơn.  
C. C không liên quan đến điều chuẩn.  
D. C càng nhỏ thì mô hình tự động chuyển thành KNN.

**Đáp án: A.** Bảng trong bài cho thấy số trọng số khác 0 tăng từ khoảng 4 khi C = 0,01 lên khoảng 24 khi C = 10. Vì vậy cần cân nhắc độ thưa và hiệu năng khi chọn C.

## Câu 17

MDI của Random Forest có ý nghĩa gì và có cạm bẫy nào?

A. MDI đo mức giảm độ vẩn đục khi tách nút; các cột trùng thông tin có thể cùng được chia độ quan trọng, và MDI có thể thiên vị cột nhiều giá trị.  
B. MDI đo số dòng bị thiếu và không phụ thuộc cây.  
C. MDI luôn chọn đúng một cột duy nhất trong mỗi nhóm tương quan.  
D. MDI chỉ dùng cho văn bản TF-IDF.

**Đáp án: A.** Ví dụ `worst radius`, `worst perimeter` và `worst area` có thông tin gần nhau nên cây có thể phân bổ độ quan trọng cho cả nhóm. Trên Breast Cancer, `SelectFromModel` với ngưỡng trung bình giữ 8/30 cột và accuracy khoảng 0,953.

## Câu 18

Pipeline tinh lọc 3 tầng trong bài có trình tự và mục tiêu nào?

A. `VarianceThreshold` loại cột hằng số; lọc tương quan loại cột trùng lặp; Embedded/Wrapper giữ các đặc trưng tinh túy.  
B. One-Hot tất cả cột; thêm nhiễu; chọn ngẫu nhiên.  
C. Chọn đặc trưng trên test; chuẩn hóa toàn bộ dữ liệu; đánh giá train.  
D. RFE trước khi đọc dữ liệu; sau đó xóa nhãn.

**Đáp án: A.** Ba tầng lần lượt xử lý cột không đổi, thông tin dư thừa và lựa chọn gắn với mô hình. Trên Breast Cancer không có cột rác, pipeline quá chặt có thể chỉ giữ 5/30 cột và đạt khoảng 0,923, thấp hơn dùng đủ cột; nó hữu ích rõ hơn khi dữ liệu có nhiều nhiễu.

## Câu 19

Vì sao chọn 20 cột “tốt nhất” trên toàn bộ 100 mẫu rồi mới cross-validation có thể cho accuracy 0,91 trên dữ liệu hoàn toàn ngẫu nhiên?

A. Vì bước chọn đã nhìn thấy nhãn của cả các phần validation, vô tình chọn những cột chỉ tình cờ khớp nhãn.  
B. Vì dữ liệu ngẫu nhiên luôn có quy luật thật.  
C. Vì cross-validation làm tăng số mẫu thật.  
D. Vì chọn ít cột luôn tốt hơn chọn nhiều cột.

**Đáp án: A.** Đây là data leakage. Khi đặt bước chọn trong Pipeline, phép chọn được học riêng trên phần train của từng fold và accuracy trở về khoảng 0,48, phù hợp với việc đoán ngẫu nhiên.

## Câu 20

Phát biểu nào tổng hợp đúng các ví dụ mở rộng trong bài?

A. Với văn bản TF-IDF, `chi2 + SelectKBest` phù hợp; với ảnh có thể bỏ pixel viền gần như luôn đen; với UCI HAR, lọc tương quan giúp giảm 561 xuống khoảng 229 đặc trưng và accuracy Random Forest tăng lên khoảng 0,980.  
B. Mọi loại dữ liệu đều phải dùng RFE; các phương pháp khác không áp dụng được.  
C. Pixel viền có phương sai lớn nhất nên luôn phải giữ.  
D. UCI HAR không có đặc trưng trùng lặp nên không cần lọc.

**Đáp án: A.** Bài chọn phương pháp theo cấu trúc dữ liệu: TF-IDF là ma trận thưa không âm, ảnh có nhiều pixel nền gần hằng số, còn cảm biến có hàng nghìn cặp đặc trưng tương quan cao. Với UCI HAR, các đặc trưng liên quan đến hướng trọng lực cũng nổi bật vì chúng giúp phân biệt tư thế.
