# Trắc nghiệm Bài 08: Chuẩn hóa dữ liệu

## Câu 1

Một bộ dữ liệu khách hàng có ba cột: lương từ 5.000.000 đến 100.000.000, tuổi từ 18 đến 70 và số thẻ tín dụng từ 1 đến 5. Nếu đưa dữ liệu thô vào thuật toán dùng khoảng cách, vấn đề chính có thể xảy ra là gì?

A. Cột tuổi bị biến thành dữ liệu phân loại.  
B. Cột lương có độ lớn lớn lấn át ảnh hưởng của tuổi và số thẻ.  
C. Mô hình tự động loại bỏ cột số thẻ.  
D. Tất cả các cột đều bị đưa về cùng một đơn vị.

**Đáp án: B.** Khi tính khoảng cách trên dữ liệu thô, chênh lệch ở cột lương có thể lớn hơn rất nhiều so với chênh lệch ở tuổi và số thẻ. Vì vậy mô hình có thể đánh giá hai khách hàng “gần nhau” chủ yếu dựa vào lương, dù các đặc trưng khác cũng quan trọng.

## Câu 2

Trong ví dụ ba khách hàng A, B và C của bài, trước khi chuẩn hóa A gần B hơn C theo khoảng cách số học. Sau Z-score, A lại gần C hơn. Kết luận đúng nhất là gì?

A. Z-score đã thay đổi nhãn của ba khách hàng.  
B. Chuẩn hóa làm cho các đặc trưng đóng góp cân bằng hơn vào khoảng cách.  
C. Z-score luôn làm mọi khoảng cách bằng 0.  
D. Chuẩn hóa đã xóa cột lương khỏi dữ liệu.

**Đáp án: B.** Trước chuẩn hóa, lương gần như chiếm toàn bộ khoảng cách A–B. Sau chuẩn hóa, tuổi và số thẻ cũng được tính đến, nên khoảng cách phản ánh nhiều đặc trưng hơn thay vì chỉ phản ánh đơn vị tiền.

## Câu 3

Bốn thuật toán KNN, SVM, K-Means và PCA đều có thể bị ảnh hưởng bởi chênh lệch thang đo. Với PCA, nguyên nhân trực tiếp là gì?

A. PCA luôn chọn cột có nhiều giá trị thiếu nhất.  
B. PCA tìm hướng có phương sai lớn nhất, nên cột có phương sai số học lớn có thể chi phối thành phần chính.  
C. PCA chỉ hoạt động với dữ liệu trong khoảng [0, 1].  
D. PCA dùng cây quyết định để chọn ngưỡng.

**Đáp án: B.** Trong notebook, trước chuẩn hóa, cột `proline` của Wine có thang đo lớn nên PC1 giữ gần như toàn bộ phương sai và gần như chỉ phản ánh cột này. Sau Z-score, PC1 kết hợp thông tin của nhiều cột hơn.

## Câu 4

Trong thí nghiệm Gradient Descent của notebook, một đặc trưng có thang đo lớn gấp 10 lần đặc trưng còn lại. Vì sao chuẩn hóa giúp số bước hội tụ giảm mạnh, từ khoảng 453 xuống khoảng 13 bước?

A. Chuẩn hóa tự động tăng số mẫu huấn luyện.  
B. Chuẩn hóa làm mặt hàm mất mát từ thung lũng elip hẹp thành gần hình tròn, nên hướng cập nhật ít bị zic-zac hơn.  
C. Chuẩn hóa thay Gradient Descent bằng Decision Tree.  
D. Chuẩn hóa làm learning rate luôn bằng 1.

**Đáp án: B.** Khi các trục có độ dốc chênh lệch quá lớn, learning rate phải rất nhỏ để không phân kỳ và thuật toán hội tụ chậm. Co giãn các trục giúp đường đi hướng thẳng hơn về điểm cực tiểu.

## Câu 5

Nhóm mô hình nào trong bài thường không cần scaling vì chủ yếu so sánh giá trị với các ngưỡng?

A. KNN, SVM và PCA.  
B. Logistic Regression, K-Means và mạng nơ-ron.  
C. Decision Tree, Random Forest, Extra Trees và các mô hình cây tương tự.  
D. KNN, PCA và Linear Regression.

**Đáp án: C.** Cây quyết định xét điều kiện như “Tuổi > 30”. Nhân một biến với 1.000 hoặc lấy log thường vẫn giữ thứ tự giữa các giá trị, nên không làm thay đổi bản chất các phép tách của cây.

## Câu 6

Với dãy `x = [10, 20, 30, 40, 1000]`, MinMaxScaler đưa bốn giá trị bình thường vào khoảng rất hẹp gần 0. Nguyên nhân là gì?

A. MinMaxScaler luôn xóa giá trị nhỏ.  
B. Giá trị 1000 trở thành `max`, chiếm gần hết khoảng [0, 1] và nén các giá trị còn lại.  
C. MinMaxScaler dùng trung vị nên bỏ qua bốn giá trị đầu.  
D. MinMaxScaler chỉ làm việc với số nguyên.

**Đáp án: B.** Theo công thức \((x-x_{min})/(x_{max}-x_{min})\), ngoại lai 1000 làm mẫu số rất lớn. Kết quả trong bài là bốn điểm bình thường chỉ nằm xấp xỉ trong [0, 0.03].

## Câu 7

Với dãy trên, StandardScaler có trung bình khoảng 220 và độ lệch chuẩn khoảng 390,13. Giá trị 1000 sau Z-score xấp xỉ bằng bao nhiêu?

A. -1,999.  
B. -0,513.  
C. 0,000.  
D. 1,999.

**Đáp án: D.** Tính theo \(z=(x-\mu)/\sigma\), ta có \((1000-220)/390,13\approx1,999\). StandardScaler vẫn bị ngoại lai kéo lệch trung bình và độ lệch chuẩn, dù không nén dữ liệu theo [0, 1].

## Câu 8

Giả sử Q1 = 20, trung vị = 30 và Q3 = 40. Sau RobustScaler, giá trị ngoại lai 1000 có giá trị nào?

A. 0,5.  
B. 1.  
C. 24,25.  
D. 48,5.

**Đáp án: D.** IQR = 40 − 20 = 20, nên giá trị sau biến đổi là \((1000-30)/20=48,5\). Trung vị và IQR ít bị ngoại lai làm thay đổi, nên bốn giá trị bình thường vẫn được trải ra dễ quan sát.

## Câu 9

Một cột thu nhập có phần lớn giá trị nhỏ nhưng một số ít giá trị cực lớn, tạo phân phối lệch phải. Kỹ thuật nào phù hợp để kéo phần đuôi dài lại?

A. `np.log1p`, Box-Cox hoặc Yeo-Johnson tùy điều kiện dữ liệu.  
B. Chỉ đổi tên cột.  
C. `OneHotEncoder`.  
D. Chỉ nhân tất cả giá trị với 1.000.

**Đáp án: A.** Các phép biến đổi dạng log hoặc power làm giảm ảnh hưởng tương đối của các giá trị rất lớn. Z-score đơn thuần chỉ dịch và co giãn, không thay đổi hình dạng lệch của phân phối.

## Câu 10

Phát biểu nào phân biệt đúng Box-Cox và Yeo-Johnson?

A. Box-Cox yêu cầu dữ liệu dương nghiêm ngặt; Yeo-Johnson xử lý được cả số 0 và số âm.  
B. Box-Cox chỉ dùng cho dữ liệu nhị phân; Yeo-Johnson chỉ dùng cho ảnh.  
C. Cả hai đều lỗi khi dữ liệu có số 0.  
D. Yeo-Johnson luôn đưa dữ liệu về [0, 1], còn Box-Cox thì không.

**Đáp án: A.** Trong notebook, Box-Cox lỗi với cột `Fare` vì có 15 vé giá 0. Yeo-Johnson chạy được trên cột này và đưa độ lệch từ khoảng 4,79 về gần 0.

## Câu 11

Một phân phối có skewness bằng 4,94. Nếu chỉ áp dụng StandardScaler, nhận xét nào đúng?

A. Skewness chắc chắn trở thành 0.  
B. Skewness vẫn xấp xỉ 4,94 vì Z-score không sửa hình dạng phân phối.  
C. Mọi giá trị đều trở thành 1.  
D. Dữ liệu tự động trở thành phân loại.

**Đáp án: B.** StandardScaler chỉ trừ trung bình và chia cho độ lệch chuẩn. Vì đây là phép biến đổi tuyến tính, hình dạng lệch phải của dữ liệu vẫn được giữ lại.

## Câu 12

Tập train là `[5, 6, 7, 8, 9]`, có trung bình bằng 7; tập test là `[7, 8, 9]`. Theo quy trình đúng, điểm 7 trong test sau `scaler.transform(test)` có giá trị nào?

A. 0, vì dùng trung bình đã học từ train.  
B. -1,225, vì phải học lại trung bình của test.  
C. 1,225, vì 7 là giá trị nhỏ nhất của test.  
D. 7, vì transform không thay đổi dữ liệu.

**Đáp án: A.** Scaler được `fit` trên train nên trung bình dùng cho test là 7. Nếu gọi `fit_transform(test)`, điểm 7 lại bị biến thành khoảng -1,225, làm cùng một giá trị có cách biểu diễn không nhất quán.

## Câu 13

Tại sao gọi `fit_transform(X)` trước khi chia train/test là một lỗi nghiêm trọng?

A. Vì phép chia train/test không dùng được với dữ liệu số.  
B. Vì thống kê của toàn bộ dữ liệu, bao gồm phần test, đã được dùng để học scaler.  
C. Vì `fit_transform` luôn xóa cột mục tiêu.  
D. Vì test sẽ có nhiều dòng hơn train.

**Đáp án: B.** Quy trình này làm thông tin từ test lọt vào bước tiền xử lý, gọi là data leakage. Điểm đánh giá sau đó có thể cao giả tạo vì mô hình đã gián tiếp “biết” phân phối của test.

## Câu 14

Trong bài Titanic, lựa chọn nào phù hợp với `ColumnTransformer` đa luồng?

A. `Age` dùng StandardScaler; `SibSp`, `Parch` dùng RobustScaler; `Fare` dùng Yeo-Johnson; cột phân loại dùng One-Hot không scale.  
B. Tất cả cột dùng Box-Cox.  
C. Tất cả cột phân loại dùng RobustScaler.  
D. Chỉ chuẩn hóa `Fare`, bỏ qua toàn bộ cột còn lại.

**Đáp án: A.** Mỗi nhóm cột có đặc điểm khác nhau: `Age` gần chuẩn, biến đếm có ngoại lai, `Fare` lệch phải và có giá trị 0, còn cột phân loại cần mã hóa One-Hot.

## Câu 15

Với các cột One-Hot 0/1, khi nào có thể cân nhắc scale cả chúng thay vì giữ nguyên?

A. Khi dùng PCA và muốn các cột đóng góp trên thang đo phương sai công bằng hơn.  
B. Khi dùng Decision Tree trong mọi trường hợp.  
C. Khi muốn biến 0/1 thành giá trị thiếu.  
D. Khi dữ liệu chỉ có một mẫu.

**Đáp án: A.** Trong ví dụ Titanic, không scale thì PC1 gần như chỉ là `Fare`; scale tất cả giúp PCA kết hợp `Pclass`, `Fare` và `Sex` thay vì để cột Fare chi phối.

## Câu 16

Với Fashion-MNIST, chia pixel cho 255 có tác dụng gì và kết quả Logistic Regression trong notebook thay đổi ra sao?

A. Đưa pixel từ [0, 255] về [0, 1], accuracy tăng từ khoảng 0,772 lên 0,809.  
B. Đưa pixel về [0, 255] và accuracy giảm về 0.  
C. Xóa toàn bộ nền ảnh, accuracy luôn bằng 1.  
D. Đổi nhãn ảnh thành số thực, không ảnh hưởng mô hình.

**Đáp án: A.** Pixel vốn có giới hạn cứng 0–255 nên chia 255 là bước chuẩn hóa cơ bản. Thang đo gọn hơn giúp các mô hình tối ưu lặp học ổn định hơn.

## Câu 17

Ảnh Fashion-MNIST bị thay đổi độ sáng giữa các ảnh. Vì sao Z-score theo từng ảnh có thể hữu ích?

A. Nó làm giảm khác biệt về mức sáng chung giữa các ảnh bằng cách dùng trung bình và độ lệch chuẩn riêng của từng ảnh.  
B. Nó biến mọi ảnh thành cùng một nhãn.  
C. Nó chỉ giữ lại pixel lớn nhất.  
D. Nó thay thế ảnh bằng tên file.

**Đáp án: A.** Notebook cho thấy KNN trên ảnh có độ sáng khác nhau tăng từ khoảng 0,748 lên 0,797 khi chuẩn hóa theo từng ảnh. Cách này nhấn mạnh hình dạng tương đối thay vì độ sáng tuyệt đối.

## Câu 18

Trong xử lý UIT-VSFC, vì sao cần vừa chuẩn hóa Unicode NFC vừa chuẩn hóa vector TF-IDF bằng L2?

A. NFC giúp các chuỗi tiếng Việt có cách mã hóa thống nhất; L2 đưa độ dài vector các câu về 1.  
B. NFC dùng để xóa nhãn; L2 dùng để tạo ảnh.  
C. NFC chỉ dành cho số âm; L2 chỉ dành cho dữ liệu thời gian.  
D. Hai bước đều nhằm biến văn bản thành One-Hot.

**Đáp án: A.** Hai câu có thể hiển thị giống nhau nhưng mã Unicode NFC/NFD khác nhau. Sau đó, chuẩn hóa L2 giúp câu dài không có lợi thế chỉ vì vector có độ dài lớn hơn; KNN trong bài tăng từ 0,784 lên 0,824.

## Câu 19

Một file âm thanh có biên độ lớn gấp hơn 10 lần file khác chỉ vì người nói to hơn. Công thức chuẩn hóa đỉnh đúng là gì?

A. \(x' = x + \max|x|\)  
B. \(x' = x/\max|x|\)  
C. \(x' = x\times\max|x|\)  
D. \(x' = \log(x)\) bắt buộc cho mọi mẫu.

**Đáp án: B.** Chia cho biên độ tuyệt đối lớn nhất đưa mỗi đoạn ghi âm về khoảng xấp xỉ [-1, 1]. Nhờ vậy, mô hình ít bị chi phối chỉ bởi việc người nói to hay nhỏ.

## Câu 20

Khi chuẩn hóa tín hiệu UCI HAR gồm gia tốc kế và con quay hồi chuyển, vì sao notebook dùng Z-score theo từng kênh?

A. Mỗi kênh có trung bình và độ phân tán riêng; chuẩn hóa riêng giúp các kênh có tâm và độ rộng tương đương.  
B. Vì mọi kênh đều có cùng đơn vị và cùng phân phối.  
C. Vì Z-score chỉ hoạt động với nhãn hoạt động.  
D. Vì cần xóa ảnh trước khi đọc cảm biến.

**Đáp án: A.** Kênh `total_acc_x` có thể bị trọng lực kéo lệch lên khoảng 0,8. Dùng mean và std riêng cho từng kênh đưa các tín hiệu về thang so sánh phù hợp mà vẫn giữ cấu trúc của từng kênh.
