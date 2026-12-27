# Phát hiện gian lận giao dịch thẻ tín dụng

**Khai phá dữ liệu · Nhóm 8** &nbsp;|&nbsp; [Báo cáo PDF](docs/bao-cao.pdf) · [Kết quả 11 lượt nộp](results/submissions.csv) · [Tải dữ liệu](https://www.kaggle.com/competitions/playground-series-s6e11/data)

Đồ án sử dụng dữ liệu từ cuộc thi [Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) trên Kaggle (Playground Series S6E11).

Chỉ 11.689 trong 699.960 giao dịch huấn luyện là gian lận (1,67%). Nếu ngân hàng chỉ có thể kiểm tra một phần nhỏ giao dịch, nên ưu tiên những giao dịch nào? Đồ án dùng 24 thuộc tính để xếp hạng rủi ro và đánh giá thứ tự này bằng ROC-AUC.

## Kết quả chính

Trong các thí nghiệm ở Chương 4, hồi quy logistic đạt ROC-AUC **0,94192** trên tập đặc trưng ban đầu. Mã hóa mục tiêu theo giá trị, chữ số và cặp thuộc tính đưa điểm lên **0,95030**. Tầng cây học phần dư nâng điểm thêm **0,00028**. Phần lớn cải thiện đến từ cách biểu diễn dữ liệu.

Bảng dưới trích ba lượt nộp của đội Kaggle *tan luu* trong Chương 5. Các điểm này thuộc hệ thống kết hợp nhiều mô hình.

| Lượt | Cấu hình | CV | Public | Private |
| ---: | --- | ---: | ---: | ---: |
| 5 | 60 mô hình tự huấn luyện | 0,951941 | 0,95214 | 0,94897 |
| 10 | 180 mô hình, hai cách chuẩn hóa thứ hạng | 0,952715 | 0,95343 | 0,94974 |
| 11 | Thêm mô hình ngôn ngữ của monya1 | 0,952726 | 0,95341 | **0,94975** |

Lượt 11 đạt hạng **9/3.768** trên bảng Private theo báo cáo. Trong 181 thành phần có 116 bộ dự đoán được các thí sinh khác chia sẻ công khai. Phụ lục B ghi các nguồn chính. Cột `equivalent_private_rank` trong tệp CSV cho biết hạng tương ứng nếu chọn từng lượt làm bài cuối.

## Chạy thử trên CPU

Dùng Python 3.12 và chạy các lệnh sau từ thư mục gốc. Ví dụ dưới đây dùng PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Trên Linux hoặc macOS, thay dòng kích hoạt bằng `source .venv/bin/activate`. Bộ kiểm thử mặc định dùng dữ liệu giả lập. Các nhóm `integration`, `network` và `memory` cần dữ liệu, kết nối mạng hoặc điều kiện bộ nhớ riêng.

### Huấn luyện LightGBM

1. Tải và giải nén [dữ liệu cuộc thi](https://www.kaggle.com/competitions/playground-series-s6e11/data) để có `data/train.csv` và `data/test.csv`. Giữ nguyên thứ tự dòng và định dạng CSV.
2. Chạy hai lệnh sau.

```shell
python src/prepare_data.py
python eda/01_cv_and_baseline.py
```

Bước đầu kiểm tra ID và nhãn, chuyển dữ liệu sang Parquet rồi chia 5 fold phân tầng với seed 42. Bước tiếp theo kiểm tra mức độ khác biệt giữa tập huấn luyện và tập kiểm thử, sau đó so sánh hai cấu hình LightGBM trên 24 thuộc tính.

Mỗi giao dịch huấn luyện nhận một dự đoán từ mô hình chưa học giao dịch đó (out-of-fold, viết tắt là OOF). Script in ROC-AUC và lưu hai mảng dự đoán vào `oof/baseline_lgb_raw_oof.npy` và `oof/baseline_lgb_l4_raw_oof.npy`.

## Đọc mã nguồn

| Thư mục | Nội dung |
| --- | --- |
| [eda/](eda/) | [Thống kê dữ liệu](eda/deep_data_mining_stats.json), phân tích phân phối, so sánh các nhóm đặc trưng và mô hình |
| [src/](src/) | [Tạo đặc trưng](src/sovereign_local_pipeline.py), [kiểm tra dự đoán](src/validation_suite.py), [kết hợp mô hình](src/research_nested_ensemble.py) và [phân tích lỗi](src/error_case_anatomy.py) |
| [kernels/](kernels/) | Các script huấn luyện trên GPU hoặc TPU, gồm CatBoost, RealMLP, TabM và GPT-2 |
| [tests/](tests/) | Kiểm thử chia fold, mã hóa, xếp hạng, kết hợp mô hình và kiểm tra tệp nộp |
| [docs/](docs/) và [results/](results/) | Báo cáo và điểm từng lượt nộp |

## Phạm vi tái lập

- Hai tệp CSV của cuộc thi đủ để chạy ví dụ LightGBM. Một số phân tích bổ sung cần bộ dữ liệu gốc 20.000 dòng tại `data/original/credit_card_fraud_2026.csv`.
- Các script trong `kernels/` có yêu cầu phần cứng và thư viện riêng. Một số bước tải mô hình từ Hugging Face hoặc cần Kaggle CLI. Các bước ghép dự đoán cuối cần thêm tệp OOF, dự đoán trên tập kiểm thử và bộ nhớ đệm từ các lần chạy trước.
- Kho này lưu mã nguồn thí nghiệm của đội và báo cáo. Bộ script dựng báo cáo `report/scripts` được nhắc ở Phụ lục A, dữ liệu thô và các bộ dự đoán bên ngoài không đi kèm. Vì vậy, quy trình trên chỉ tái chạy phần chuẩn bị dữ liệu và mô hình cơ sở.
