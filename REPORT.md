# Nguyễn Xuân Đạt (2A202603958) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & người dùng:** Phát hiện đồ bảo hộ lao động (PPE) và hành vi thiếu bảo hộ tại công trường xây dựng (`Object Detection`, 12 lớp: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`). Người dùng là kỹ sư an toàn lao động giám sát camera công trường để phát hiện sớm công nhân không đội mũ, không đeo kính, không mặc áo phản quang hoặc đi gần xe nâng.
- **Cái giá của lỗi & metric:** **Bỏ sót (False Negative)** đắt hơn nhiều so với báo nhầm (False Positive), vì bỏ sót một công nhân không đội mũ/không kính có thể dẫn tới tai nạn lao động, trong khi báo nhầm chỉ tốn vài giây giám sát viên kiểm lại camera. Vì vậy, bài dùng **`mAP50-95`** làm metric chính (đánh giá tổng thể cả định vị box và phân loại trên nhiều mức IoU) và **`Recall`** làm metric phụ (kiểm soát tỷ lệ bỏ sót trên 12 lớp).
- **Model & dữ liệu:** Dùng mô hình gọn nhẹ **Ultralytics YOLO26n** (`yolo26n.pt`, 2,51 triệu tham số, 5.9 GFLOPs) trên bộ dữ liệu công khai **`construction-ppe`** (nguồn Ultralytics Assets, giấy phép **CC BY 4.0**, 1.000 ảnh công trường). Chuẩn bị qua `tools/prepare_data.py --source construction-ppe` (seed chia = 0, downscale cạnh dài tối đa 960px), tách hoàn toàn không trùng lặp thành **600 ảnh `train` / 200 ảnh `val` (2.994 vật thật) / 200 ảnh `test` (2.997 vật thật)** — kiểm tra bằng hàm băm không có ảnh nào xuất hiện ở hai split.

## 2. Baseline

- **Cấu hình `base_s0`:** `model=yolo26n.pt`, `epochs=25`, `imgsz=416`, `batch=16`, `seed=0`, `workers=0`, `optimizer=AdamW`, `lr0=0.002`, lịch LR mặc định `linear` (`lrf=0.01`, warmup 3 epoch).
- **Optimizer & LR thật sự (đọc từ `runs/base_s0/results.csv`):** Không dùng `optimizer=auto` (vì Ultralytics sẽ tự ghi đè `lr0`). Với `optimizer=AdamW lr0=0.002`, đỉnh LR thật sự (`lr/pg0`) đạt **`0.001825`** tại epoch 3 (thấp hơn `0.002` vì lịch linear đã suy giảm ngay trong lúc warmup) và giảm tuyến tính về **`9.92e-05`** ở epoch 25.
- **Thiết bị & thời gian:** `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM, `torch 2.6.0+cu124`, `ultralytics 8.4.226`), chạy hết **`6.25 phút`** cho `base_s0`.
- **Kết quả Baseline trên `val` (`runs/base_s0/eval_val.json`):** `mAP50-95 = 0.4194`, `mAP50 = 0.6311`, `Precision = 0.8851`, `Recall = 0.5715`.
- **Lệnh chạy lại:**

```bash
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=25 imgsz=416 batch=16 seed=0 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong huấn luyện và LR của base_s0](runs/base_s0/n20_curves.png)

- **Đọc đường cong (`runs/base_s0/n20_curves.png`):**
  1. **Không bị overfit:** Cả `train/box_loss` (`1.89 → 1.39`) lẫn `val/box_loss` (`2.59 → 1.34`) đều giảm đều tới tận epoch 25; `val mAP50-95` đạt đỉnh ở 2 epoch cuối (`+0.004` trong 6 epoch cuối).
  2. **LR linear hạ sớm:** Từ epoch 4 trở đi `lr/pg0` giảm thẳng xuống chỉ còn một nửa ở epoch 14 (`0.00097`) dù mô hình chưa overfit, làm chậm tốc độ cải thiện ở nửa sau.
- **Phân tích lỗi theo lớp & 3 ảnh lỗi trên `val` (`figures/base_val_errors.png`):**
  - Các vật lớn đạt cao (`Person` `mAP50-95=0.729`, `vest` `0.608`, `forklift` `0.505`), nhưng **vật PPE nhỏ & lớp vi phạm `no_*` tụt mạnh**: `no_goggle` đạt **`Recall = 0.000`** (`mAP50-95 = 0.0036`, bỏ sót toàn bộ 68/68 vật!), `no_helmet` (`0.268`, `R=0.417`), `no_gloves` (`0.292`, `R=0.444`), `goggles` (`0.376`).
  - **Ca 1 (hàng 1):** Công nhân cúi người không đội mũ (`no_helmet`) bị nhận nhầm thành `goggles (0.5)` do thiếu chi tiết vùng đầu/mặt ở ảnh 416px.
  - **Ca 2 (hàng 2):** Hai công nhân đứng ngược sáng trước tấm pin mặt trời — model bỏ sót hoàn toàn cả 2 nhãn `no_goggle` kích thước nhỏ ở vùng mắt.
  - **Ca 3 (hàng 3):** Cảnh đông người gần xe nâng có nhiều vật che khuất một phần — model bỏ sót `no_goggle` và `no_vest`, chỉ bắt được các vật lớn (`Person`, `forklift`, `boots`).

![Phân tích 3 ca lỗi trên tập Validation của base_s0](figures/base_val_errors.png)

- **Ba giả thuyết kiểm được từ chẩn đoán:**
  - **H1 (Lịch LR — WSD):** Giữ LR cao ổn định 80% thời gian trước khi cooldown `1-sqrt` (`--schedule wsd --decay 0.2`) sẽ giúp mô hình hội tụ sâu hơn lịch `linear` trong cùng 25 epoch mà không tốn thêm phút GPU.
  - **H2 (Bảo toàn đặc trưng pretrained — LP-FT):** Đóng băng 10 tầng backbone trong 8 epoch đầu rồi mở khóa toàn bộ với `0.1 × lr0` (`--lpft 8 --freeze-layers 10`) sẽ giữ đặc trưng COCO ổn định hơn khi fine-tune trên tập nhỏ 600 ảnh.
  - **H3 (Độ phân giải đầu vào — `imgsz=640`):** Tăng độ phân giải từ `416` lên `640` (diện tích pixel gấp `2.37×`) sẽ khôi phục chi tiết các vật PPE nhỏ (`no_goggle`, `goggles`, `no_gloves`, `no_helmet`), tăng mạnh cả `val mAP50-95` lẫn `Recall`.

## 4. Thí nghiệm

Mỗi kỹ thuật ở `seed=0` chỉ đổi **đúng một yếu tố** so với `base_s0` (giữ nguyên model, dataset, 25 epoch, `batch=16`, `AdamW lr0=0.002`). Sau khi xác định `img640` thắng vượt trội ở `seed=0`, chạy thêm 2 seed ghép cặp (`seed=1`, `seed=2`) cho cả `base` và `img640` để kiểm tra độ ổn định trên 3 seed.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | `mAP50-95` (val) | `Recall` (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (`imgsz=416`, linear LR, `max lr=0.001825`) | Mốc chuẩn | 0.4194 | 0.5715 | 6.25 | Baseline seed 0 |
| `wsd_s0` | `--schedule wsd --decay 0.2` (`max lr=0.002000`) | H1: tránh linear hạ LR quá sớm | 0.4266 | 0.5848 | 5.86 | **Cải thiện nhẹ** (`+0.0072 mAP50-95`, `+0.0133 Recall`), nhanh tương đương |
| `lpft_s0` | `--lpft 8 --freeze-layers 10` (`stage2 lr=0.0002`) | H2: giữ đặc trưng COCO giai đoạn đầu | 0.3903 | 0.5391 | 5.89 | **Thất bại** (`-0.0291 mAP50-95`): 11/12 lớp PPE là lớp mới ngoài COCO nên `lr=0.0002` ở 17 epoch sau quá nhỏ để backbone thích nghi |
| `img640_s0` | `imgsz=640` (từ `416`, cùng `max lr=0.001825`) | H3: cứu chi tiết vật PPE nhỏ | 0.5090 | 0.6657 | 8.36 | **Thắng vượt trội** (`+0.0896 mAP50-95`, `+0.0941 Recall`), tốn thêm 2.1 phút (+34%) |
| `base_s1` | Baseline ở `seed=1` | Ghép cặp seed 1 | 0.4214 | 0.5726 | 5.90 | Mốc chuẩn seed 1 |
| `img640_s1` | `imgsz=640` ở `seed=1` | Ghép cặp seed 1 cho H3 | 0.5064 | 0.6732 | 8.24 | Tăng ổn định (`+0.0850 mAP50-95`, `+0.1006 Recall`) |
| `base_s2` | Baseline ở `seed=2` | Ghép cặp seed 2 (bonus ≥ 3 seed) | 0.4271 | 0.5808 | 5.55 | Mốc chuẩn seed 2 |
| `img640_s2` | `imgsz=640` ở `seed=2` | Ghép cặp seed 2 cho H3 | 0.5115 | 0.6646 | 8.27 | Cao nhất trên val (`+0.0844 mAP50-95`, `+0.0837 Recall`) |

![So sánh đường cong 4 cấu hình ở seed 0](figures/s0_curves.png)

- **Giải thích tác dụng của từng kỹ thuật:**
  - **`img640` (H3 — xác nhận mạnh):** Chi tiết theo lớp ở `seed=0` cho thấy `goggles` tăng từ `0.376 → 0.598` (`+0.222`), `helmet` từ `0.487 → 0.621` (`+0.134`), `gloves` từ `0.445 → 0.557` (`+0.112`), `no_helmet` từ `0.268 → 0.343`, và `no_goggle` thoát khỏi mức 0 (`Recall 0.000 → 0.107`). Chi phí chỉ tăng ~2.4 phút/run (~+40% thời gian GPU).
  - **`wsd` (H1 — xác nhận nhẹ):** Đường `val mAP50-95` của `wsd_s0` còn đang dốc lên ở 6 epoch cuối (`+0.023`) sau pha cooldown `1-sqrt`, cho thấy WSD có lợi nhưng biên độ nhỏ hơn rất nhiều so với nút cổ chai độ phân giải ở 416px.
  - **`lpft` (H2 — bác bỏ trong ngân sách 25 epoch):** Trên đồ thị `s0_curves.png`, đường xanh (`lpft_s0`) phẳng sớm ngay khi bước vào giai đoạn 2 vì `lr0 × 0.1 = 0.0002` (kết thúc ở `1.36e-05`) quá thấp để cập nhật sâu backbone cho các vật bảo hộ chuyên biệt chưa có trong COCO.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: img640

So sánh ghép cặp giữa `base` và `img640` trên **3 seed `[0, 1, 2]`** (cùng thứ tự dữ liệu và khởi tạo head theo từng seed; log lưu tại `runs/compare_base_vs_img640_val_map50_95.json` và `runs/compare_base_vs_img640_val_recall.json`):

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/img640_s*" --metric map50_95
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.4194  B 0.5090  B-A +0.0896
  seed 1:  A 0.4214  B 0.5064  B-A +0.0850
  seed 2:  A 0.4271  B 0.5115  B-A +0.0844
mean B-A +0.0863   [min, max] of 3 paired differences [+0.0844, +0.0896] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/img640_s*" --metric recall
metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5715  B 0.6657  B-A +0.0941
  seed 1:  A 0.5726  B 0.6732  B-A +0.1006
  seed 2:  A 0.5808  B 0.6646  B-A +0.0837
mean B-A +0.0928   [min, max] of 3 paired differences [+0.0837, +0.1006] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

![So sánh val mAP50-95 của base và img640 trên 3 cặp seed](runs/val_bars.png)

- **Đọc kết quả đúng mức:** Trên cả 3 cặp seed, `img640` đều vượt `base` cùng một chiều với khoảng `[min, max]` tách xa 0 rất rộng: **`[+0.0844, +0.0896]`** ở `mAP50-95` (độ rộng chỉ `0.0052`) và **`[+0.0837, +0.1006]`** ở `Recall` — không hề đánh đổi Recall lấy Precision hay mAP. Tuy nhiên với `n = 3` cặp seed, giá trị `sign-flip p` nhỏ nhất về mặt toán học chỉ có thể là `0.250` (chưa đủ số seed để tính 95% bootstrap CI), nên ta kết luận là **tín hiệu cải thiện rất lớn, đồng nhất qua cả 3 seed và đáng chốt để đo test một lần**, chứ không tuyên bố "chứng minh thống kê ở mức p < 0.05".

## 6. Ngưỡng

- **Quy tắc chọn trên `val`:** Chọn checkpoint `img640_s2` (có `val mAP50-95 = 0.5115` cao nhất trong 3 seed trên `val`). Vì ứng dụng giám sát an toàn công trường ưu tiên hạn chế bỏ sót vi phạm PPE (lỗi FN nguy hiểm hơn FP), chọn quy tắc **`--rule recall --target 0.70`** qua `tools/calibrate.py runs/img640_s2 --rule recall --target 0.70` (lưu tại `runs/img640_s2/threshold.json`):
  - **Ngưỡng chọn trên `val` (`conf = 0.2002`):** `Precision = 0.7585`, `Recall = 0.7007` (đạt mục tiêu `Recall ≥ 0.70`).
  - **So với mặc định thư viện (`conf = 0.2503`):** `Precision = 0.8068`, `Recall = 0.6818`.
- **Khuyến nghị triển khai cho người dùng ở mục 1:** Giảm ngưỡng từ `0.25` xuống **`0.20`** giúp tăng thêm gần `+2 điểm %` Recall (giảm bỏ sót công nhân thiếu bảo hộ) với mức đánh đổi chấp nhận được ở Precision (`0.81 → 0.76`, tức khoảng 1/4 cảnh báo cần kỹ sư an toàn liếc xác nhận lại). Nếu công trường lắp nhiều camera quá tải cảnh báo, có thể chuyển về ngưỡng tối ưu F1 (~0.25–0.30).

![Precision, Recall và F1 theo ngưỡng confidence trên val của img640_s2](runs/img640_s2/threshold.png)

## 7. Test (một lần)

- **Mô hình & ngưỡng đã khóa:** Checkpoint `runs/img640_s2/weights/best.pt` với ngưỡng `threshold = 0.2002` (đọc tự động từ `runs/img640_s2/threshold.json`).
- **Số lượt đo test theo `runs/TEST_LOG.txt`:** **`1 lần`** (`2026-12-04 12:19:29  img640_s2  threshold=0.2002`).
- **Kết quả trên tập `test` (`200 ảnh`, `2.997 vật thật`, lưu tại `runs/img640_s2/eval_test.json`):**

| Tập đo (`img640_s2`, `conf = 0.2002`) | `mAP50-95` | `mAP50` | `Precision @ 0.20` | `Recall @ 0.20` | Tốc độ suy luận (RTX 3050) |
|---|---:|---:|---:|---:|---:|
| Validation (`200 ảnh`, `2.994 vật`) | 0.5115 | 0.7250 | 0.7585 | 0.7007 | 6.5 ms/ảnh |
| **Test (`200 ảnh`, `2.997 vật`)** | **0.5160** | **0.7240** | **0.7442** | **0.7050** | **8.8 ms/ảnh** |
| Chênh lệch (`Test - Val`) | `+0.0045` | `-0.0010` | `-0.0143` | `+0.0043` | — |

- **Nhận xét:** Kết quả `test` gần như trùng khớp `val` (`mAP50-95` nhỉnh hơn `+0.0045`, `Recall` đạt `0.7050`, giữ vững mục tiêu an toàn `≥ 0.70`, `Precision` chỉ giảm nhẹ `0.0143`). Điều này khẳng định tập chia không bị rò rỉ và ngưỡng `0.2002` chọn trên `val` tổng quát hóa rất tốt sang 200 ảnh chưa từng thấy.

## 8. Hạn chế và bước tiếp

- **Hạn chế hiện tại:**
  1. **Chỉ có 3 seed ghép cặp và 25 epoch:** 3 seed cho phép thấy hướng và độ ổn định nhưng chưa đủ `n ≥ 5` để tính 95% bootstrap CI (`p` tối thiểu mới là `0.250`); đường cong `img640_s0` vẫn đang nhích lên ở epoch 25 (`+0.010` trong 6 epoch cuối), nghĩa là chưa khai thác hết trần hội tụ.
  2. **Lớp siêu nhỏ và hiếm vẫn yếu:** Ngay cả ở `640px`, `no_goggle` mới đạt `mAP50-95 ≈ 0.03` (`Recall ≈ 0.10`) vì vùng mắt không kính quá nhỏ và chỉ có vài chục mẫu mỗi split.
  3. **Một nguồn dữ liệu & chưa tách nguồn theo công trường:** `construction-ppe` không có nhãn siêu dữ liệu theo công trường/video để chia theo địa điểm, nên nếu triển khai sang một công trường mới có góc camera cao hơn hoặc ban đêm thì sai số có thể tăng.
  4. **Chưa đo tốc độ/recall sau nén ONNX INT8:** Mới đo suy luận PyTorch FP16/FP32 trên GPU (`8.8 ms/ảnh`).
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn, việc làm ưu tiên nhất:**
  1. **Bổ sung 500 ảnh tập trung vào các ca khó (`no_goggle`, `no_helmet`, `no_gloves`)** chụp ở góc camera thật của công trường (cả ban đêm/ngược sáng), chia split theo công trường/video.
  2. **Thử tổ hợp có kiểm chứng trên 5 seed:** Kết hợp hai kỹ thuật đều mang tín hiệu dương ở thí nghiệm này (`imgsz=640` + `--schedule wsd --decay 0.2`, nâng lên `50–60 epoch` và thử `imgsz=800` hoặc cắt crop vùng đầu người cho nhánh phân loại `goggles/no_goggle`).
  3. **Export ONNX / TensorRT INT8** để đo trực tiếp mức đánh đổi giữa tốc độ edge device và Recall trên lớp vi phạm `no_*`.

## 9. Cách chạy lại

- **Môi trường thực nghiệm:** Windows 11, Python `3.12.10`, `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `ultralytics 8.4.226`, GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM).
- **Lệnh đầy đủ từ repo sạch đến bảng Mục 4, so sánh Mục 5, ngưỡng Mục 6 và kết quả Test Mục 7:**

```bash
# 0. Cài thư viện (trên Windows GPU NVIDIA cài thêm torch/torchvision CUDA trước nếu cần)
python -m pip install -r requirements.txt

# 1. Chuẩn bị dữ liệu sạch 600 / 200 / 200
python tools/prepare_data.py --source construction-ppe

# 2. Baseline (seed 0) + chẩn đoán
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=25 imgsz=416 batch=16 seed=0 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
python tools/plots.py runs/base_s0

# 3. Thử 3 kỹ thuật đơn yếu tố ở cùng seed 0
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=25 imgsz=416 batch=16 seed=0 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name lpft_s0 --lpft 8 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=25 imgsz=416 batch=16 seed=0 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name img640_s0 data=data/construction-ppe/data.yaml epochs=25 imgsz=640 batch=16 seed=0 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/img640_s0 --data data/construction-ppe/data.yaml

# 4. Chạy ghép cặp thêm seed 1 và seed 2 (tổng 3 cặp seed)
python tools/train.py --name base_s1 data=data/construction-ppe/data.yaml epochs=25 imgsz=416 batch=16 seed=1 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml
python tools/train.py --name img640_s1 data=data/construction-ppe/data.yaml epochs=25 imgsz=640 batch=16 seed=1 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/img640_s1 --data data/construction-ppe/data.yaml

python tools/train.py --name base_s2 data=data/construction-ppe/data.yaml epochs=25 imgsz=416 batch=16 seed=2 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/base_s2 --data data/construction-ppe/data.yaml
python tools/train.py --name img640_s2 data=data/construction-ppe/data.yaml epochs=25 imgsz=640 batch=16 seed=2 optimizer=AdamW lr0=0.002 workers=0
python tools/evaluate.py runs/img640_s2 --data data/construction-ppe/data.yaml

# 5. So sánh ghép cặp trên val, vẽ biểu đồ, chọn ngưỡng an toàn trên val và đo test 1 lần
python tools/compare.py --a "runs/base_s*" --b "runs/img640_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/img640_s*" --metric recall
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/lpft_s0 runs/img640_s0 --out figures/s0_curves.png
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/img640_s0 runs/img640_s1 runs/img640_s2 --bars --out runs/val_bars.png
python tools/calibrate.py runs/img640_s2 --rule recall --target 0.70
python tools/evaluate.py runs/img640_s2 --data data/construction-ppe/data.yaml --split test --final --reuse

# 6. Kiểm tra hồ sơ nộp bài
python verify.py
```
