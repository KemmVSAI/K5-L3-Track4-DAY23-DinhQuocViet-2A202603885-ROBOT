# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Dinh Quoc Viet
- MSSV: 2A202603885
- Nhánh chính: ROBOT
- Dùng AI thế nào (nếu có): Dùng Claude Code để giải thích khái niệm (Kalman dạng Joseph, luật trộn BoT-SORT, cách TrackEval tính HOTA/IDF1), gỡ lỗi 3 test đỏ đầu (chiều giao của IoU, thứ tự sort của greedy, cặp bị gate phải giữ INF), chạy lệnh lab, và soạn báo cáo từ số trong `results.json`. Mọi dòng trong `solution.py` và mọi kết luận dưới đây đã được tôi kiểm tra lại và tôi tự giải thích được.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `27 passed in 1.39s`

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): Khó nhất là TODO 4 `associate`, vì nhánh Hungarian có cạm bẫy thứ tự: phải thay ô `> max_cost` bằng `INF_COST` **trước** khi gọi `linear_sum_assignment`, nếu lọc sau khi giải thì bài toán `[[0.49, 0.51], [0, 0.49]]` với `max_cost = 0.5` sẽ ghép (0,0) mất cặp (1,1) hợp lệ. Lỗi đầu tiên của tôi ở TODO 4 (bản greedy) là đảo dấu cost khi sort (`-cost`), khiến greedy chọn cặp **đắt nhất** trước ra `[(0, 0)]` thay vì cặp rẻ nhất `(1, 0)` — sort phải theo cost tăng dần. (Ngoài ra TODO 7 tôi từng chia `d_app/2` cả ô "vô dụng" và phép IoU tôi từng lấy `left = min` — cả hai đều do đọc đề không kỹ, test bắt ngay.)

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):

> Tôi đoán HOTA tốt nhất ở mức q trung bình (0.6) và r khoảng 0.03 vì q nhỏ quá thì KF không theo nổi người đi bộ đổi hướng và cú quay robot, q lớn quá thì dự đoán nhảy theo nhiễu đo làm liên kết xấu; r phải khớp nhiễu detector thật của mô phỏng, nếu r quá nhỏ bộ lọc quá tin detection bị che, NIS sẽ vượt xa 4, còn r quá lớn thì track chậm và tụt DetA. NIS_mean của cấu hình khớp nhất phải gần 4 (số chiều phép đo).

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | q 0.6 · r 0.06 | 0.310 | 0.308 | 2.434 |
| chọn | q 1.2 · r 0.015 | 0.334 | 0.329 | 12.643 |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 4 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa? NIS_mean của cấu hình chọn là 12.64, gấp hơn 3 lần kỳ vọng 4 của phép đo 4 chiều → bộ lọc **tự tin quá** (Q, R nhỏ hơn nhiễu thật của dữ liệu), nên S nhỏ đi, sai lệch đo chuẩn hoá phình to. Hướng NIS đi đúng chiều giải thích này: r càng lớn (tin đo ít hơn, S càng lớn) NIS càng nhỏ — từ 23.3 (r 0.015) xuống 1.59 (q 1.2 · r 0.06); cấu hình duy nhất có NIS trong vùng trung thực (≈ 2–4) là `q 1.2 · r 0.03` (NIS 4.36) và `q 2.4 · r 0.03` (NIS 3.05), tuy nhiên HOTA của chúng chỉ hơn cấu hình chọn 0.000–0.001 nên runner vẫn chọn theo HOTA. Lưu ý NIS chỉ tính trên các lần update **đã ghép** sau khi gate, nên gate cùng việc gán cặp đã loại bớt chính những lần lệch lớn nhất — NIS thực của toàn bộ phép đo còn cao hơn con số ghi ở bảng.
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích. Có — cùng tỉ lệ q/r = 20: HOTA 0.321 (q 0.3 · r 0.015) / 0.321 (q 0.6 · r 0.03) / 0.321 (q 1.2 · r 0.06) gần như không đổi, nhưng NIS đổi khổng lồ: 23.3 → 5.99 → 1.59. Cùng tỉ lệ q/r = 40: HOTA 0.329/0.329/0.330, NIS 16.7 → 4.36 → 1.15. Giải thích: trong KF tuyến tính, chỉ **tỉ lệ** Q/R quyết định gain K và x' — nên HOTA (phụ thuộc sai số vị trí và việc ghép cặp) gần như chỉ theo q/r; còn NIS đo độ khớp giữa S = HPHᵀ + R và hiệp phương sai sai lệch **thật**, phụ thuộc giá trị tuyệt đối của R: R nhỏ làm S quá nhỏ, NIS phình; R lớn làm S lớn, NIS co. Điều này cũng cho thấy vì sao không thể chọn cấu hình chỉ bằng NIS: cấu hình NIS đẹp nhất (r 0.06) có HOTA thấp hơn vì gain K nhỏ làm track trễ.
- Dự đoán đúng hay sai, ở điểm nào, và vì sao? Đoán **hơi sai**: tôi đoán tối ưu ở q 0.6 · r 0.03, thực tế HOTA tăng dần theo q và giảm theo r, chọn được `q 1.2 · r 0.015` (biên lưới). Cơ chế tôi bỏ sót: trong lab này detector báo box khớp rất sát (MOTP 0.87) nhưng người đổi hướng nhanh và robot quay, nên **nhiễu quá trình** mới là nút cổ — q cần lớn hơn tôi nghĩ; còn r nhỏ không làm liên kết xấu như tôi lo vì gate IoU (không phụ thuộc r) mới là lớp lọc cặp chính. Phần đoán về chiều của NIS theo r thì đúng.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):

> Tôi đoán bậc tăng HOTA nhiều nhất là + ByteTrack 2 tầng vì người bị che (cột, người đi cắt) tạo detection điểm thấp mà tầng 1 bỏ sót, ByteTrack cứu được các cặp này nên DetA và AssA cùng tăng. Hungarian hơn greedy chỉ một chút vì sau gate IoU 0.2 mỗi track thường còn rất ít ứng viên nên hai cách gán hiếm khi khác nhau, chỉ khác khi hai track tranh cùng một detection. CMC (+ bù camera) tăng mạnh ở khung robot quay vì dự đoán không bị trượt ngang ~30px/khung nữa. Ngoại hình giúp nhỏ hơn vì cảnh có hai người mặc giống nhau và ma-nơ-canh làm feature bị đánh lừa. Ở dense, các bậc tăng ít hơn vì người chồng nhau nhiều hơn, IoU và ngoại hình cùng bế tắc.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.328 | 0.383 | 120.75 | 0.274 |
| IoU · Hungarian · 1 tầng | 0.328 | 0.382 | 120.25 | 0.273 |
| + ByteTrack 2 tầng | 0.329 | 0.381 | 123.25 | 0.286 |
| + ngoại hình (ReID) | 0.337 | 0.392 | 113.00 | 0.288 |
| + bù chuyển động camera | 0.403 | 0.439 | 82.75 | 0.345 |
| + ReID + CMC | 0.418 | 0.457 | 76.00 | 0.351 |

- Bậc tăng HOTA nhiều nhất và cơ chế: **+ bù chuyển động camera (CMC)**: +0.075 HOTA (0.337 → 0.403) trên eval normal, mạnh hơn mọi bậc khác cộng lại (ByteTrack chỉ +0.001, ngoại hình +0.008). Cơ chế: robot quay 0.5 rad/s × 0.1 s ≈ 30 px/khung, box dự đoán (từ vận tốc trong ảnh) trượt lệch khỏi người thật đúng cú quay đó, gate IoU 0.2 đánh rơi cặp và track chết → sinh ID mới. Warp tâm box bằng homography từ yaw odometry đưa dự đoán về đúng chỗ người đứng nên gate lại mở, mọi bậc sau hưởng lợi: DetA 0.491 → 0.584 và IDSW 113 → 82.75 cùng lúc. Dự đoán của tôi sai ở chỗ cho ByteTrack là bậc lớn nhất.
- Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?): Hungarian − greedy chỉ +0.000 HOTA (0.3276 vs 0.3276, IDF1 0.383 vs 0.382, IDSW 120.75 vs 120.25) — gần như bằng nhau. Vì sau gate IoU ≥ 0.2, mỗi box dự đoán (dự đoán tốt, MOTP 0.87) chỉ còn 1–2 detection qua gate trong bán kính đó, bài toán gán thực tế gần như không có xung đột để greedy sai; hai thuật toán chỉ khác nhau khi một track và một detection cùng "muốn" cặp của nhau (`[[1,2],[2,100]]`), hiếm trong cảnh này. Ở dense cũng vậy (0.2738 vs 0.2729, chênh 0.001).
- `dense` có đổi kết luận không: Không — thứ tự bậc giữ nguyên, bậc lớn nhất vẫn là CMC (+0.056, 0.288 → 0.345), tổng HOTA thấp hơn normal ~0.06 vì nhiều người hơn → chồng nhau nhiều hơn, FN và IDSW đều tăng (IDSW 229.5 ở bậc 1). Kết luận về cơ chế (quay camera là nguyên nhân chính, gán thuật toán là phụ) đứng vững ở cả hai mật độ.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):

> Tôi đoán n_init nhỏ (1) làm FP tăng vì track mở ngay từ detection nhiễu và ma-nơ-canh nhưng đổi ID ít đi vì người bị che ngắn được giữ lại sớm hơn; n_init lớn (5) thì FP ít nhưng người thật mới xuất hiện bị chậm confirm nên FN tăng. max_age ngắn (5) xoá track nhanh khi người bị cột che >0.5s nên IDSW tăng mạnh; max_age dài (60) giữ track xuyên qua lúc che lâu nên IDSW giảm nhưng track ma coasting lâu dễ ghép nhầm người khác và FP tăng nhẹ. Chọn tốt nhất có lẽ là n_init 3, max_age 30-60: IDSW thấp hơn mặc định mà FP không tăng vọt.

- Cấu hình chọn, FP và IDSW so với mặc định (eval): Chọn `n_init 1 · max_age 30`: HOTA eval 0.4394 so với 0.4179 của mặc định `n_init 3 · max_age 30`. **FP tăng chỉ 4.75 → 4.75 (ngang), IDSW tăng 76.0 → 87.0 (+11)**, DetA 0.585 → 0.622, MOTA 0.658 → 0.700.
- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): `n_init` nhỏ thì **FP gần như không tăng như tôi đoán** (FP 4.75 ở cả hai — FP còn lại chủ yếu ma-nơ-canh có điểm cao, track nó confirm sau 1 khung vẫn chỉ thêm ~1 FP) nhưng IDSW tăng: track vừa mở chưa kịp học vận tốc nên dễ bị kéo về detection khác khi người cắt nhau. `n_init` lớn (5) thì FP giảm nhẹ nhưng DetA tụt mạnh (0.507–0.532) vì người thật mới vào bị giữ ở tentative và track tentative không được xuất ra output — FN tăng. `max_age` dài hơn 30 (60) chỉ đổi được 0.002 HOTA với rủi ro track ma; `max_age` ngắn (5) thảm hoạ ở mọi `n_init` (HOTA 0.347–0.383, IDSW tới 92.25) vì người bị cột che lâu hơn 0.5 s rất phổ biến. Dự đoán đúng về chiều của max_age, sai về mức độ FP của n_init=1 — thực tế nó là lưới đổi được nhiều HOTA nhất.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_29 / reentry_30plus / while_turning / lookalike), tổng hợp từ `results/diagnose_tuning_events.csv` (cấu hình sau C, `n_init 1 · max_age 30`, có ReID + CMC):

| tổng 4 seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike |
|---|---:|---:|---:|---:|---:|---:|
| | 376 | 27 | 178 | 171 | 264 | 34 |

- Loại đổi ID nhiều nhất và giải thích: **gap_2_29 (178/376, 47%)** — mất dấu 0.2–2.9 s, thường là người bị cột che hoặc đi cắt nhau; nhưng ngay sau nó là **reentry_30plus (171/376, 45%)** — mất hơn 3 s, tức người ra khỏi khung hình khi robot quay rồi quay lại, track đã bị xoá (max_age 30 khung) nên khi người quay về phải mở ID mới. Hai nhóm này chiếm 92%; swap_0gap (hai người cắt nhau đổi ngay) chỉ 27. Cờ `while_turning` đi kèm 264/376 (70%) sự kiện — khớp cơ chế ở B: cú quay là nguyên nhân gốc của phần lớn mất dấu. Cờ `lookalike` chỉ 34/376: ngoại hình (đã bật ở cấu hình này) ít bị người mặc giống nhau đánh lừa hơn tôi lo.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem, kèm ảnh nếu có: seed **220401, t = 9.6 s, người 18: ID 3 → ID 22**, mất dấu 81 khung (8.1 s), cờ `while_turning` (dòng đầu của nhóm reentry trong `results/diagnose_tuning_events.csv`, xem `results/view_tuning0_normal.html` ở thời điểm 9.6 s): robot quay, người đi ra mép ảnh, track 3 chết vì vượt max_age sau 3 s coasting; robot quay lại thấy người cũ → mở track mới ID 22. Đó chính là dạng lỗi mà ReID dài hạn trong D aimed at.
- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): Cần **bộ nhớ danh tính ngoài vòng đời track** — đặc trưng ngoại hình + thời điểm xoá của track đã chết (gallery), để detection mới được so ngược với "người từng thấy" thay vì luôn mở ID mới; kèm theo đó là ước lượng chuyển động **trong hệ world** (dùng odometry để đưa box về khung cố định) chứ không chỉ trong ảnh, để ID còn sống sót qua cả những lần quay dài. Với nhóm gap_2_29 thì cần nhận diện việc che tạm thời (không tính vận tốc từ các cặp ghép sau gate chặt) để dự đoán không trôi trong lúc bị cột che.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`):

> Giả thuyết: bật reid_memory (nhớ đặc trưng track đã xoá) sẽ giảm IDSW và tăng IDF1 nhiều nhất vì từ diagnose, nhóm reentry_30plus (mất dấu hơn 3s, người ra khỏi khung khi robot quay rồi quay lại) chiếm phần lớn lần đổi ID, mà tracker hiện tại không có cách lấy lại ID cũ. Tôi chọn khoá reid_memory=300 (nhớ 30 giây) kèm reid_dist 0.15, thêm output_coast=2 để track đang coasting 2 khung vẫn được xuất giúp DetA khi người bị cột che thoáng qua. Cảnh báo: hai người mặc giống nhau (lookalike chiếm ~180/376 sự kiện) có thể bị re-ID nhận nhầm làm IDSW tăng ngược, nên tôi đo cả HOTA lẫn IDSW trên cả normal và dense để kết luận trung thực.

- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`:
  1. `reid300` — `reid_memory=300, reid_dist=0.15, output_coast=2` (hai thay đổi): HOTA tuning normal **0.534**, IDSW 89.25 → 57.25, nhưng FP 23.5 → **155**. Tôi tách biến: FP tăng vọt gần như chắc do `output_coast=2` xuất track đang coasting (tạo box trùng FP) chứ không phải re-ID, nhưng vì D chỉ nên là một thay đổi chính nên tôi bỏ `output_coast` và rút ngắn bộ nhớ.
  2. `reid90` — chỉ **một** thay đổi `reid_memory=90` (nhớ 9 s, đủ dài so với quãng mất dấu thực tế — reentry trong diagnose mất 3–12 s): HOTA tuning normal 0.467 (FP giữ nguyên 23.5, IDSW 72). Chọn nhãn này để `--final` vì nó sạch về phạm vi thay đổi, FP không tăng, và HOTA thấp hơn reid300 chủ yếu là phần góp của output_coast chứ không phải của re-ID.
- Thay đổi (nội dung tệp JSON): `configs/D-reid90.json` = `{"reid_memory": 90}` (cấu hình nền là cấu hình chọn ở C: `q 1.2, r 0.015, appearance=True, cmc=True, n_init=1, max_age=30`).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.412 | 0.358 | 0.439 | 0.367 | 87.0 |
| của mình (`reid90`, nhãn đã `--final`) | 0.467 | 0.393 | 0.470 | 0.396 | 73.0 |

- Kết luận và cơ chế (kể cả khi không cải thiện): **Giả thuyết đúng**. `reid_memory=90` trên eval: HOTA normal 0.4394 → **0.4701** (+0.031), IDF1 0.4692 → **0.5227** (+0.054), IDSW 87 → **73** (−14), trong khi DetA 0.6221 → 0.6216 (ngang) và FP 4.75 → 4.75 (ngang) — tức toàn bộ phần tăng đến từ **liên kết**: người ra khỏi khung rồi quay lại (nhóm reentry_30plus, 45% lần đổi ID) được so với gallery đặc trưng EMA của track đã xoá trong 9 s gần nhất, khớp dưới ngưỡng 1−cos ≤ 0.15 thì nhận lại ID cũ, và `_new` của tracker cho track được nhận lại đi thẳng vào "confirmed" nên không tụt output. Dense cũng tăng đồng đều (0.3668 → 0.3959, IDSW 161 → 142.25). Cảnh báo lookalike trong dự đoán chưa thành hiện tượng: IDSW giảm ở cả hai mật độ, vì ngưỡng 0.15 chặt và gallery chỉ chứa track đã xoá nên hai người giống nhau đang cùng ở trong khung không được so với nhau; tuy nhiên nhìn từng sự kiện thì vẫn còn vài lần nhận nhầm tiềm năng (lookalike 34 sự kiện), và IDF1 chưa đầy 0.53 cho thấy mất ID còn nhiều — một re-ID dùng thêm vị trí world (không chỉ ngoại hình) có thể an toàn hơn.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: Ở thang B (eval normal), bậc "+ ByteTrack 2 tầng" so với "IoU · Hungarian 1 tầng": MOTA tăng 0.5142 → **0.5431** (+2.9 điểm) nhưng IDF1 **giảm** 0.3816 → 0.3807 và IDSW tăng 120.25 → 123.25. Vì sao: MOTA = 1 − (FN + FP + IDSW)/GT với IDSW chỉ trừ 1 mỗi lần đổi ID, nên bậc ByteTrack tăng MOTA gần như hoàn toàn nhờ giảm FN (cứu các detection điểm thấp của người bị che, 0.0542 → 0.0543DetRe… chính là tăng TP), trong khi chính những detection điểm thấp đó thỉnh thoảng được ghép nhầm sang track của người khác → mất ID nhiều hơn một chút, và IDF1 (đo F1 ghép **toàn cục** một-người-một-ID) trừng phạt gắt hơn MOTA. Hai metric không mâu thuẫn: chúng đồng ý tracker "thấy" tốt hơn, nhưng khác nhau ở việc "nhớ" — và đó là lý do báo cáo phải nhìn cả hai thay vì một.

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

Đã cài `reid_lookup` (27/27 test bao gồm `test_bonus_reid_lookup` qua, không còn skip) và bật qua `reid_memory=90` trong thí nghiệm D — số liệu và kết luận ở mục 6. Cảnh báo của đề ("hai người mặc giống nhau sẽ bị nhận nhầm") được kiểm chứng bằng cờ lookalike trong `diagnose`: chỉ 34/376 sự kiện, tức rủi ro có nhưng nhỏ hơn lợi ích ở cấu hình và ngưỡng này.

---

# Nhánh phụ · AV (giờ cao điểm trên AI20K-AV-SIM)

> Cấu hình chung: `--mssv 2A202603885`; seed tuning [205636, 761147, 524746, 633495], seed eval [915337, 441301, 107674, 480195]. Kết quả `python -m pytest -q tests` (src/av): **24 passed** (7 TODO + bonus ORU). `python verify.py --mssv 2A202603885 --rerun` trong `src/av/`: **0 FAIL · 0 WARN · 16 OK**.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán** (nguyên văn `predictions.A.text`): đoán tối ưu ở σa 2.0–4.0, r_scale 2.0–3.0; NIS trung thực ≈ 2 (phép đo 2 chiều), NIS giảm khi r_scale tăng nhưng HOTA chỉ tối ưu vùng giữa — "NIS và HOTA sẽ không cùng một hướng tối ưu".

- Chọn: **σa 4 · σR×3** (HOTA tuning 0.554, eval 0.547); mặc định σa 1 · σR×1 chỉ 0.384. Cả hai đoán đúng phương hướng: nhiễu thật lớn hơn danh định (Q và R cùng phải nới), và NIS_mean của cấu hình chọn là **0.550** — *underconfident* (bộ lọc thận trọng quá: R nới ×3 trong khi nhiễu thực chỉ lớn hơn danh định ít hơn vậy). Ngưỡng kiểm NIS (TODO 7, `nis_check`): mean > 1.2·dof = overconfident, < 0.8·dof = underconfident; cấu hình mặc định (NIS 2.70, dof 2) là *consistent* nhưng HOTA thấp nhất — trong lab này HOTA chọn vùng R lớn hơn vùng NIS trung thực, đúng như dự đoán "hai chỉ số không cùng một hướng".
- Cùng tỉ lệ σa/σR (≈1.33): σa 1 · σR×1 không cùng nhóm; lấy ba ô có Q/R tăng dần: σa 2 · σR×2 (NIS 1.18, HOTA 0.538), σa 4 · σR×3 (NIS 0.55, HOTA 0.554), σa 8 · σR×2 (NIS 0.88, HOTA 0.552) — cùng một HOTA ≈ 0.55 nhưng NIS khác ~2×: HOTA chỉ theo tỉ lệ gain, NIS theo giá trị tuyệt đối của R (như nhánh Robot).

## 3. Liên kết · thí nghiệm B

**Dự đoán** (nguyên văn): đoán Mahalanobis hơn Euclid rõ, bậc tăng nhiều nhất từ Mahalanobis; Hungarian ≈ greedy; ByteTrack cứu xe sau xe buýt.

Bảng eval (trung bình 4 seed, từ `results.json` → `B.eval_means`):

| bậc | HOTA eval normal | AssA | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.518 | 0.532 | 0.586 | 10.50 | 0.479 |
| Mahalanobis · greedy · 1 tầng | 0.523 | 0.538 | 0.594 | 11.50 | 0.491 |
| Mahalanobis · Hungarian · 1 tầng | 0.523 | 0.539 | 0.594 | 11.00 | 0.501 |
| + ByteTrack 2 tầng | 0.547 | 0.545 | 0.628 | 10.50 | 0.560 |
| Euclid 2 m · Hungarian · 2 tầng | 0.551 | 0.552 | 0.630 | 7.00 | 0.552 |

- **Dự đoán sai**: bậc tăng nhất là **ByteTrack hai tầng** (normal: 0.523 → 0.547, +0.024; IDSW/MOTA cùng tăng — cứu xe sau xe buýt chỉ có vài điểm LiDAR điểm thấp), trong khi Mahalanobis chỉ hơn Euclid +0.005 khi R đã chỉnh đúng (0.518 → 0.523) — sau khi nới R×3, gate Euclid 2 m với RMSE_pos ~0.29 m gần như không còn loại nhầm cặp đúng nữa. Còn đáng chú ý: trên eval, **Euclid 2 tầng (0.551, IDSW 7.0, FP 0.25) còn hơn cả Mahalanobis + ByteTrack** — Mahalanobis với P bị phình (σa 4) đôi khi *rộng hơn* gate Euclid nên nhả FP; ở dense thứ tự cũng vậy (0.560 Mahalanobis+ByteTrack so 0.552 Euclid 2 tầng, chênh trong sai số).
- Hungarian vs greedy: chênh ≤ 0.001 normal (0.5228 vs 0.5234) — sau gate mỗi track gần như chỉ còn một ứng viên, giống nhánh Robot.

## 4. Vòng đời · thí nghiệm C

**Dự đoán** (nguyên văn): max_age là núm quan trọng nhất (xe buýt dừng 7 s = 70 bước); đoán chọn n_init 3 · max_age 40.

- Chọn: **n_init 1 · max_age 40** — HOTA eval 0.578 so 0.547 của mặc định (n_init 3 · max_age 10); IDSW tăng 10.5 → 26.75 và FP 7.25 → 49.25 (đánh đổi thật: track ma giữ lâu, khi buýt rời đi ghép lại làm nhiễu), nhưng DetA/MOTA tăng mạnh (MOTA 0.584 → 0.623) vì xe sau buýt giữ được ID. Dự đoán đúng về max_age, sai một nửa về n_init: n_init 1 vẫn tốt hơn n_init 3 cả ở max_age 40 (0.578 so 0.547) vì FP của bóng ma chi phí rẻ hơn mất ID của vật thật.
- `max_age` 3 và 10 luôn thua ở mọi n_init; max_age 40 (4 s) vẫn ngắn hơn 7 s dừng của buýt nhưng đã đủ cho hầu hết quãng che (không phải cả quãng buýt dừng đầy đủ — đây là chỗ ORU trong D bù tiếp).

## 5. Lỗi còn lại · diagnose

`diagnose` (tổng 4 seed tuning, cấu hình sau C — từ `results/diagnose_tuning_events.csv`): **79 sự kiện** — swap_0gap **33** (42%), gap_2_10 **32**, gap_11plus **14**; theo loại vật: **bike 60/79 (76%)**; cờ: after_occlusion 25, pair_bike 13.

- Lỗi chủ đạo là **xe máy** (bike 76%): chúng nhỏ, LiDAR trả ít điểm, điểm tin cậy dao động quanh ngưỡng high/low của ByteTrack nên track chết nhanh (gap 0–1 bước: track tentative mới mở bị xoá ngay rồi mở lại). Ví dụ cụ thể: seed 761147, t = 24.7 s, actor 17 (bike): ID 5 → ID 17, mất 93 bước (9.3 s) — xe máy rời vùng LiDAR rồi quay lại (dòng đầu của nhóm pair_bike trong events CSV).
- Tracker cần thêm: **hysteresis ngưỡng điểm** (giữ track khi điểm lượn xuống thấp mà vị trí vẫn khớp) và mô hình chuyển động riêng cho xe máy (đổi làn gắt), cộng bộ nhớ danh tính như nhánh Robot.

## 6. Thí nghiệm D (mở)

- Giả thuyết (nguyên văn `predictions.D.text`): bật `oru=True` sẽ giảm IDSW và tăng AssA nhờ sửa trạng thái sau quãng che (25/79 sự kiện có cờ after_occlusion); cảnh báo nội suy thẳng có thể sai với quãng che cong, gap ≥ 2 bước mới kích hoạt.
- Các lần thử tuning: (1) `oru` = `{oru: true}` — HOTA tuning normal 0.573 (thấp hơn C-chosen 0.578), IDSW 16.25 → 18.5; (2) `oru-ma20` = `{oru: true, max_age: 20}` — normal 0.573, **FP 43.25 → 27.75**, dense 0.601 (cao hơn 0.600). Chọn `oru-ma20` vì ORU đòi track sống sót qua quãng che để có `gap ≥ 2` — hạ max_age từ 40 xuống 20 bớt track ma, cho ORU hoạt động trên đúng quãng che "thật" (≤ 2 s) thay vì cả quãng coasting dài.
- Thay đổi: `configs/D-oru-ma20.json` = `{"oru": true, "max_age": 20}` (nền là cấu hình C: σa 4, r_scale 3, byte=True, n_init 1).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.578 | 0.600 | 0.578 | 0.563 | 26.75 |
| của mình (`oru-ma20`, nhãn đã `--final`) | 0.573 | 0.601 | 0.575 | 0.571 | 22.25 |

- Kết luận (trung thực): **không cải thiện HOTA** (normal 0.5779 → 0.5750, −0.003), nhưng **IDSW eval normal 26.75 → 22.25 (−17%) và FP 49.25 → 35.25**, dense tăng nhẹ (+0.008 HOTA, IDSW 34.5 → 24.5). Cảnh báo trong giả thuyết đúng một phần: quãng che của xe sau buýt là quãng coasting dài, ORU chỉ tác động từ gap ≥ 2 bước và phép đo ảo nội suy tuyến tính không đúng quỹ đạo cong — nên phần tăng thuộc AssA ở dense (0.557 → 0.576) nhưng AssA normal giảm (0.558 → 0.552). ORU đáng giá ở đây như **công cụ giảm FP/IDSW với max_age ngắn hơn**, không phải tăng HOTA.

## 7. So sánh hai nhánh

Thang B của hai nhánh tăng ở **những bước khác nhau** vì cái làm hỏng liên kết ở mỗi cảnh khác nhau. Nhánh Robot: bậc lớn nhất là **bù chuyển động camera** (+0.075 HOTA, 0.337 → 0.403 eval normal) — camera gắn trên robot quay, cả ảnh trượt ~30 px/khung làm mọi box dự đoán lệch khỏi người thật, gate IoU loại hết cặp đúng; lỗi này AV không có vì LiDAR đo trong hệ world, không phụ thuộc hướng xe. Nhánh AV: bậc lớn nhất là **ByteTrack hai tầng** (+0.024, 0.523 → 0.547) — xe buýt che cả làn 7 s, xe sau buýt chỉ còn vài điểm LiDAR điểm thấp, tầng hai điểm thấp là thứ cứu được; trong khi Robot đã có ByteTrack ở bậc sớm và nó chỉ +0.001 vì người bị che ở sảnh vẫn tạo box đầy đủ (chỉ điểm thấp, không phải box nhỏ dần). Còn Mahalanobis — lợi thế của AV — chỉ +0.005 sau khi R đã nới đúng; còn ngoại hình chỉ giúp Robot (+0.008) và AV không có. Trích số: Robot eval normal bậc "IoU · Hungarian 1 tầng" HOTA 0.328 → "+ ReID + CMC" 0.418; AV eval normal "Mahalanobis · Hungarian 1 tầng" 0.523 → "+ ByteTrack 2 tầng" 0.547.
