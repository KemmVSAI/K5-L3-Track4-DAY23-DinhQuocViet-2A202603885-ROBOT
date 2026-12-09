"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    x = np.asarray(x, float)
    P = np.asarray(P, float)
    n = x.shape[0] // 2
    if np.isscalar(sigma_a):
        sigma_a = np.full(n, float(sigma_a))
    sigma_a = np.asarray(sigma_a, float)

    F = np.eye(2 * n)
    F[:n, n:] = dt * np.eye(n)
    G = np.vstack([0.5 * dt ** 2 * np.eye(n), dt * np.eye(n)])
    Q = G @ np.diag(sigma_a ** 2) @ G.T
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, float)
    P = np.asarray(P, float)
    H = np.asarray(H, float)
    z = np.asarray(z, float)
    R = np.asarray(R, float)

    y = z - H @ x                                   # innovation
    S = H @ P @ H.T + R                             # innovation covariance
    Sinv = np.linalg.inv(S)
    K = P @ H.T @ Sinv                              # Kalman gain
    x_new = x + K @ y
    IkH = np.eye(len(x)) - K @ H
    P_new = IkH @ P @ IkH.T + K @ R @ K.T           # Joseph form: symmetric, positive definite
    P_new = 0.5 * (P_new + P_new.T)                 # re-symmetrize against float round-off
    nis = float(y @ Sinv @ y)
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    track_boxes = np.asarray(track_boxes, float).reshape(-1, 4)
    det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)
    T, D = track_boxes.shape[0], det_boxes.shape[0]
    cost = np.full((T, D), float(INF_COST))
    if T == 0 or D == 0:
        return cost

    # intersection (clipped at zero) and areas
    lt = np.maximum(track_boxes[:, None, 0], det_boxes[None, :, 0])
    br = np.minimum(track_boxes[:, None, 2], det_boxes[None, :, 2])
    top = np.maximum(track_boxes[:, None, 1], det_boxes[None, :, 1])
    bot = np.minimum(track_boxes[:, None, 3], det_boxes[None, :, 3])
    iw = np.clip(br - lt, 0.0, None)
    ih = np.clip(bot - top, 0.0, None)
    inter = iw * ih
    area_t = (track_boxes[:, 2] - track_boxes[:, 0]) * (track_boxes[:, 3] - track_boxes[:, 1])
    area_d = (det_boxes[:, 2] - det_boxes[:, 0]) * (det_boxes[:, 3] - det_boxes[:, 1])
    union = area_t[:, None] + area_d[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    cost = 1.0 - iou
    cost[iou < min_iou] = INF_COST                  # gate: cặp IoU quá thấp không được ghép
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, float).copy()
    T, D = cost.shape
    # gate: cặp đắt hơn max_cost không bao giờ được ghép — thay bằng INF trước khi giải
    cost[cost > max_cost] = INF_COST

    if method == "greedy":
        matches = []
        used_r, used_c = set(), set()
        # cặp khả dĩ theo thứ tự cost tăng dần (r, c để phá hoà bất định)
        pairs = [(cost[r, c], r, c) for r in range(T) for c in range(D) if cost[r, c] <= max_cost]
        pairs.sort()
        for _, r, c in pairs:
            if r in used_r or c in used_c:
                continue
            used_r.add(r)
            used_c.add(c)
            matches.append((r, c))
        matches.sort()
        unmatched_rows = [r for r in range(T) if r not in used_r]
        unmatched_cols = [c for c in range(D) if c not in used_c]
        return matches, unmatched_rows, unmatched_cols

    if method == "hungarian":
        if T == 0 or D == 0 or not np.any(cost < INF_COST):
            return [], list(range(T)), list(range(D))
        rows, cols = linear_sum_assignment(cost)
        matches = [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < INF_COST]
        matches.sort()
        mr = {r for r, _ in matches}
        mc = {c for _, c in matches}
        unmatched_rows = [r for r in range(T) if r not in mr]
        unmatched_cols = [c for c in range(D) if c not in mc]
        return matches, unmatched_rows, unmatched_cols

    raise ValueError(f"method không hợp lệ: {method!r}")
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    scores = np.asarray(det_scores, float)
    hi = [d for d in range(len(scores)) if scores[d] >= high]
    lo = [d for d in range(len(scores)) if low <= scores[d] < high]

    # Tầng 1: mọi track với detection điểm cao, gate rộng (max_cost_1)
    if track_idx and hi:
        c1, ur1, uc1 = associate(cost_fn(track_idx, hi), method, max_cost_1)
        matches = [(track_idx[r], hi[c]) for r, c in c1]
        unmatched_tracks = [track_idx[r] for r in ur1]
        free_high = [hi[c] for c in uc1]
    else:
        matches, unmatched_tracks, free_high = [], list(track_idx), list(hi)

    # Tầng 2: track còn lại với detection điểm thấp, gate chặt hơn (max_cost_2)
    if unmatched_tracks and lo:
        c2, ur2, uc2 = associate(cost_fn(unmatched_tracks, lo), method, max_cost_2)
        matches += [(unmatched_tracks[r], lo[c]) for r, c in c2]
        unmatched_tracks = [unmatched_tracks[r] for r in ur2]

    matches.sort()
    return matches, unmatched_tracks, free_high
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    iou_c = np.asarray(iou_c, float)
    track_emb = np.atleast_2d(np.asarray(track_emb, float))
    det_emb = np.atleast_2d(np.asarray(det_emb, float))
    T, D = iou_c.shape
    if T == 0 or D == 0:
        return iou_c.copy()

    # khoảng cách ngoại hình 1 - cos (vector đã chuẩn hoá độ dài 1)
    cos = track_emb @ det_emb.T
    d_app = 1.0 - np.clip(cos, -1.0, 1.0)

    gated = iou_c >= INF_COST / 2                   # cặp bị gate IoU: giữ INF, không cứu bằng ngoại hình
    # vô dụng khi ngoại hình quá khác, hoặc khi hai box đã ở quá xa nhau → d_app = 1 (không chia 2)
    useless = (d_app > app_thresh) | (iou_c > proximity)
    d_app[useless] = 1.0
    d_app[~useless] /= 2.0

    cost = np.minimum(iou_c, d_app)
    cost[gated] = iou_c[gated]
    return cost
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    det_emb = np.asarray(det_emb, float).ravel()
    if track_emb is None:
        e = det_emb.copy()
    else:
        e = alpha * np.asarray(track_emb, float).ravel() + (1.0 - alpha) * det_emb
    n = np.linalg.norm(e)
    return e / n if n > 0 else det_emb / max(np.linalg.norm(det_emb), 1e-12)
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    x = np.asarray(x, float)
    Hmat = np.asarray(Hmat, float)
    p = Hmat @ np.array([x[0], x[1], 1.0])          # toạ độ thuần nhất của tâm box
    y = x.copy()
    y[0], y[1] = p[0] / p[2], p[1] / p[2]           # chia cho thành phần thứ ba
    return y                                        # w, h và vận tốc giữ nguyên
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    if not gallery:
        return None
    f = np.asarray(det_emb, float).ravel()
    best_id, best_d = None, None
    for tid, emb in gallery:
        emb = np.asarray(emb, float).ravel()
        d = 1.0 - float(np.clip(f @ emb, -1.0, 1.0))
        if best_d is None or d < best_d:
            best_id, best_d = tid, d
    return best_id if best_d <= max_dist else None
    # <<< BONUS
