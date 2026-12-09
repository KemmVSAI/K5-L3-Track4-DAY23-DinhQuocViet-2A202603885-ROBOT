"""Day 23 · AV · các hàm bạn viết (TODO 1-7, bonus ORU).

``tracker.py`` (given) gọi các hàm này trong vòng lặp tracking-by-detection: predict → cost
Mahalanobis có gate → gán → update → vòng đời. Chạy test từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước
* Trạng thái mỗi track (hệ world, m và m/s): ``x = [px, py, vx, vy]``.
* Phép đo LiDAR (đã đổi sang hệ world): ``z = [px, py]``, nên ``H = [[1,0,0,0],[0,1,0,0]]``.
* Cost càng nhỏ càng giống; ``INF_COST`` = bị gate loại.
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

__all__ = ["kf_predict", "kf_update", "mahalanobis_cost", "associate", "lifecycle_step", "two_stage_associate",
           "nis_check", "CHI2_95", "oru_reupdate", "INF_COST", "H_POS"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái ``x = [p (n), v (n)]``. ``p' = p + v dt``, ``v' = v`` cộng một gia tốc trắng
    chưa biết, độ lệch chuẩn ``sigma_a`` mỗi trục (discrete white-noise acceleration):

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,). P: (2n, 2n). dt: s. sigma_a: số hoặc (n,) (m/s^2).

    Returns:
        ``(x_pred, P_pred)`` (mảng mới, không sửa đầu vào).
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
def kf_update(x, P, z, R, H=H_POS):
    """Bước update: trộn dự đoán và phép đo theo độ bất định.

    * ``y = z - H x``, ``S = H P H^T + R``, ``K = P H^T S^-1``, ``x' = x + K y``
    * Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T``
    * ``NIS = y^T S^-1 y`` (bộ lọc trung thực: trung bình ≈ số chiều của z = 2)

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
    P_new = IkH @ P @ IkH.T + K @ R @ K.T           # Joseph form
    P_new = 0.5 * (P_new + P_new.T)
    nis = float(y @ Sinv @ y)
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21, H=H_POS):
    """Ma trận khoảng cách Mahalanobis bình phương ``d2[i, j] = y^T S^-1 y`` có gate χ².

    Với track ``i`` (dự đoán ``xs[i]``, ``Ps[i]``) và detection ``j`` (``zs[j]``, ``Rs[j]``):
    ``y = z_j - H x_i``, ``S = H P_i H^T + R_j``. Cặp có ``d2 > gate`` nhận ``INF_COST``.
    ``gate = 9.21`` là phân vị 99 % của χ² 2 bậc tự do: một detection đúng của track này rơi
    ngoài gate chỉ 1 % số lần, nếu bộ lọc trung thực.

    Args:
        xs: (T, 4). Ps: (T, 4, 4). zs: (D, 2). Rs: (D, 2, 2).

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    xs = np.asarray(xs, float).reshape(-1, 4)
    Ps = np.asarray(Ps, float).reshape(-1, 4, 4)
    zs = np.asarray(zs, float).reshape(-1, 2)
    Rs = np.asarray(Rs, float).reshape(-1, 2, 2)
    T, D = xs.shape[0], zs.shape[0]
    cost = np.full((T, D), float(INF_COST))
    if T == 0 or D == 0:
        return cost

    for i in range(T):
        Hp = H @ Ps[i]                               # (2,4)
        HpHt = Hp @ H.T                              # (2,2) dự đoán phần vị trí
        y = zs - H @ xs[i]                           # (D,2) innovations của mọi detection
        for j in range(D):
            Sj = HpHt + Rs[j]                        # S phụ thuộc R_j của từng detection
            d2 = float(y[j] @ np.linalg.solve(Sj, y[j]))
            if d2 <= gate:
                cost[i, j] = d2
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột của nó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``; ``matches`` là list ``(row, col)`` tăng
        dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, float).copy()
    T, D = cost.shape
    cost[cost > max_cost] = INF_COST                 # gate trước khi giải

    if method == "greedy":
        matches = []
        used_r, used_c = set(), set()
        pairs = [(cost[r, c], r, c) for r in range(T) for c in range(D) if cost[r, c] <= max_cost]
        pairs.sort()
        for _, r, c in pairs:
            if r in used_r or c in used_c:
                continue
            used_r.add(r)
            used_c.add(c)
            matches.append((r, c))
        matches.sort()
        return matches, [r for r in range(T) if r not in used_r], [c for c in range(D) if c not in used_c]

    if method == "hungarian":
        if T == 0 or D == 0 or not np.any(cost < INF_COST):
            return [], list(range(T)), list(range(D))
        rows, cols = linear_sum_assignment(cost)
        matches = sorted((int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= max_cost)
        mr = {r for r, _ in matches}
        mc = {c for _, c in matches}
        return matches, [r for r in range(T) if r not in mr], [c for c in range(D) if c not in mc]

    raise ValueError(f"method không hợp lệ: {method!r}")
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=10):
    """Cập nhật vòng đời một track sau một khung (sửa tại chỗ, trả lại ``track``).

    ``state`` ∈ {"tentative", "confirmed", "deleted"}; ``hits``; ``time_since_update``.

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; "tentative" đủ ``n_init`` lần → "confirmed".
    * Không được ghép: ``time_since_update += 1``; "tentative" bị xoá ngay;
      "confirmed" bị xoá khi ``time_since_update > max_age``.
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
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.5, low=0.1, method="hungarian",
                        gate_1=9.21, gate_2=5.99):
    """Ghép hai tầng kiểu ByteTrack.

    1. Mọi track trong ``track_idx`` với detection ``score >= high`` (gate ``gate_1``).
    2. Track còn lại với detection ``low <= score < high`` (gate chặt hơn ``gate_2``,
       5.99 = χ² 95 %, 2 bậc tự do).
    3. Detection điểm thấp không được ghép thì bỏ.

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc.
    """
    # >>> TODO 6
    scores = np.asarray(det_scores, float)
    hi = [d for d in range(len(scores)) if scores[d] >= high]
    lo = [d for d in range(len(scores)) if low <= scores[d] < high]

    if track_idx and hi:
        c1, ur1, uc1 = associate(cost_fn(track_idx, hi), method, gate_1)
        matches = [(track_idx[r], hi[c]) for r, c in c1]
        unmatched_tracks = [track_idx[r] for r in ur1]
        free_high = [hi[c] for c in uc1]
    else:
        matches, unmatched_tracks, free_high = [], list(track_idx), list(hi)

    if unmatched_tracks and lo:
        c2, ur2, _ = associate(cost_fn(unmatched_tracks, lo), method, gate_2)
        matches += [(unmatched_tracks[r], lo[c]) for r, c in c2]
        unmatched_tracks = [unmatched_tracks[r] for r in ur2]

    matches.sort()
    return matches, unmatched_tracks, free_high
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143)}
"""Hai đầu của khoảng 95 % (phân vị 2.5 % và 97.5 %) của χ² theo số bậc tự do (given)."""


def nis_check(nis, dof=2):
    """Bộ lọc có nhất quán không? Tóm tắt các giá trị NIS của mọi lần update.

    Nếu nhiễu thật đúng như ``Q``, ``R`` bộ lọc giả định (và mỗi phép đo được ghép đúng vật), mỗi NIS là
    một mẫu χ² với ``dof`` bậc tự do: trung bình ≈ ``dof`` và khoảng 95 % số mẫu nằm trong ``CHI2_95[dof]``.
    Trong tracker, NIS chỉ tính trên các cặp **đã qua gate và được ghép**, nên hơi lệch thấp (gate 9.21
    cắt đuôi: trung bình còn ≈ 1.9 thay vì 2) và ghép nhầm làm nó lệch cao. Vì vậy ngưỡng kết luận
    rộng ±20 %. ``dof`` nhận 1–4. ``frac_in_95`` của mảng rỗng là nan.

    Returns:
        dict ``mean``, ``frac_in_95`` (tỉ lệ mẫu trong khoảng 95 %), ``verdict``:
        ``"overconfident"`` nếu ``mean > 1.2 * dof`` (bộ lọc tự tin hơn thực tế: Q hoặc R quá nhỏ),
        ``"underconfident"`` nếu ``mean < 0.8 * dof`` (quá thận trọng: Q hoặc R quá lớn),
        còn lại ``"consistent"``. Mảng rỗng: ``mean`` = nan, ``verdict`` = ``"no data"``.
    """
    # >>> TODO 7
    nis = np.asarray(nis, float).ravel().astype(float)
    if nis.size == 0:
        return {"mean": float("nan"), "frac_in_95": float("nan"), "verdict": "no data"}
    lo, hi = CHI2_95[dof]
    mean = float(np.mean(nis))
    frac = float(np.mean((nis >= lo) & (nis <= hi)))
    if mean > 1.2 * dof:
        verdict = "overconfident"
    elif mean < 0.8 * dof:
        verdict = "underconfident"
    else:
        verdict = "consistent"
    return {"mean": mean, "frac_in_95": frac, "verdict": verdict}
    # <<< TODO 7


# ============================================================================= BONUS (không bắt buộc)
def oru_reupdate(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=H_POS):
    """BONUS · Observation-centric re-update (OC-SORT): sửa trạng thái sau một quãng bị che.

    Bật bằng ``Config(oru=True)``. Đo xem nó có giúp trong kịch bản này không, đừng giả định.

    Track mất phép đo ``gap`` bước (từ lúc ghép lần cuối với ``z_last`` tới bây giờ, ghép với
    ``z_new``). Trong quãng đó bộ lọc chỉ predict, nên vận tốc cũ trôi đi. ORU quay lại trạng
    thái đã lưu ngay sau lần update cuối (``x_last``, ``P_last``) và chạy lại ``gap`` bước,
    mỗi bước predict rồi update với một **phép đo ảo** nằm trên đoạn thẳng từ ``z_last`` tới
    ``z_new``: ``z_i = z_last + (z_new - z_last) * i / gap`` với ``i = 1..gap`` (bước cuối chính
    là ``z_new``). Dùng ``R`` cho mọi bước.

    Returns:
        ``(x, P)`` sau bước cuối.
    """
    # >>> BONUS
    x_last = np.asarray(x_last, float)
    P_last = np.asarray(P_last, float)
    z_last = np.asarray(z_last, float)
    z_new = np.asarray(z_new, float)
    gap = int(gap)
    x, P = x_last.copy(), P_last.copy()
    for i in range(1, gap + 1):
        x, P = kf_predict(x, P, dt, sigma_a)
        z_virtual = z_last + (z_new - z_last) * i / gap
        x, P, _ = kf_update(x, P, z_virtual, R, H)
    return x, P
    # <<< BONUS
