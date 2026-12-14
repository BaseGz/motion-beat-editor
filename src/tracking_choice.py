def resolve_tracking_choice(candidates: dict, choice: dict) -> dict | None:
    """把模型选中的候选编号转换成跟踪接口参数。"""
    if "candidate_id" not in choice:
        raise ValueError("模型结果缺少 candidate_id")

    candidate_id = choice["candidate_id"]
    if candidate_id is None:
        return None
    if not isinstance(candidate_id, str) or candidate_id not in candidates:
        raise ValueError(f"未知的跟踪候选编号：{candidate_id!r}")

    # 坐标和起始帧沿用程序生成的候选框，模型只负责选编号。
    candidate = candidates[candidate_id]
    return {
        "tracking": candidate["tracking"],
        "box": list(candidate["box"]),
        "start_frame": candidate["start_frame"],
    }

def choose_verified_tracking(candidates: dict, choice: dict, try_track) -> dict | None:
    """验证模型选中的跟踪候选，通过后返回跟踪参数。"""
    try:
        tracking_choice = resolve_tracking_choice(candidates, choice)
    except ValueError:
        return None
    if tracking_choice is None:
        return None
    if try_track(tracking_choice):
        return tracking_choice
    return None
