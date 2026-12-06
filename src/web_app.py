"""Local HTTP interface for locating and exporting video events."""

import json
import subprocess
from bisect import bisect_left
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .auto_plate_seed import find_initial_plate
from .probe_bench_alignment import (
    BarAtCropEdge, PlateTrackingLost, bar_rows, clip_bounds, export_clip, find_peaks, find_visible_peaks,
    frame_times, plate_points, source_duration,
)


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024


class ClipWindow(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    video_id: UUID
    before_seconds: float = Field(default=2, ge=0)
    after_seconds: float = Field(default=2, ge=0)


class EventQuery(ClipWindow):
    rep: int = Field(ge=1)
    tracking: Literal["plate", "bar"]
    box: tuple[int, int, int, int]
    start_frame: int = Field(default=0, ge=0)


class AutoSeedRequest(BaseModel):
    video_id: UUID


class ClipRequest(ClipWindow):
    selected_time_seconds: float = Field(ge=0)


def browser_copy(source, target):
    # 统一工作视频的方向与编码，框选、定位和导出使用同一套像素坐标和时间轴。
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-fps_mode", "passthrough", "-enc_time_base:v", "filter", "-video_track_timescale", "60000",
        "-c:a", "aac", "-movflags", "+faststart", str(target),
    ], check=True, capture_output=True)


def inspect_video(path):
    detail = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height", "-of", "json", str(path),
    ])
    geometry = json.loads(detail)["streams"][0]
    times = frame_times(path)
    if len(times) < 2:
        raise ValueError("Video must contain at least two frames")
    return {
        "width": geometry["width"], "height": geometry["height"],
        "duration_seconds": source_duration(path, times), "frame_times": times.tolist(),
    }


def checked_range(request, event_time, info):
    duration = info["duration_seconds"]
    if event_time > duration:
        raise HTTPException(422, "选点超出视频时长。")
    start, end = clip_bounds(event_time, duration, request.before_seconds, request.after_seconds)
    start, end = round(start, 6), round(end, 6)
    frames = info["frame_times"]
    nearest = bisect_left(frames, start)
    if end <= start or nearest == len(frames) or frames[nearest] >= end:
        raise HTTPException(422, "请选择至少包含一段画面的截取范围。")
    return {"start_seconds": start, "end_seconds": end}


def create_app(storage=ROOT / "data" / "web_editor"):
    app = FastAPI(title="Motion Beat Editor")
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    def asset(video_id):
        # 用服务器生成的 ID 查文件，客户端无需提交本地绝对路径。
        folder = storage / str(video_id)
        metadata = folder / "video.json"
        if not metadata.is_file():
            raise HTTPException(404, "没有找到这段视频。")
        return folder, json.loads(metadata.read_text(encoding="utf-8"))

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    @app.post("/videos", status_code=201)
    def upload_video(file: UploadFile):
        name = Path(file.filename or "").name
        if Path(name).suffix.lower() != ".mp4":
            raise HTTPException(422, "请选择一个 MP4 视频。")

        video_id = uuid4()
        folder = storage / str(video_id)
        folder.mkdir(parents=True)
        source, preview, metadata = (folder / name for name in ("source.mp4", "preview.mp4", "video.json"))
        try:
            size = 0
            with source.open("wb") as destination:
                for chunk in iter(lambda: file.file.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "这个视频超过 512 MB，请先选一段较短的素材。")
                    destination.write(chunk)
            browser_copy(source, preview)
            info = inspect_video(preview)
            info.update(video_id=str(video_id), name=name, preview_url=f"/videos/{video_id}/preview")
            metadata.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        except (subprocess.CalledProcessError, ValueError, IndexError) as error:
            raise HTTPException(422, "无法读取这段视频或生成预览。") from error
        finally:
            if not metadata.is_file():
                source.unlink(missing_ok=True)
                preview.unlink(missing_ok=True)
                folder.rmdir()
        return info

    @app.get("/videos/{video_id}/preview", include_in_schema=False)
    def preview_video(video_id: UUID):
        folder, _ = asset(video_id)
        return FileResponse(folder / "preview.mp4", media_type="video/mp4")

    @app.post("/tracking/auto-seed")
    def auto_seed(request: AutoSeedRequest):
        folder, info = asset(request.video_id)
        try:
            seed = find_initial_plate(folder / "preview.mp4", info["width"], info["height"], info["frame_times"])
        except (ValueError, subprocess.CalledProcessError) as error:
            raise HTTPException(422, "无法分析初始画面，请手动选择盘心。") from error
        if seed is None:
            raise HTTPException(422, "未找到可稳定跟踪的起点，请手动选择。")
        frame, box = seed
        return {"box": box, "start_frame": frame}

    @app.post("/events/query")
    def locate_event(request: EventQuery):
        folder, info = asset(request.video_id)
        left, top, width, height = request.box
        min_width, min_height = (10, 10) if request.tracking == "plate" else (2, 9)
        if (left < 0 or top < 0 or width < min_width or height < min_height
                or left + width > info["width"] or top + height > info["height"]):
            raise HTTPException(422, "请在画面内点选盘心或框选有效区域。")
        times = info["frame_times"]
        start_frame = request.start_frame
        if start_frame >= len(times) - 1:
            raise HTTPException(422, "请往前选一帧，给跟踪留出后续画面。")
        path = None
        loss_detail = None
        occlusions = []
        try:
            if request.tracking == "plate":
                camera_maps = []
                try:
                    path = plate_points(
                        folder / "preview.mp4", request.box, len(times),
                        start_frame=start_frame, recovery_times=times[start_frame:],
                        camera_maps=camera_maps,
                    )
                except PlateTrackingLost as error:
                    path = error.points
                    seconds = times[error.frame_number - 1]
                    hint = error.hint_frame_number
                    message = f"约 {seconds:.2f} 秒跟丢了杠铃片，未能自动恢复。"
                    message += "可查看候选画面并重选盘心。" if hint else "请沿时间轴寻找清楚的盘心，或手动选择截取帧。"
                    loss_detail = {
                        "message": message,
                        "failure_time_seconds": seconds,
                        "recovery_hint_seconds": times[hint - 1] if hint else None,
                    }
                peaks, gaps = find_visible_peaks(times[start_frame:start_frame + len(path)], path,
                                                 camera_maps=camera_maps)
                occlusions = [
                    {"start_seconds": times[start_frame + start], "end_seconds": times[start_frame + end]}
                    for start, end in gaps
                ]
            else:
                rows = bar_rows(folder / "preview.mp4", request.box, len(times), start_frame=start_frame)
                peaks = find_peaks(times[start_frame:start_frame + len(rows)], rows)
        except BarAtCropEdge as error:
            raise HTTPException(422, "杆身轨迹贴到跟踪框边缘。请重新框选并覆盖完整上下行程，或切换到杠铃片模式。") from error
        except (ValueError, subprocess.CalledProcessError) as error:
            if loss_detail is not None:
                raise HTTPException(422, loss_detail) from error
            raise HTTPException(422, "无法提取稳定的上下轨迹。请重选跟踪位置，或手动选帧。") from error
        if request.rep > len(peaks):
            if loss_detail is not None:
                raise HTTPException(422, loss_detail)
            if occlusions:
                raise HTTPException(422, {
                    "message": f"已找回杠铃片，但只确认了 {len(peaks)} 次可见推举。可查看恢复画面或手动选择截取帧。",
                    "failure_time_seconds": occlusions[0]["start_seconds"],
                    "recovery_hint_seconds": occlusions[0]["end_seconds"],
                })
            raise HTTPException(404, f"只找到 {len(peaks)} 次推举：请改选次数或手动选帧。")
        frame = start_frame + peaks[request.rep - 1]
        return {
            "rep": request.rep, "available_repetitions": len(peaks),
            "frame_index": frame, "auto_time_seconds": round(times[frame], 6),
            "track_points": [point if point[1] >= 0 else None for point in path.tolist()] if path is not None else None,
            "track_start_frame": start_frame,
            "interrupted_at_seconds": loss_detail["failure_time_seconds"] if loss_detail else None,
            "recovery_hint_seconds": loss_detail["recovery_hint_seconds"] if loss_detail else None,
            "occlusions": occlusions,
            "requires_confirmation": any(gap["start_seconds"] <= times[frame] for gap in occlusions),
            **checked_range(request, times[frame], info),
        }

    @app.post("/clips", status_code=201)
    def create_clip(request: ClipRequest):
        folder, info = asset(request.video_id)
        bounds = checked_range(request, request.selected_time_seconds, info)
        clip_id = uuid4()
        output = folder / f"clip-{clip_id}.mp4"
        try:
            export_clip(folder / "preview.mp4", output, bounds["start_seconds"], bounds["end_seconds"])
        except subprocess.CalledProcessError as error:
            output.unlink(missing_ok=True)
            raise HTTPException(422, "导出失败。请检查区间或换一段素材。") from error
        return {**bounds, "download_url": f"/videos/{request.video_id}/clips/{clip_id}"}

    @app.get("/videos/{video_id}/clips/{clip_id}", include_in_schema=False)
    def download_clip(video_id: UUID, clip_id: UUID):
        folder, _ = asset(video_id)# 找到原视频对应目录
        output = folder / f"clip-{clip_id}.mp4"
        if not output.is_file():
            raise HTTPException(404, "找不到导出的片段。")
        return FileResponse(output, media_type="video/mp4", filename="event-clip.mp4")

    return app


app = create_app()
