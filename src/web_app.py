"""Local HTTP interface for locating and exporting video events."""

import json
import sqlite3
import subprocess
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4, uuid5

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .auto_plate_seed import find_initial_plate
from .commands import Current, run_command
from .editor_memory import EditorMemory
from .probe_bench_alignment import (
    BarAtCropEdge, PlateTrackingLost, bar_rows, clip_bounds, export_clip, find_peaks, find_visible_peaks,
    frame_times, plate_points, source_duration,
)
from .sleeve_tracking import track_sleeve
from .tracking_assist import NoMotionCandidate, assisted_seed, configured_selector, verify_sleeve
from .tracking_relay import try_bar_relay


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024


class ClipWindow(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    video_id: UUID
    before_seconds: float = Field(default=2, ge=0)
    after_seconds: float = Field(default=2, ge=0)


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_id: UUID


class CommandRequest(AnalysisRequest):
    text: str = Field(min_length=1, max_length=300, pattern=r"\S")
    current: Current | None = None


class TrackingRequest(BaseModel):
    video_id: UUID
    tracking: Literal["plate", "bar", "shaft", "feature", "sleeve"]
    box: tuple[int, int, int, int]
    start_frame: int = Field(default=0, ge=0)
    allow_model_relay: bool = False


class EventQuery(ClipWindow, TrackingRequest):
    rep: int = Field(ge=1)


class EventCandidate(BaseModel):
    visible_rep: int
    frame_index: int
    peak_seconds: float
    requires_confirmation: bool


class EventAnalysis(BaseModel):
    video_id: UUID
    tracking: str
    tracking_status: Literal["complete", "recovered", "interrupted", "late_start"]
    track_start_frame: int
    interrupted_at_seconds: float | None
    recovery_hint_seconds: float | None
    handoff_time_seconds: float | None
    occlusions: list[dict[str, float]]
    available_repetitions: int
    candidates: list[EventCandidate]


class AutoSeedRequest(BaseModel):
    video_id: UUID
    automatic: bool = False
    model_assist: bool = False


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


def auto_analysis(video_id, auto_seed, analyze_track):
    seed = auto_seed(AutoSeedRequest(video_id=video_id, automatic=True))
    analysis, _, _, _ = analyze_track(TrackingRequest(video_id=video_id, **seed))
    return analysis


def create_app(storage=ROOT / "data" / "web_editor"):
    db_root = storage.parent if storage == ROOT / "data" / "web_editor" else storage
    memory = EditorMemory(db_root / "editor.db")
    app = FastAPI(title="Motion Beat Editor")
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    def asset(video_id):
        # 用服务器生成的 ID 查文件，客户端无需提交本地绝对路径。
        folder = storage / str(video_id)
        metadata = folder / "video.json"
        if not metadata.is_file():
            raise HTTPException(404, "没有找到这段视频。")
        return folder, json.loads(metadata.read_text(encoding="utf-8"))

    # 每次上传都有独立 ID。跨动作序号复用坐标，不缓存视频帧或模型授权。
    @lru_cache(maxsize=8)
    def sleeve_track(video_id):
        folder, info = asset(video_id)
        return track_sleeve(folder / "preview.mp4", info["frame_times"])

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
        video = folder / "preview.mp4"
        args = (video, info["width"], info["height"], info["frame_times"])
        sleeve = sleeve_track(request.video_id) if request.automatic else None
        if sleeve is not None:
            candidate = {"box": sleeve.box, "start_frame": 0, "tracking": "sleeve"}
            if not request.model_assist:
                return candidate
        if request.automatic and request.model_assist:
            selector = configured_selector()
            if selector is None:
                raise HTTPException(422, "视觉模型尚未配置。可取消勾选，改用本地选点。")
            try:
                if sleeve is not None:
                    equipment = verify_sleeve(video, info["frame_times"], sleeve, selector)
                    verified = {**candidate, "equipment_hint": equipment} if equipment else None
                else:
                    verified = assisted_seed(*args, selector, include_candidate_details=True)
            except NoMotionCandidate as error:
                raise HTTPException(422, "本地候选未跟出完整升降，未发送给视觉模型。可手动选择跟踪点。") from error
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
                    subprocess.CalledProcessError) as error:
                raise HTTPException(422, "视觉模型暂时无法完成选点。可手动选择，或取消勾选后改用本地选点。") from error
            if verified is None:
                raise HTTPException(422, "视觉模型未确认随真实杠铃移动的候选。可手动选择跟踪点。")
            return {**verified, "model_assisted": True}
        try:
            seed = find_initial_plate(*args, automatic=request.automatic)
        except (ValueError, subprocess.CalledProcessError) as error:
            raise HTTPException(422, "无法分析初始画面。") from error
        if seed is None:
            raise HTTPException(422, "未找到可稳定跟踪的起点，请手动选择。")
        frame, box = seed[:2]
        result = {"box": box, "start_frame": frame}
        if request.automatic:
            result["tracking"] = seed[2]
        return result

    def analyze_track(request: TrackingRequest):
        folder, info = asset(request.video_id)
        left, top, width, height = request.box
        min_width, min_height = (2, 9) if request.tracking == "bar" else (10, 10)
        if (left < 0 or top < 0 or width < min_width or height < min_height
                or left + width > info["width"] or top + height > info["height"]):
            raise HTTPException(422, "请在画面内点选跟踪位置或框选有效区域。")
        times = info["frame_times"]
        start_frame = request.start_frame
        if start_frame >= len(times) - 1:
            raise HTTPException(422, "请往前选一帧，给跟踪留出后续画面。")
        path = None
        loss_detail = None
        occlusions = []
        handoff_time = None
        try:
            if request.tracking == "sleeve":
                sleeve = sleeve_track(request.video_id)
                if sleeve is None or start_frame != 0 or request.box != sleeve.box:
                    raise HTTPException(422, "轴套起点已改变，请重新自动选点或手动点选杆端。")
                path, peaks = sleeve.points, sleeve.peaks
            elif request.tracking != "bar":
                target = {"shaft": "杆端", "feature": "局部特征", "plate": "杠铃片"}[request.tracking]
                camera_maps = []
                stopped_at = None
                hint = None
                corrected_rows = None
                video = folder / "preview.mp4"
                try:
                    path = plate_points(
                        video, request.box, len(times),
                        start_frame=start_frame, recovery_times=times[start_frame:],
                        camera_maps=camera_maps, adapt_template=request.tracking == "shaft",
                        **({"local_features": True} if request.tracking == "feature" else {}),
                    )
                except PlateTrackingLost as error:
                    path = error.points
                    stopped_at = error.frame_number - 1
                    hint = error.hint_frame_number
                if request.allow_model_relay and len(path) > 0:
                    missing = np.flatnonzero(path[:, 1] < 0)
                    loss = int(missing[0]) if len(missing) else len(path) if stopped_at is not None else None
                    selector = configured_selector() if loss is not None else None
                    if selector is not None:
                        try:
                            relay = try_bar_relay(video, info["width"], info["height"], times, start_frame,
                                                  path, camera_maps, loss, selector)
                        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
                                subprocess.CalledProcessError):
                            relay = None
                        if relay is not None:
                            path, corrected_rows, switched = relay
                            handoff_time = times[start_frame + switched]
                            stopped_at = start_frame + len(path) if start_frame + len(path) < len(times) else None
                            hint = None
                if stopped_at is not None:
                    seconds = times[stopped_at]
                    message = f"约 {seconds:.2f} 秒跟丢了{target}，未能自动恢复。"
                    location = "盘心" if request.tracking == "plate" else target
                    message += f"可查看候选画面并重选{location}。" if hint else f"请沿时间轴寻找清楚的{location}，或手动选择截取帧。"
                    loss_detail = {
                        "message": message,
                        "failure_time_seconds": seconds,
                        "recovery_hint_seconds": times[hint - 1] if hint else None,
                    }
                peaks, gaps = find_visible_peaks(times[start_frame:start_frame + len(path)], path,
                                                 camera_maps=camera_maps, corrected_rows=corrected_rows)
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
        # 可见序号只按已观测到的动作排列。起跟较晚或前面有遮挡时，原片序号待核对。
        candidates = []
        for number, peak in enumerate(peaks, 1):
            frame = start_frame + peak
            candidates.append(EventCandidate(
                visible_rep=number, frame_index=frame, peak_seconds=round(times[frame], 6),
                requires_confirmation=start_frame > 0 or bool(occlusions and occlusions[0]["start_seconds"] <= times[frame]),
            ))
        status = "complete"
        if loss_detail:
            status = "interrupted"
        elif occlusions:
            status = "recovered"
        elif start_frame:
            status = "late_start"
        analysis = EventAnalysis(
            video_id=request.video_id, tracking=request.tracking, tracking_status=status,
            track_start_frame=start_frame, handoff_time_seconds=handoff_time,
            interrupted_at_seconds=loss_detail["failure_time_seconds"] if loss_detail else None,
            recovery_hint_seconds=loss_detail["recovery_hint_seconds"] if loss_detail else None,
            occlusions=occlusions, available_repetitions=len(candidates), candidates=candidates,
        )
        return analysis, path, loss_detail, info

    @app.post("/events/analyze")
    def analyze_video(request: AnalysisRequest) -> EventAnalysis:
        """本地自动选点，一次返回整段视频中可定位的所有动作。"""
        return auto_analysis(request.video_id, auto_seed, analyze_track)

    @app.post("/events/query")
    def locate_event(request: EventQuery):
        analysis, path, loss_detail, info = analyze_track(request)
        occlusions = analysis.occlusions
        count = analysis.available_repetitions
        if request.rep > count:
            if loss_detail is not None:
                raise HTTPException(422, loss_detail)
            if occlusions:
                target = {"shaft": "杆端", "feature": "局部特征", "plate": "杠铃片"}[request.tracking]
                raise HTTPException(422, {
                    "message": f"已找回{target}，但只确认了 {count} 次可见动作。可查看恢复画面或手动选择截取帧。",
                    "failure_time_seconds": occlusions[0]["start_seconds"],
                    "recovery_hint_seconds": occlusions[0]["end_seconds"],
                })
            raise HTTPException(404, f"只找到 {count} 次动作，请改选序号或手动选帧。")
        candidate = analysis.candidates[request.rep - 1]
        frame = candidate.frame_index
        times = info["frame_times"]
        return {
            "rep": request.rep, "available_repetitions": count,
            "frame_index": frame, "auto_time_seconds": candidate.peak_seconds,
            "track_points": [point if point[1] >= 0 else None for point in path.tolist()] if path is not None else None,
            "track_start_frame": analysis.track_start_frame,
            "handoff_time_seconds": analysis.handoff_time_seconds,
            "interrupted_at_seconds": analysis.interrupted_at_seconds,
            "recovery_hint_seconds": analysis.recovery_hint_seconds,
            "occlusions": occlusions,
            "requires_confirmation": any(gap["start_seconds"] <= times[frame] for gap in occlusions),
            **checked_range(request, times[frame], info),
        }

    @app.post("/clips", status_code=201)
    def create_clip(request: ClipRequest):
        return render_clip(request)

    def render_clip(request, version=None):
        folder, info = asset(request.video_id)
        bounds = checked_range(request, request.selected_time_seconds, info)
        # 同版本、同窗口的指令共用文件，防止写库失败后再次生成相同片段。
        clip_id = uuid5(request.video_id, version + json.dumps(bounds)) if version else uuid4()
        output = folder / f"clip-{clip_id}.mp4"
        result = {**bounds, "download_url": f"/videos/{request.video_id}/clips/{clip_id}"}
        if version and output.is_file() and output.stat().st_size:
            return {**result, "reused": True}
        temporary = folder / f"render-{uuid4()}.mp4"
        try:
            export_clip(folder / "preview.mp4", temporary, bounds["start_seconds"], bounds["end_seconds"])
            if not temporary.stat().st_size:
                raise OSError("Empty clip")
            temporary.replace(output)
        except (subprocess.CalledProcessError, OSError) as error:
            raise HTTPException(422, "导出失败。请检查区间或换一段素材。") from error
        finally:
            temporary.unlink(missing_ok=True)
        return result

    def analysis_version(folder):
        video = folder / "preview.mp4"
        return f"auto-v1:{video.stat().st_mtime_ns if video.exists() else 0}"

    @app.get("/videos/{video_id}/session")
    def read_session(video_id: UUID):
        folder, info = asset(video_id)
        try:
            state = memory.load(str(video_id), analysis_version(folder), history=True)
        except (sqlite3.Error, OSError, ValueError):
            return {"video": info, "records": [], "warning": "会话暂时无法读取，请使用手动定位。"}
        return {"video": info, **state}

    @app.post("/commands")
    def command(request: CommandRequest):
        # 同一上传串行更新，避免两个指令都在旧状态上修改。
        with memory.lock(request.video_id):
            return execute_command(request)

    def execute_command(request):
        folder, info = asset(request.video_id)
        uid = str(request.video_id)
        version = analysis_version(folder)
        try:
            state = memory.load(uid, version)
        except (sqlite3.Error, OSError, ValueError) as error:
            raise HTTPException(503, "会话读取失败，指令未执行。可继续使用手动定位和导出。") from error
        saved = state["preview"]
        current = saved
        if request.current:
            current = request.current.model_dump()
            if saved and abs(current["selected_time_seconds"] - saved["selected_time_seconds"]) < 1e-5:
                current = {**saved, **current, "requires_confirmation":
                           saved["requires_confirmation"] or current["requires_confirmation"]}
        elif "current" in request.model_fields_set:
            current = None

        def as_clip(values):
            return ClipRequest(video_id=request.video_id, **values)

        def analyze():
            data, hit = memory.analysis(uid, version, lambda: analyze_video(
                AnalysisRequest(video_id=request.video_id)).model_dump(mode="json"))
            return {**data, "cache_hit": hit}

        def existing_export(clip):
            previous = state["export"]
            if previous and all(previous[k] == clip[k] for k in ("start_seconds","end_seconds")):
                clip_id = previous["download_url"].split("/")[-1]
                path = folder / f"clip-{clip_id}.mp4"
                if path.is_file() and path.stat().st_size:
                    return {**previous, "reused": True}

        # 只对已成功导出的同一选择直接恢复链接。更改窗口或指定新目标仍走完整校验。
        same_selection = current and saved and all(current[k] == saved[k] for k in (
            "selected_time_seconds", "before_seconds", "after_seconds", "requires_confirmation"))
        repeat = request.text.strip() in ("导出", "导出吧", "导出视频", "导出当前片段")
        download = existing_export(saved) if same_selection and repeat else None
        if download:
            result = dict(ok=True, message="已恢复相同片段的下载链接。", preview=saved, export=download,
                          calls=[dict(tool="export_clip", arguments={}, result=download)])
        else:
            result = run_command(
                request.text, current, analyze,
                lambda clip: checked_range(as_clip(clip), clip["selected_time_seconds"], info),
                lambda clip: existing_export(clip) or render_clip(as_clip(clip), version),
                preferences=state["preferences"], recent=state["recent"], cached=state["analysis"],
                pending=state["pending"],
            )
        # 每次指令单独保存，避免并发覆盖。仅存本地工具参数和结果，不写密钥或画面。
        record = {"id": str(uuid4()), "text": request.text, "engine": "local", **result}
        try:
            memory.save(uid, version, record)
        except (sqlite3.Error, OSError):
            record["warning"] = "本轮会话未保存，刷新后可能恢复旧状态。"
        try:
            (folder / f"command-{record['id']}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            record["warning"] = record.get("warning","") + "本地 JSON 备份写入失败。"
        return record

    @app.get("/videos/{video_id}/clips/{clip_id}", include_in_schema=False)
    def download_clip(video_id: UUID, clip_id: UUID):
        folder, _ = asset(video_id)# 找到原视频对应目录
        output = folder / f"clip-{clip_id}.mp4"
        if not output.is_file():
            raise HTTPException(404, "找不到导出的片段。")
        return FileResponse(output, media_type="video/mp4", filename="event-clip.mp4")

    return app


app = create_app()
