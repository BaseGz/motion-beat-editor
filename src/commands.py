"""指令工具调用。模型只选择动作和窗口，原片时间始终由本地工具决定。"""

import json
import os
import re
import time

import httpx
from .agent_runtime import orchestrate
from .dialogue import ask, choose_rep, resolve
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    before_seconds: float = Field(ge=0)
    after_seconds: float = Field(ge=0)


class Current(Window):
    selected_time_seconds: float = Field(ge=0)
    requires_confirmation: bool = False


class PreviewArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    rep: int = Field(ge=-1, description="从1开始的动作序号，最后一次用-1，沿用当前预览用0")
    before_seconds: float | None = Field(default=None, ge=0)
    after_seconds: float | None = Field(default=None, ge=0)

    @field_validator("rep", "before_seconds", "after_seconds", mode="before")
    @classmethod
    def numeric_strings(cls, v, info):
        if isinstance(v, str):
            return int(v) if info.field_name == "rep" else float(v)
        return v


def tool(name, description, parameters=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": parameters or {"type": "object", "properties": {}, "additionalProperties": False},
    }}


TOOLS = {
    "clarify": tool("clarify", "需求不明确时只追问，不猜动作或时间。选择所缺信息。", {
        "type":"object", "properties":{"kind":{"type":"string","enum":["rep","window","intent"]}},
        "required":["kind"], "additionalProperties":False}),
    "analyze_video": tool("analyze_video", "分析整段录像，获取全部可见动作"),
    "preview_clip": tool("preview_clip", "选择一次动作预览，秒数没指定时省略", PreviewArgs.model_json_schema()),
    "export_clip": tool("export_clip", "导出刚刚预览的片段为MP4"),
}


class ModelUnavailable(ValueError):
    """连接或配置失败时，只允许保守的本地操作。"""


def ask_model(messages, allowed):
    key, base, model = (os.getenv("VISION_TRACKING_" + k) for k in ("API_KEY", "BASE_URL", "MODEL"))
    if not all((key, base, model)):
        raise ModelUnavailable("模型未配置，请检查 .env 后重启。")
    # 只重试模型请求，不重复执行导出等本地工具。
    for attempt in range(2):
        try:
            response = httpx.post(base.rstrip("/") + "/chat/completions",
                                  headers={"Authorization": "Bearer " + key},
                                  json={"model": model, "messages": messages, "temperature": 0, "enable_thinking": False,
                                        "tools": [TOOLS[name] for name in allowed]}, timeout=25)
            response.raise_for_status()
            break
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if attempt or (status < 500 and status != 429):
                raise ModelUnavailable(f"模型服务返回 HTTP {status}，请检查配置或调用额度。") from exc
        except httpx.TransportError as exc:
            if attempt:
                raise ModelUnavailable(f"模型连接失败（{type(exc).__name__}），请检查网络。") from exc
        time.sleep(1)
    data = response.json()["choices"][0]["message"]
    if not data.get("tool_calls"):
        if "clarify" in allowed:
            return "clarify", {"kind": "intent"}
        raise ValueError("模型没有选择工具，请说明要分析、预览或导出的动作。")
    if len(data["tool_calls"]) != 1:
        raise ValueError("本轮只允许一个工具，请分步操作。")
    call = data["tool_calls"][0]
    fn = call["function"]
    messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": call["id"], "type": "function", "function": fn}]})
    args = json.loads(fn["arguments"])
    json.dumps(args, allow_nan=False)
    return fn["name"], args


def normalize(text):
    digits = "零一二三四五六七八九"

    def number(match):
        value = match[0].replace("两", "二")
        if "十" in value:
            left, right = value.split("十")
            return str(10 * digits.index(left or "一") + digits.index(right or "零"))
        return str(digits.index(value))

    compact = re.sub(r"\s+", "", text)
    compact = re.sub(r"第([零一二两三四五六七八九十]+)(?:下|段|个动作|个)",r"第\1次",compact)
    return re.sub(r"(?:[一二两三四五六七八九]?十[一二三四五六七八九]?|[零一二两三四五六七八九])(?=秒|次|$)",
                  number, compact)


def local_result(tool_name, arguments, message, **fields):
    call = {"tool": tool_name, "arguments": arguments, "result": fields or {"message": message}}
    return {"ok": True, "message": message, "calls": [call], **fields}


def run_command(text, current, analyze, bounds, export, *, preferences=None, recent=(), cached=None, pending=None):
    calls = []
    result = {"calls": calls, "ok": False}
    defaults = preferences or {"before_seconds": 2, "after_seconds": 2}
    compact = resolve(normalize(text), current, cached, pending)
    if isinstance(compact, dict):
        return compact
    margins = {("before_seconds" if side == "前" else "after_seconds"): float(seconds)
               for side, seconds in re.findall(r"([前后])(?:面)?(\d+(?:\.\d+)?)秒", compact)}
    # 长期偏好只接受明确的默认设置，不从普通剪辑记录推断。
    if compact == "恢复默认偏好":
        return local_result("set_preferences", {}, "已恢复默认前后各 2 秒。",
                            preferences={"before_seconds": 2, "after_seconds": 2})
    if re.match(r"以后.*默认|设置默认", compact) and margins:
        prefs = {**defaults, **margins}
        if not 0 < sum(prefs.values()) <= 86400:
            return dict(result, message="默认窗口之和应大于 0 且不超过一天。")
        return local_result("set_preferences", margins,
                            f"已记住默认前 {prefs['before_seconds']:g} 秒、后 {prefs['after_seconds']:g} 秒。",
                            preferences=prefs)
    if re.search(r"(选择|选中|选的|当前|现在).*(哪|几).*次", compact):
        rep = current and current.get("visible_rep")
        label = f"当前选择的是第 {rep} 次可见动作。" if rep else "当前没有选定有序号的动作。"
        if current and current["requires_confirmation"]:
            label += "原片序号待核对。"
        return local_result("get_current_selection", {}, label, selection=current)
    change = re.fullmatch(r"(前|后)(?:面|段)?再?(增加|加|延长|减少|减|缩短)(\d+(?:\.\d+)?)秒[。！]?", compact)
    if change:
        side, action, value = change.groups()
        key = "before_seconds" if side == "前" else "after_seconds"
        delta = float(value) * (-1 if action in ("减少", "减", "缩短") else 1)
        call = {"tool": "adjust_clip", "arguments": {key: delta}}
        calls.append(call)
        try:
            if not current:
                raise ValueError("请先选择要调整的片段。")
            clip = {**current, key: current[key] + delta}
            Window(before_seconds=clip["before_seconds"], after_seconds=clip["after_seconds"])
            clip.update(bounds(clip))
        except (ValueError, HTTPException):
            call["error"] = result["message"] = "请先选定片段，再调整到有效的非负时长。"
            return result
        msg = f"已调整为前 {clip['before_seconds']:g} 秒、后 {clip['after_seconds']:g} 秒。"
        if clip["requires_confirmation"]:
            msg += "原片序号待核对。"
        return local_result("adjust_clip", call["arguments"], msg, preview=clip)
    # 导出权限由用户原文决定。预览指令即便模型误调导出也不会写文件。
    can_export = "导出" in compact and not re.search(r"不|别|勿|禁止|取消|仅看|仅预览|只看|只预览|暂缓|[?？]", compact)
    messages = [
        {"role": "system", "content": (
            "只用工具完成视频指令，每次调用一个工具。找、截、看都要求预览。指定动作先分析再预览，"
            "即使次数不足也要把原始序号交给预览工具，不得换成其他次。最后一次传-1。"
            "明确要求沿用当前预览时用0，省略未指定的秒数。目标不明确时用clarify追问，禁止猜测。"
            "用户明确要求导出时在预览后调用导出工具。"
            + ("当前预览" + json.dumps(current) if current else "没有当前预览。")
            + "仅执行最新一条用户指令。已有预览切换次数时继承窗口。")},
        *recent,
        {"role": "user", "content": compact},
    ]
    # 指定次数时，模型不能把超出范围的序号改成最后一次或沿用旧片段。
    ordinal = re.search(r"第(\d+)次", compact)
    requested = int(ordinal[1]) if ordinal else -1 if "最后1次" in compact else None
    reuse = bool(re.fullmatch(r"(请|帮我)?(只|仅)?(看|预览|导出)(一下)?(当前|这个)?(片段|预览|视频)?[。！]?", compact))
    if reuse and not current:
        requested = -1
    allowed = ["analyze_video"]
    if current and requested is None:
        allowed = ["preview_clip"] if reuse else ["analyze_video", "preview_clip"]
    candidates = []
    if cached and requested is not None:
        candidates = cached["candidates"]
        calls.append({"tool": "get_analysis", "arguments": {}, "result": {
            "cache_hit": True, "available_repetitions": len(candidates)}})
        if requested > len(candidates) or not candidates:
            return out_of_range(candidates, calls, compact)
        allowed = ["preview_clip"]
        messages[0]["content"] += f"已经分析了视频，共{len(candidates)}次，直接调用预览工具。"
    if requested is None and not reuse and not re.search(r"分析|几次|多少次",compact):
        allowed.append("clarify")
    offline = ""

    def decide():
        nonlocal offline
        try:
            if offline:
                raise ModelUnavailable(offline)
            name, args = ask_model(messages, allowed)
        except (httpx.HTTPError, ModelUnavailable) as error:
            offline = str(error) if isinstance(error, ModelUnavailable) else "模型连接失败。"
            # 模型不可用时不自动生成文件，也不从模糊指令推测用户的意图。
            if can_export:
                return dict(ok=False, calls=calls, message="模型不可用，未导出。请核对当前预览后手动导出。")
            simple = re.fullmatch(r"(?:请|帮我)?(?:换成|截取|截|预览|找|看)?(?:第\d+次|最后1次)(?:[，,]?[前后]\d+(?:\.\d+)?秒){0,2}",compact)
            if allowed == ["analyze_video"] and (simple or reuse or compact == "分析视频"):
                return "analyze_video", {}
            if allowed == ["preview_clip"] and (simple or reuse):
                return "preview_clip", {"rep":requested if requested is not None else 0}
            return dict(ok=False,calls=calls,message="模型不可用，请指定第几次，或使用手动定位。")
        except (KeyError, TypeError, IndexError, json.JSONDecodeError):
            return dict(ok=False, calls=calls, message="模型返回格式异常，未能解析工具调用。")
        except ValueError as error:
            return dict(ok=False, calls=calls, message=str(error))
        if name not in allowed or not isinstance(args,dict) or (name in ("analyze_video","export_clip") and args):
            message = "工具或参数未获允许，请重新描述指令。"
            calls.append({"tool":name if isinstance(name,str) and name in TOOLS else "unknown","arguments":{},"error":message})
            return dict(ok=False,calls=calls,message=message)
        return name, args

    def dispatch(name, args):
        nonlocal candidates, allowed
        if name == "clarify" and name in allowed and isinstance(args,dict):
            if args.get("kind") == "rep":
                return choose_rep(len(cached["candidates"]) if cached else None)
            if args.get("kind") == "window":
                return ask("window","到顶前后各保留几秒？")
            return ask("intent","你想分析视频、选择某次动作，还是调整当前片段？")
        call = {"tool": name, "arguments": args}
        calls.append(call)
        try:
            if name not in allowed or (name != "preview_clip" and args != {}):
                raise ValueError("工具调用未获允许，请重新描述指令。")
            if name == "analyze_video":
                call["result"] = analyze()
                candidates = call["result"]["candidates"]
                summary = {"available_repetitions": len(candidates)}
                if requested is not None and requested > len(candidates):
                    return out_of_range(candidates, calls, compact)
                if not candidates or re.fullmatch(r"(只)?分析(一下)?(视频)?[。！]?", compact) or re.search(r"(一共|总共|有)多少次|有几次",compact):
                    result.update(ok=True, message=f"目前确认了 {len(candidates)} 次可见动作。")
                    return result
                allowed = ["preview_clip"]
            elif name == "preview_clip":
                choice = PreviewArgs.model_validate(args)
                if requested is not None:
                    if requested == 0:
                        raise ValueError("动作序号从第 1 次开始。")
                    choice.rep = requested
                elif current and reuse:
                    choice = PreviewArgs(rep=0)
                call["effective_arguments"] = choice.model_dump(exclude_none=True)
                if choice.rep == 0:
                    if not current or candidates:
                        raise ValueError("没有可沿用的预览，请指定动作。")
                    clip = current.copy()
                else:
                    if not candidates:
                        raise ValueError("请先分析视频。")
                    if choice.rep > len(candidates):
                        call["error"] = "超出可见动作范围"
                        return out_of_range(candidates, calls, compact)
                    item = candidates[-1 if choice.rep == -1 else choice.rep - 1]
                    clip = dict(selected_time_seconds=item["peak_seconds"], visible_rep=item["visible_rep"],
                                requires_confirmation=item["requires_confirmation"])
                for field in ("before_seconds", "after_seconds"):
                    inherited = (current or {}).get(field, defaults[field])
                    proposed = getattr(choice, field) if "秒" in compact and not margins else None
                    clip[field] = margins.get(field, inherited if proposed is None else proposed)
                clip.update(bounds(clip))
                result["preview"] = call["result"] = clip
                summary = {"preview_ready": True}
                label = f"第 {clip['visible_rep']} 个可见动作" if "visible_rep" in clip else "当前片段"
                message = f"已预览{label}，{clip['start_seconds']:.3f} 秒起。"
                if clip["requires_confirmation"]:
                    message += "有遮挡或起跟较晚，原片序号待核对。"
                result["message"] = message
                if not can_export:
                    result["ok"] = True
                    return result
                allowed = ["export_clip"]
            else:
                result["export"] = call["result"] = export(result["preview"])
                result.update(ok=True, message=result["message"] + "已生成 MP4。")
                return result
            messages.append({"role": "tool", "tool_call_id": messages[-1].get("tool_calls", [{}])[0].get("id"),
                             "content": json.dumps(summary)})
        except (HTTPException, ValueError) as error:
            message = str(error)
            if isinstance(error, HTTPException):
                message = error.detail if isinstance(error.detail, str) else error.detail.get("message", "定位失败")
            elif isinstance(error, ValidationError):
                message = "模型返回的动作或时间参数无效。"
            call["error"] = result["message"] = message
            return result

    outcome = orchestrate(decide, dispatch, calls, TOOLS)
    if offline:
        outcome["fallback"] = outcome.get("fallback","") + offline + "已启用本地保护。"
    if not outcome["ok"]:
        outcome.pop("preview", None)
    return outcome


def out_of_range(candidates, calls, text):
    window = "".join(re.findall(r"[前后]面?\d+(?:\.\d+)?秒",text))
    reply = choose_rep(len(candidates),window=window)
    reply["calls"] = calls + reply["calls"]
    return reply
