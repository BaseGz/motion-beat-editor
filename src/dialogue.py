"""剪辑指令的澄清规则。待补信息只保存结构化参数，不继承导出授权。"""
import re


def ask(kind, question, **slots):
    pending = dict(kind=kind, question=question, **slots)
    return dict(ok=False, message=question, pending=pending, calls=[
        {"tool": "clarify", "arguments": slots, "result": pending}])


def choose_rep(count=None, reason="", **slots):
    if count == 0:
        return ask("intent", "还没有确认到完整动作。可以重新选点，或手动选帧。要重新分析吗？")
    scope = f"目前只确认了 {count} 次可见动作。" if count else ""
    return ask("rep", reason + scope + "想看第几次？可以回复「第二次」或「最后一次」。", **slots)


def window_question(rep=None, total=None):
    example = "例如「前三秒后两秒」。" if total in (None, 5) else "请分别给出前后秒数。"
    title = f"共 {total:g} 秒，" if total else ""
    return ask("window", title + "到顶前、后各保留几秒？" + example, rep=rep, total=total)


def resolve(text, current, cached, pending):
    """返回补全后的指令，或一条不改变预览的答复。"""
    s = text.strip("，。！？!?").replace("半秒","0.5秒")
    count = len(cached["candidates"]) if cached else None
    if s in ("取消", "取消操作", "算了", "不用了", "不改了", "取消导出", "别导出", "不要导出"):
        return dict(ok=True, message="已取消，原有预览保持不变。", calls=[
            dict(tool="cancel", arguments={}, result={"cancelled": True})])
    if "导出" in s and re.search(r"吗|能否|还是|是否|怎么|如何|[?？]",text):
        return ask("intent","可以导出 MP4，目前还没有生成文件。要先预览，还是明确「导出当前片段」？",
                   export_option=bool(current))
    if re.search(r"字幕|配乐|音乐|拼接|合并|删除|滤镜|转场|调色|变速|慢放|上传到|发给", s):
        return ask("intent", "这里支持分析动作、预览和导出单个片段，暂时无法做这项操作。要先分析视频，还是预览某次动作？")
    if not s:
        return ask("intent", "想分析视频、预览哪次动作，还是导出当前片段？")
    if "哪" in s and re.search("现在|当前|选中|选择",s):
        return "我现在选择的是哪次"
    if s in ("只看一下", "只预览", "分析视频", "恢复默认偏好") or "默认" in s:
        return s
    if pending and s in ("是","好的","好","可以","嗯","对","行"):
        if pending["kind"] == "intent" and pending["question"].endswith("重新分析吗？"):
            return "分析视频"
        return ask(**pending)

    s = re.sub(r"第(\d+)(下|个动作|个)", r"第\1次", s)
    s = s.replace("最后1下","最后1次").replace("最后那次","最后1次")
    if s in ("上一回","上一次","上1次","上一个","下一个","下1次","下一次","换下一个","换上一个"):
        if not current or not current.get("visible_rep"):
            return choose_rep(count, "还没有选定参照动作。")
        s = f"第{current['visible_rep'] + (1 if '下' in s else -1)}次"
    kind = pending["kind"] if pending else None
    if kind == "rep":
        if re.fullmatch(r"\d+次?",s):
            s = "第" + s.rstrip("次") + "次"
        if re.fullmatch(r"(?:那|就|选|要)*(?:第\d+次|最后1次)吧?",s):
            s += pending.get("window","")
    if kind == "window" and re.fullmatch(r"(前面?[\d.]+秒)?[，,]?(后面?[\d.]+秒)?",s):
        target = pending.get("rep") or ""
        a = re.findall(r"\d+(?:\.\d+)?",s)
        total = pending.get("total")
        if len(a) != 2 or (total and abs(sum(map(float,a))-total) > 1e-6):
            return window_question(target,total)
        s = target + s
    if kind in ("side","seconds"):
        if re.fullmatch(r"([前后])面?([加减]?)(\d+(?:\.\d+)?)?秒?",s) or re.fullmatch(r"\d+(?:\.\d+)?秒?",s):
            side = s[0] if s[0] in "前后" else pending.get("side")
            amount = re.search(r"\d+(?:\.\d+)?",s)
            amount = amount[0] if amount else pending.get("amount")
            action = pending.get("action","增加")
            if not amount or not side:
                return adjustment_question(side,action,amount)
            s = f"{side}面{action}{amount}秒"

    targets = re.findall(r"倒数第?\d+次|第-?\d+次|最后1次",s)
    if len(set(targets)) > 1:
        return choose_rep(count,"一次只能预览一个动作。")
    target = targets[0] if targets else None
    window = "".join(re.findall(r"[前后]面?\d+(?:\.\d+)?秒", s))
    if target and target.startswith("倒数"):
        if count is None:
            return ask("intent","还不知道总次数。要先分析视频，再选择倒数的动作吗？")
        n = int(re.search(r"\d+",target)[0])
        if not 1 <= n <= count:
            return choose_rep(count,window=window)
        s = s.replace(target,f"第{count+1-n}次")
        target = f"第{count+1-n}次"
    if target and target.startswith("第") and int(target[1:-1]) <= 0:
        return choose_rep(count,"动作从第 1 次开始。",window=window)
    if re.search(r"-\d+(\.\d+)?秒|前0秒[，,]?后0秒",s):
        return window_question(target)

    # 相对调整要同时知道方向和增量，不能用模型猜测的秒数修改片段。
    op = re.search(r"增加|加|延长|长一点|长点|减少|减|缩短|短一点|短点|多留|少留|多一点|少一点",s)
    if op and not target:
        if not current:
            return choose_rep(count, "还没有可调整的片段。")
        action = "减少" if op[0] in ("减少","减","缩短","短一点","短点","少留","少一点") else "增加"
        side = re.search(r"前|后|开头|结尾",s.replace("当前",""))
        side = ("前" if side[0] in ("前","开头") else "后") if side else None
        amount = re.search(r"(\d+(?:\.\d+)?)秒",s)
        if not side or not amount:
            return adjustment_question(side,action,amount[1] if amount else None)
        value = amount[1]
        limit = current["before_seconds" if side == "前" else "after_seconds"]
        if action == "减少" and float(value)>limit:
            return ask("seconds",f"{side}面只有 {limit:g} 秒，想减少几秒？",side=side,action=action)
        return f"{side}面{action}{value}秒"

    length = re.search(r"(\d+(?:\.\d+)?)秒",s)
    if length and not window:
        return window_question(target,float(length[1]))
    if not target and (re.search(r"精彩|最好|漂亮|最帅|好看|合适|随便|那次|哪次|剪一下|截一下|一段|剪个|来个|帮我剪|换一个",s)
                       or (not current and ("导出" in s or window))):
        return choose_rep(count,window=window)
    if kind and re.fullmatch(r"不知道|再说一次|那个|这个|随便",s):
        return ask(**pending)
    return s


def adjustment_question(side,action,amount):
    if not side:
        suffix = f" {amount} 秒" if amount else ""
        return ask("side",f"想在动作前面还是后面{action}{suffix}？",action=action,amount=amount)
    return ask("seconds",f"想在动作{side}面{action}几秒？",side=side,action=action)
