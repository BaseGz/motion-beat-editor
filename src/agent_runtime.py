"""单轮调度。两个执行器共享工具、权限检查和已完成步骤，不重新提交整轮指令。"""
import os
from typing import TypedDict


class Route(TypedDict):
    next_tool: str


class Turn:
    def __init__(self, decide, dispatch, calls):
        self.decide = decide
        self.dispatch = dispatch
        self.calls = calls
        self.pending = None
        self.done = None
        self.steps = 0

    def stop(self, message):
        self.done = {"ok": False, "message": message, "calls": self.calls}

    def plan(self):
        if self.pending or self.done:
            return
        if self.steps >= 3:
            self.stop("已达到本轮工具调用上限，保留之前的选择。")
            return
        self.steps += 1
        try:
            decision = self.decide()
            if isinstance(decision, dict):
                self.done = decision
            else:
                self.pending = decision
        except Exception:
            self.stop("模型决策异常，已停止本轮。可以使用手动定位。")

    def execute(self):
        if self.done or not self.pending:
            return
        name, args = self.pending
        # 调用前取走待办。工具内部崩溃时无法判断副作用，禁止自动重放。
        self.pending = None
        try:
            self.done = self.dispatch(name, args)
        except Exception:
            message = ("导出结果未确认，请检查输出文件。未自动重试。" if name == "export_clip"
                       else "工具执行异常，已停止本轮。可以手动定位。")
            if self.calls and self.calls[-1]["tool"] == name:
                self.calls[-1]["error"] = message
            self.stop(message)


def run_graph(turn, schemas):
    # 延迟导入，原生模式及手动剪辑不依赖框架安装成功。
    from langchain.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langsmith import tracing_context

    graph = StateGraph(Route)

    def decide(state):
        turn.plan()
        return {"next_tool": turn.pending[0] if turn.pending else END}

    def node(schema):
        name = schema["name"]

        @tool(name, description=schema["description"], args_schema=schema["parameters"])
        def invoke(**kwargs):
            if turn.pending != (name, kwargs):
                turn.stop("工具参数与请求不一致，已停止。")
            else:
                turn.execute()
            return END if turn.done else "decide"

        def execute(state):
            return {"next_tool": invoke.invoke(turn.pending[1])}
        return execute

    graph.add_node("decide", decide)
    graph.add_edge(START, "decide")
    for name, spec in schemas.items():
        graph.add_node(name, node(spec["function"]))
        graph.add_conditional_edges(name, lambda state: state["next_tool"], ["decide", END])
    graph.add_conditional_edges("decide", lambda state: state["next_tool"], [*schemas, END])
    with tracing_context(enabled=False):
        graph.compile().invoke({"next_tool":"decide"}, {"recursion_limit": 10})


def orchestrate(decide, dispatch, calls, schemas):
    turn = Turn(decide, dispatch, calls)
    engine = "native" if os.getenv("EDITOR_AGENT_ENGINE","auto").lower() == "native" else "langgraph"
    fallback = None
    if engine == "langgraph":
        try:
            run_graph(turn, schemas)
        except Exception as error:
            engine = "native"
            fallback = f"框架异常（{type(error).__name__}），已切换原生调度。"
    if turn.done is None:
        if engine != "native":
            engine = "native"
            fallback = "框架提前结束，已切换原生调度。"
        while turn.done is None:
            turn.plan()
            turn.execute()
    result = turn.done
    result["engine"] = engine
    if fallback:
        result["fallback"] = fallback + result.get("fallback","")
    return result
