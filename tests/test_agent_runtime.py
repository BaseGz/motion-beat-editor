"""同一组输入必须在框架和原生调度下产生相同的剪辑结果。"""
import os
import unittest
from unittest.mock import Mock, patch

import httpx
from fastapi import HTTPException

from src.commands import run_command


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"EDITOR_AGENT_ENGINE": "auto"})
        env.start()
        self.addCleanup(env.stop)
        self.analyze = Mock(return_value={"candidates":[dict(visible_rep=1,peak_seconds=7,requires_confirmation=True)]})
        self.export = Mock(return_value={"download_url":"/one"})
        self.steps = [("analyze_video",{}), ("preview_clip",{"rep":1}), ("export_clip",{})]

    def execute(self, steps=None, text="导出第一次"):
        with patch("src.commands.ask_model",side_effect=steps or self.steps) as model:
            self.model = model
            return run_command(text,None,self.analyze,
                lambda p: {"start_seconds":7-p["before_seconds"],"end_seconds":7+p["after_seconds"]},self.export)

    def test_parity(self):
        graph = self.execute()
        if graph["engine"] == "native":
            self.skipTest("optional graph unavailable")
        with patch.dict(os.environ,{"EDITOR_AGENT_ENGINE":"native"}):
            native = self.execute()
        self.assertEqual(graph["engine"],"langgraph")
        self.assertEqual(native["engine"],"native")
        for field in ("calls","preview","export","ok"):
            self.assertEqual(graph[field],native[field])

    def test_import_failure(self):
        with patch("src.agent_runtime.run_graph",side_effect=ImportError("sensitive")):
            r = self.execute()
        self.assertEqual(r["engine"],"native")
        self.assertTrue(r["fallback"])
        self.assertNotIn("sensitive",str(r))
        self.export.assert_called_once()

    def test_resume_after_analysis(self):
        def fail(turn, schemas):
            turn.plan()
            turn.execute()
            turn.plan()
            raise RuntimeError
        with patch("src.agent_runtime.run_graph",side_effect=fail):
            r = self.execute()
        self.assertTrue(r["ok"])
        self.analyze.assert_called_once()
        self.export.assert_called_once()
        self.assertEqual(self.model.call_count,3)

    def test_graph_failure_after_export(self):
        def fail(turn, schemas):
            for _ in range(3):
                turn.plan()
                turn.execute()
            raise RuntimeError
        with patch("src.agent_runtime.run_graph",side_effect=fail):
            self.assertTrue(self.execute()["ok"])
        self.export.assert_called_once()

    def test_uncertain_export_never_replayed(self):
        self.export.side_effect = OSError("private path")
        r = self.execute()
        self.assertFalse(r["ok"])
        self.assertNotIn("preview",r)
        self.assertNotIn("private",str(r))
        self.export.assert_called_once()

    def test_model_timeout(self):
        r = self.execute([httpx.ReadTimeout("timeout")],"截第一次，前三秒后一秒")
        self.assertEqual(r["preview"]["start_seconds"],4)
        self.assertTrue(r["fallback"])
        self.assertEqual(self.model.call_count,1)
        self.export.assert_not_called()

    def test_export_timeout(self):
        r = self.execute(self.steps[:2]+[httpx.ReadTimeout("timeout")])
        self.assertFalse(r["ok"])
        self.assertNotIn("preview",r)
        self.export.assert_not_called()

    def test_invalid_arguments(self):
        for step in [("export_clip",{}),("preview_clip",{"rep":-3}),("unknown",{})]:
            r = self.execute([self.steps[0],step])
            self.assertFalse(r["ok"])
        self.export.assert_not_called()

    def test_analysis_error_no_retry(self):
        self.analyze.side_effect = HTTPException(422,"跟踪失败")
        r = self.execute()
        self.assertFalse(r["ok"])
        self.analyze.assert_called_once()
        self.export.assert_not_called()
