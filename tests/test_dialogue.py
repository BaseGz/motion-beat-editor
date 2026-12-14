"""分级回归。使用固定五次动作，隔离模型随机性和视频定位误差。"""
import unittest
from unittest.mock import Mock, patch

from src.commands import run_command


class DialogueTest(unittest.TestCase):
    def setUp(self):
        self.current = None
        self.pending = None
        self.data = {"candidates": [
            dict(visible_rep=n, peak_seconds=6*n, requires_confirmation=n>1) for n in range(1,6)]}
        self.export = Mock()

    def say(self, text, model=("preview_clip", {"rep": 1})):
        with patch("src.commands.ask_model", return_value=model):
            r = run_command(text, self.current, Mock(side_effect=AssertionError("重复分析")),
                            lambda p: {"start_seconds": p["selected_time_seconds"]-p["before_seconds"]},
                            self.export, cached=self.data, pending=self.pending)
        if r.get("pending"):
            self.pending = r["pending"]
        if r["ok"]:
            self.pending = None
            self.current = r.get("preview", self.current)
        self.export.assert_not_called()
        return r

    def ask(self, text, kind):
        old = self.current
        result = self.say(text)
        self.assertEqual(result.get("pending",{}).get("kind"),kind,result)
        self.assertIn("？",result["message"])
        self.assertNotIn("preview",result)
        self.assertEqual(old,self.current)

    def test_level1_aliases(self):
        for text,rep in [("请放第 2 次给我看",2),("第二下",2),("最后一次",5),("倒数第二次",4),("上一次",3),("下一个",4)]:
            with self.subTest(text=text):
                self.assertEqual(self.say(text)["preview"]["visible_rep"],rep)

    def test_level2_invalid(self):
        self.say("第三次")
        for text,kind in [("找第六次","rep"),("第零次","rep"),("截第二次前-3秒","window"),
                          ("前面减少十秒","seconds"),("前0秒后0秒","window"),("倒数第八次","rep")]:
            with self.subTest(text=text):
                self.pending = None
                self.ask(text,kind)
        self.assertEqual(self.current["visible_rep"],3)

    def test_level3_ambiguous(self):
        for text,kind in [("帮我剪一下","rep"),("选最精彩的那次","rep"),("导出吧","rep"),
                          ("第二次还是第三次","rep"),("把音乐加进去","intent"),("帮我加字幕","intent"),
                          ("截第三次，五秒","window"),("帮我删除原视频","intent")]:
            with self.subTest(text=text):
                self.pending = None
                self.ask(text,kind)

    def test_level4_follow_up(self):
        self.ask("截一下，前三秒后一秒","rep")
        p = self.say("第二次")["preview"]
        self.assertEqual((p["visible_rep"],p["before_seconds"],p["after_seconds"]),(2,3,1))
        self.ask("再长一点","side")
        self.ask("前面","seconds")
        p = self.say("一秒")["preview"]
        self.assertEqual((p["before_seconds"],p["after_seconds"]),(4,1))
        self.assertTrue(p["requires_confirmation"])
        self.ask("加两秒","side")
        self.assertEqual(self.say("后面")["preview"]["after_seconds"],3)

    def test_level5_cancel_and_replace(self):
        self.say("第三次")
        self.ask("前面再加一点","seconds")
        self.assertTrue(self.say("算了")["ok"])
        self.assertIsNone(self.pending)
        self.ask("导出第九次","rep")
        self.assertEqual(self.say("第二次")["preview"]["visible_rep"],2)
        self.ask("帮我截最好的那次","rep")
        self.assertEqual(self.say("换成第四次，前两秒后一秒")["preview"]["visible_rep"],4)

    def test_missing_window(self):
        self.ask("第三次截五秒","window")
        p = self.say("前三秒后两秒")["preview"]
        self.assertEqual((p["visible_rep"],p["before_seconds"],p["after_seconds"]),(3,3,2))

    def test_question_is_not_permission(self):
        self.say("第二次")
        self.ask("可以导出吗？","intent")
        self.ask("导出还是只看一下？","intent")
        self.ask("导出最好的那次","rep")
        self.assertEqual(self.say("就第三次吧")["preview"]["visible_rep"],3)

    def test_incomplete_answer_does_not_lose_target(self):
        self.ask("截第三次共五秒","window")
        self.ask("前2秒后2秒","window")
        self.ask("好","window")
        self.assertEqual(self.say("前4秒后1秒")["preview"]["visible_rep"],3)

    def test_alternative_wording(self):
        self.say("第二次")
        self.ask("开头多一点","seconds")
        self.assertEqual(self.say("半秒")["preview"]["before_seconds"],2.5)
        self.ask("缩短一点","side")
        self.assertEqual(self.say("后面一秒")["preview"]["after_seconds"],1)
        self.ask("再长点","side")
        self.assertEqual(self.say("前面加一秒")["preview"]["before_seconds"],3.5)

    def test_model_clarification(self):
        r = self.say("来个有冲击力的镜头", ("clarify", {"kind":"rep"}))
        self.assertEqual(r["pending"]["kind"],"rep")
        self.assertEqual(self.say("最后一次")["preview"]["visible_rep"],5)
