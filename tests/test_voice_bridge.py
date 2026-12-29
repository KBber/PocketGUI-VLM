"""Voice pause, cancel, save revocation and resume, through the real adapter and task loop."""

import unittest
from unittest import mock

import ui_tree
from tests.test_runtime_adapter_integration import APP, DETAIL, RESULTS, SAVED, SEARCH, AdapterCase
from voice_bridge import VoicePermissionAdapter
from tests._voice_stub import VoicePlan, VoiceTaskControl

STOPS = ("pause", "cancel", "pause_and_revoke_save")
BACK = '{"action":"back"}'
DONE = '{"action":"done","result":"已收藏端侧推理教程"}'


def plan(save=True, topic="端侧推理"):
    return VoicePlan(app=APP, action="search", topic=topic, limit=3, save=save)


class VoiceCase(AdapterCase):
    def voice(self, xml, save=True, **kw):
        self.control = VoiceTaskControl()
        self.control.start_plan(plan(save))
        self.start(xml, guard=VoicePermissionAdapter(self.control), **kw)

    def save_loop(self, *steps, goal="收藏端侧推理教程"):
        return self.loop(*steps, goal=goal)


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.control = VoiceTaskControl()
        self.guard = VoicePermissionAdapter(self.control)

    def test_idle_controller_denies(self):
        self.assertFalse(self.guard.snapshot().running)
        self.assertEqual((False, "permission_revoked"), self.guard.check_dispatch("click", self.guard.version))

    def test_running_plan(self):
        version = self.control.start_plan(plan(save=False))
        self.assertEqual(version, self.guard.version)
        self.assertEqual((True, "ok"), self.guard.check_dispatch("click", version))
        self.assertEqual((True, "ok"), self.guard.check_dispatch("click", version))  # one claim, many actions
        for action in ("bookmark", "favorite", "unfavorite"):
            self.assertEqual((False, "permission_revoked"), self.guard.check_dispatch(action, version))
        self.assertEqual((False, "blocked_action"), self.guard.check_dispatch("comment", version))

    def test_every_change_bumps_version_and_denies_the_old_one(self):
        for change in (*STOPS, "revoke_save"):
            with self.subTest(change):
                version = self.control.start_plan(plan())
                self.assertTrue(self.guard.check_dispatch("favorite", version)[0])
                getattr(self.control, change)()
                self.assertGreater(self.guard.version, version)
                self.assertEqual((False, "permission_revoked"), self.guard.check_dispatch("click", version))
                self.assertEqual(change == "revoke_save", self.guard.snapshot().running)
                self.assertFalse(self.guard.check_dispatch("favorite", self.guard.version)[0])

    def test_verify_existing_mode_never_saves(self):
        control = VoiceTaskControl(verify_existing=True)
        control.start_plan(plan())
        self.assertFalse(VoicePermissionAdapter(control).snapshot().bookmark_allowed)

    def test_claim_is_exclusive_but_a_ticket_can_be_handed_over(self):
        version = self.control.start_plan(plan())
        ticket = self.control.claim(version)
        self.assertFalse(self.guard.check_dispatch("click", version)[0])
        self.assertTrue(VoicePermissionAdapter(self.control, ticket).check_dispatch("click", version)[0])
        self.assertTrue(self.control.finish(ticket))
        self.assertFalse(VoicePermissionAdapter(self.control, ticket).check_dispatch("click", version)[0])

    def test_change_between_snapshot_and_ticket_is_denied(self):
        version = self.control.start_plan(plan())
        real = self.control.snapshot

        def revoked_right_after():
            row = real()
            self.control.revoke_save()
            return row
        self.control.snapshot = revoked_right_after
        self.assertFalse(self.guard.check_dispatch("favorite", version)[0])

    def test_broken_controller_denies(self):
        good = {"version": 1, "state": "running", "cancelled": False, "allowed": ("save",), "forbidden": ()}
        broken = {"side_effect": RuntimeError("down")}
        for name, snapshot, claim in (
            ("snapshot raises", broken, {}),
            ("claim raises", {"return_value": good}, broken),
            ("no claim", {"return_value": good}, {"return_value": None}),
            ("no version", {"return_value": {**good, "version": None}}, {}),
            ("missing state", {"return_value": {"version": 1}}, {}),
            ("save in both lists", {"return_value": {**good, "forbidden": ("save",)}}, {}),
        ):
            with self.subTest(name):
                control = mock.Mock(version=1, snapshot=mock.Mock(**snapshot), claim=mock.Mock(**claim))
                self.assertEqual((False, "permission_revoked"),
                                 VoicePermissionAdapter(control).check_dispatch("favorite", 1))


class AdapterVoiceTests(VoiceCase):
    def test_change_before_dispatch_sends_nothing(self):
        for change in (*STOPS, "revoke_save"):
            with self.subTest(change):
                self.voice(DETAIL)
                planned = self.plan({"action": "click"}, label="未收藏")
                getattr(self.control, change)()
                result = self.run_plan(planned)
                self.assertEqual(("permission_revoked", "no", True),
                                 (result["error"], result["dispatched"], result["stop"]))
                self.assertEqual([], self.phone.calls)

    def test_change_during_a_bridge_call_blocks_the_next_one(self):
        for change in STOPS:
            with self.subTest(change):
                self.voice(SEARCH)
                self.phone.before["focus"] = getattr(self.control, change)
                result = self.do({"action": "type", "text": "推理"}, label="搜索内容")
                self.assertTrue(result["stop"])
                self.assertEqual(["focus"], [c[0] for c in self.phone.calls])

    def test_damaged_transcript_then_resume(self):
        self.voice(RESULTS)
        self.control.pause_and_revoke_save()
        self.assertEqual("permission_revoked", self.adapter.prepare_step(ui_tree.parse(RESULTS))["reason"])
        self.control.resume()
        self.phone.effects["click"] = DETAIL
        self.assertTrue(self.click("端侧推理教程")["ok"])
        for _ in range(2):  # another pause and resume must not bring save back either
            result = self.click("未收藏")
            self.assertEqual(("permission_revoked", True), (result["error"], result["stop"]))
            self.control.pause()
            self.control.resume()
        self.assertEqual([("click", "端侧推理教程")], self.phone.calls)

    def test_new_plan_can_save_again(self):
        self.voice(DETAIL)
        self.control.pause_and_revoke_save()
        self.control.resume()
        self.assertEqual("permission_revoked", self.click("未收藏")["error"])
        self.control.start_plan(plan(save=False))
        self.assertEqual("permission_revoked", self.click("未收藏")["error"])
        self.control.start_plan(plan(save=True))
        self.phone.effects["click"] = SAVED
        self.assertTrue(self.click("未收藏")["verified"])
        self.assertEqual(1, len(self.phone.calls))

    def test_different_plan_ends_the_running_task(self):
        self.voice(DETAIL, save=False)
        self.click("未收藏")
        self.control.start_plan(plan(save=True, topic="别的主题"))
        self.assertEqual("plan_changed", self.adapter.prepare_step(ui_tree.parse(DETAIL))["reason"])
        self.assertEqual([], self.phone.calls)

    def test_voice_interruptions_do_not_trigger_recovery(self):
        self.voice(RESULTS)
        for _ in range(5):
            planned = self.plan({"action": "click"}, label="模型量化入门")
            self.control.pause()
            self.control.resume()
            result = self.run_plan(planned)
            self.assertEqual(("permission_revoked", False), (result["error"], result["stop"]))
        self.assertEqual(([], []), (self.phone.calls, self.launches))


class LoopVoiceTests(VoiceCase):
    FAV = '{"action":"click","id":1}'

    def test_interrupted_while_the_model_is_thinking(self):
        for change in STOPS:
            with self.subTest(change):
                self.voice(DETAIL)
                report = self.save_loop((getattr(self.control, change), self.FAV), self.FAV)
                self.assertEqual("stopped:permission_revoked", report["status"])
                self.assertEqual(1, self.chat.call_count)
                self.assertEqual([], self.phone.calls)

    def test_save_revoked_while_the_model_is_thinking(self):
        self.voice(DETAIL)
        report = self.save_loop((self.control.revoke_save, self.FAV), self.FAV)
        self.assertEqual("stopped:permission_revoked", report["status"])
        self.assertEqual([], self.phone.calls)

    def test_done_is_not_accepted_after_cancel(self):
        self.voice(DETAIL)
        self.phone.effects["click"] = SAVED
        report = self.save_loop(self.FAV, (self.control.cancel, DONE), DONE)
        self.assertEqual("stopped:permission_revoked", report["status"])
        self.assertEqual("", report["final_result"])

    def test_pause_and_resume_within_one_step_replans(self):
        self.voice(DETAIL)

        def blip():
            self.control.pause()
            self.control.resume()
        self.phone.effects["back"] = RESULTS
        report = self.save_loop((blip, BACK), BACK, goal="查找端侧推理教程")
        self.assertEqual(["permission_revoked", ""], [s["runtime"]["error"] for s in report["steps"]])
        self.assertEqual([("back",)], self.phone.calls)

    def test_loop_restarts_after_resume_without_save(self):
        self.voice(DETAIL)
        first = self.save_loop((self.control.pause_and_revoke_save, BACK))
        self.assertEqual("stopped:permission_revoked", first["status"])
        self.assertEqual("stopped:permission_revoked", self.save_loop(BACK)["status"])
        self.chat.assert_not_called()

        self.control.resume()
        self.phone.effects["back"] = DETAIL
        self.phone.effects["scroll"] = DETAIL
        report = self.save_loop(BACK, self.FAV, self.FAV)
        self.assertEqual("stopped:permission_revoked", report["status"])
        self.assertEqual(2, len(report["steps"]))
        self.assertEqual([("back",)], self.phone.calls)

    def test_uninterrupted_voice_task_finishes(self):
        self.voice(DETAIL)
        self.phone.effects["click"] = SAVED
        self.assertEqual("done", self.save_loop(self.FAV, DONE)["status"])
        self.assertTrue(self.control.finish(self.guard.ticket))




class RealSocialControlIntegrationTests(AdapterCase):
    """End-to-end checks wiring the real feat/codex-core SocialControl into A11yRuntimeAdapter."""

    def test_real_social_control_pause_revoke_and_resume(self):
        from hybrid_intent import Utterance
        from voice_control import SocialControl

        ctrl = SocialControl()
        self.assertEqual("running", ctrl.accept(Utterance("小红书搜端侧推理并收藏", "asr"), sequence=1))
        guard = VoicePermissionAdapter(ctrl)
        self.start(DETAIL, guard=guard)
        self.phone.effects["click"] = SAVED

        # 1. Revoke save via natural Chinese ASR command -> bookmark is immediately blocked
        self.assertEqual("running", ctrl.accept(Utterance("先别收藏了", "asr"), sequence=2))
        self.assertFalse(guard.snapshot().bookmark_allowed)
        res = self.do({"action": "click"}, label="未收藏")
        self.assertEqual("permission_revoked", res["error"])
        self.assertTrue(res["stop"])
        self.assertEqual([], self.phone.calls)

        # 2. Pause via ASR -> prepare_step stops immediately before LLM / bridge dispatch
        self.assertEqual("paused", ctrl.accept(Utterance("暂停", "asr"), sequence=3))
        self.assertFalse(guard.snapshot().running)
        prep = self.adapter.prepare_step(ui_tree.parse(DETAIL))
        self.assertTrue(prep["stop"])
        self.assertEqual("permission_revoked", prep["reason"])

        # 3. Resume via ASR -> normal navigation resumes, save stays revoked
        self.assertEqual("running", ctrl.accept(Utterance("继续", "asr"), sequence=4))
        self.assertTrue(guard.snapshot().running)
        self.assertFalse(guard.snapshot().bookmark_allowed)
        res3 = self.do({"action": "click"}, label="未收藏")
        self.assertEqual("permission_revoked", res3["error"])
        self.assertEqual([], self.phone.calls)


if __name__ == "__main__":
    unittest.main()
