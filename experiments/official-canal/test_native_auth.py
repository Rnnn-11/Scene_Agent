"""Offline checks. Run with the pinned native Python and harness on PYTHONPATH."""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from codeverse3d.agents import backends
from codeverse3d.proc import scrub_secrets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "CoWorld/runtime/benchmark"))
from native_runner import CodexCLITransport, ModelError, install_mify_agent


class NativeAuthTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.session = SimpleNamespace(ws=SimpleNamespace(root=root), job=SimpleNamespace(env={}))
        wrapper = HERE / "bin/codex"
        self.stub = root / "test-cli"
        self.stub.write_text(
            "#!/usr/bin/env python3\nimport os,sys\n"
            "assert os.getenv('XM_API_KEY')=='fixture-only'\n"
            "assert not any('fixture-only' in x for x in sys.argv)\n"
            "assert any('shell_environment_policy.exclude' in x and 'XM_API_KEY' in x for x in sys.argv)\n"
        )
        self.stub.chmod(0o700)
        env = dict(PATH=f"{wrapper.parent}:{os.environ['PATH']}", XM_API_KEY="fixture-only",
                   CODEX_API_KEY="other", OPENAI_API_KEY="other", MIFY_CODEX_BIN=str(self.stub),
                   COWORLD_MIFY_WRAPPER_SHA256=hashlib.sha256(wrapper.read_bytes()).hexdigest())
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.object(backends, "CodexAgent", backends.CodexAgent))

    def test_native_agent_only(self):
        self.assertNotIn("XM_API_KEY", backends.CodexAgent("fixture").build_env(self.session))
        install_mify_agent()
        agent = backends.CodexAgent("fixture")
        env = agent.build_env(self.session)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("CODEX_API_KEY", env)
        self.assertNotIn("XM_API_KEY", scrub_secrets(env))
        subprocess.run([agent.binary, "exec"], env=env, check=True)

    def test_serial_chat_and_rate_limit(self):
        from concurrent.futures import ThreadPoolExecutor
        import time

        active = peak = 0
        def fake(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            time.sleep(0.02)
            active -= 1
            return request.label

        os.environ["COWORLD_NATIVE_SERIAL"] = "1"
        client = CodexCLITransport("test")
        req = SimpleNamespace(label="zone-layout")
        with patch.object(client, "_generate", side_effect=fake), ThreadPoolExecutor(6) as pool:
            self.assertEqual(list(pool.map(client.generate, [req] * 6)), [req.label] * 6)
        self.assertEqual(peak, 1)
        with patch.object(client, "_generate", side_effect=ModelError("429", attempts=1)) as send, \
                patch("native_runner.time.sleep") as sleep:
            with self.assertRaises(ModelError):
                client.generate(req)
            sleep.assert_called_once_with(60)
            send.assert_called_once()

    def test_cli_sessions_share_lock_across_exec(self):
        import time
        self.stub.write_text(
            "#!/usr/bin/env python3\nimport sys,time,pathlib\n"
            "with pathlib.Path(__file__).with_name('order').open('a') as f:\n"
            "    print('begin', time.monotonic(), file=f, flush=True)\n"
            "    time.sleep(0.4)\n"
            "    print('end', time.monotonic(), file=f, flush=True)\n"
        )
        jobs = [subprocess.Popen([HERE / "serial/codex", "exec"]) for _ in range(2)]
        self.assertEqual([job.wait(timeout=20) for job in jobs], [0, 0])
        lines = self.stub.with_name("order").read_text().splitlines()
        self.assertEqual([line.split()[0] for line in lines], ["begin", "end", "begin", "end"])
        self.assertGreater(float(lines[2].split()[1])-float(lines[0].split()[1]), 4.6)

    def test_other_transports_unchanged(self):
        del os.environ["COWORLD_MIFY_WRAPPER_SHA256"]
        original = backends.CodexAgent
        install_mify_agent()
        self.assertIs(backends.CodexAgent, original)

    def test_refuse_wrong_wrapper_and_missing_secret(self):
        with patch.dict(os.environ, COWORLD_MIFY_WRAPPER_SHA256="wrong"):
            with self.assertRaisesRegex(RuntimeError, "wrapper"):
                install_mify_agent()
        del os.environ["XM_API_KEY"]
        with self.assertRaisesRegex(RuntimeError, "credential"):
            install_mify_agent()


if __name__ == "__main__":
    unittest.main()
