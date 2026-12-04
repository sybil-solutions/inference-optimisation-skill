import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/inference-optimisation/scripts"
sys.path.insert(0, str(SCRIPTS))
import mem_macos


class MacMemoryTests(unittest.TestCase):
    def stats(self, page_size):
        return (f'Mach Virtual Memory Statistics: (page size of {page_size} bytes)\n'
                'Pages free:                               100.\n'
                'Pages active:                             900.\n'
                'Pages inactive:                           200.\n'
                'Pages speculative:                         50.\n'
                'Pages wired down:                         700.\n'
                'Pages occupied by compressor:             400.\n')

    def test_sysctl_and_vm_stat_are_mocked_on_any_os(self):
        for page_size in (4096, 16384):
            with self.subTest(page_size=page_size), patch.object(mem_macos.subprocess, "run", side_effect=[
                    Mock(stdout="68719476736\n"), Mock(stdout=self.stats(page_size))]) as run:
                self.assertEqual(mem_macos.probe(), 68719476736 - 350 * page_size)
                self.assertEqual(run.call_args_list[0].args[0], ["sysctl", "-n", "hw.memsize"])
                self.assertEqual(run.call_args_list[1].args[0], ["vm_stat"])
                self.assertTrue(all(call.kwargs["shell"] is False for call in run.call_args_list))

    def test_invalid_or_missing_counters_fail_closed(self):
        for total, stats in (("0", self.stats(4096)), ("bad", self.stats(4096)),
                             ("4096", self.stats(16384)), ("68719476736", "unavailable"),
                             ("68719476736", self.stats(16384).replace("Pages free", "missing"))):
            with self.subTest(total=total), self.assertRaises((ValueError, KeyError)):
                mem_macos.memory_bytes(total, stats)


class QueueTests(unittest.TestCase):
    def test_lock_serializes_and_recovers_after_owner_is_killed(self):
        # Real independent processes: the second cannot acquire until the first dies.
        with tempfile.TemporaryDirectory() as directory:
            code = ("import importlib.util, sys; "
                    "s=importlib.util.spec_from_file_location('gpu_queue',sys.argv[1]); "
                    "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                    "lock=m.gpu_lock(sys.argv[2]); lock.__enter__(); "
                    "print('acquired',flush=True); sys.stdin.read(); lock.__exit__(None,None,None)")
            argv = [sys.executable, "-c", code, str(SCRIPTS / "run_queue.py"), str(Path(directory) / "lock")]
            owner = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            contender = None
            try:
                self.assertEqual(owner.stdout.readline().strip(), "acquired")
                contender = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                with self.assertRaises(subprocess.TimeoutExpired):
                    contender.communicate(timeout=0.2)
                owner.kill()
                owner.communicate(timeout=5)
                stdout, stderr = contender.communicate(timeout=5)
                self.assertEqual(contender.returncode, 0, stderr)
                self.assertEqual(stdout.strip(), "acquired")
                self.assertTrue((Path(directory) / "lock").exists())
            finally:
                for process in (owner, contender):
                    if process is not None:
                        if process.poll() is None:
                            process.kill()
                        process.communicate(timeout=5)

    def test_queue_wrapper_passes_argv_and_returns_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fake.py"
            fake.write_text("import json,sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(7 if 'configs/bad.json' in sys.argv else 0)\n")
            env = dict(os.environ, BENCH=str(fake), QUEUE_LOCK=str(Path(directory) / "lock"),
                       BENCH_FLAGS="--long 32 --reps 2")
            result = subprocess.run(["bash", str(SCRIPTS / "queue.sh"), "ctl", "bad", "ctl"],
                                    cwd=directory, env=env, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("QUEUE_DONE", result.stdout)
            self.assertEqual(json.loads((Path(directory) / "runs-ctl.log").read_text()),
                             ["run", "configs/ctl.json", "--long", "32", "--reps", "2"])
