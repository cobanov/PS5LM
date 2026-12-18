"""Exercise build-app.sh's real UI compiler queue without a PS5 SDK.

The extracted fragment is deliberately bounded by stable surrounding commands;
if the build script is reorganized, update this harness rather than testing a
copy of the scheduling algorithm.
"""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]

# One locked record makes overlapping fake compiler processes observable without
# timing assertions. Both the C and C++ paths use this executable.
COMPILER = r'''
import fcntl
import json
import os
from pathlib import Path
import sys
import time

source = Path(sys.argv[sys.argv.index('-c') + 1])
output = Path(sys.argv[sys.argv.index('-o') + 1])
state_path = Path(os.environ['QUEUE_STATE'])
def record(starting):
    with state_path.open('r+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        state = json.load(stream)
        state['active'] += 1 if starting else -1
        state['peak'] = max(state['peak'], state['active'])
        if starting:
            state['started'].append(source.name)
        stream.seek(0)
        json.dump(state, stream)
        stream.truncate()

record(True)
failed = source.name == os.environ.get('FAIL_SOURCE')
try:
    # A failure can finish before the parent reaches wait; successful compilers
    # stay alive briefly so the concurrency bound is meaningfully exercised.
    if not failed:
        time.sleep(0.08)
        output.write_text('fake object\n')
finally:
    record(False)
sys.exit(17 if failed else 0)
'''


class BuildAppQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = (ROOT / 'scripts/build-app.sh').read_text()
        start = script.index('kit_objects=()\n')
        end = script.index('rm -f "$obj/libps5lm_kit.a"', start)
        cls.queue = script[start:end]

    def run_queue(self, jobs='2', fail=None, cached=(), count=5, host_cpus=2):
        with tempfile.TemporaryDirectory(prefix='ps5lm-build-queue-') as directory:
            root = Path(directory)
            kit = root / 'kit'
            obj = root / 'obj'
            (kit / 'src').mkdir(parents=True)
            (obj / 'kit').mkdir(parents=True)
            (root / 'ps5/app').mkdir(parents=True)
            compiler = root / 'ps5/app/ps5cc'
            compiler.write_text(f'#!{sys.executable}\n' + COMPILER)
            compiler.chmod(0o755)
            state_path = root / 'state.json'
            state_path.write_text(json.dumps({'active': 0, 'peak': 0, 'started': []}))
            sources = []
            for index in range(count):
                extension = 'c' if index % 2 else 'cpp'
                source = kit / 'src' / f'{index}.{extension}'
                source.write_text('// fake input\n')
                sources.append(source)
                if index in cached:
                    output = obj / 'kit' / (source.name + '.o')
                    output.write_text('cached object\n')
                    # Avoid depending on filesystem timestamp granularity.
                    os.utime(output, (time.time() + 10, time.time() + 10))

            setup = '\n'.join([
                'set -euo pipefail',
                f'root={shlex.quote(str(root))}',
                f'kit={shlex.quote(str(kit))}',
                f'obj={shlex.quote(str(obj))}',
                'kitflags=()',
                'kit_sources=(' + ' '.join(shlex.quote(str(p)) for p in sources) + ')',
                'cxx() { "$root/ps5/app/ps5cc" "$@"; }',
                # Keep the default deterministic, independent of runner size.
                f'nproc() {{ printf "{host_cpus}\\n"; }}',
            ])
            env = os.environ.copy()
            env.pop('CMAKE_BUILD_PARALLEL_LEVEL', None)
            env.pop('FAIL_SOURCE', None)
            if jobs is not None:
                env['CMAKE_BUILD_PARALLEL_LEVEL'] = jobs
            if fail is not None:
                env['FAIL_SOURCE'] = sources[fail].name
            env['QUEUE_STATE'] = str(state_path)
            completed = subprocess.run(
                ['bash', '-c', setup + '\n' + self.queue],
                env=env, capture_output=True, text=True, timeout=10,
            )
            state = json.loads(state_path.read_text())
            objects = {p.name: p.read_text() for p in (obj / 'kit').glob('*.o')}
            return completed, state, objects

    def test_success_respects_job_limit(self):
        for jobs in ('1', '2', '3'):
            with self.subTest(jobs=jobs):
                result, state, objects = self.run_queue(jobs=jobs)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(state['started']), 5)
                self.assertEqual(state['active'], 0)
                self.assertGreaterEqual(state['peak'], 1)
                self.assertLessEqual(state['peak'], int(jobs))
                self.assertEqual(len(objects), 5)

    def test_fast_compiler_failures_are_not_lost(self):
        # The old nproc/bare-wait loop loses failures on a many-core host;
        # CMAKE_BUILD_PARALLEL_LEVEL must take precedence over that host size.
        for position in (0, 2, 4):
            with self.subTest(position=position):
                result, state, _ = self.run_queue(fail=position, host_cpus=64)
                self.assertEqual(result.returncode, 17, result.stderr)
                self.assertEqual(state['active'], 0)
                self.assertLessEqual(state['peak'], 2)

    def test_cached_objects_skip_compilation(self):
        result, state, objects = self.run_queue(cached=(0, 2, 4))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(state['started']), ['1.c', '3.c'])
        self.assertEqual(state['active'], 0)
        for index in (0, 2, 4):
            self.assertEqual(objects[f'{index}.cpp.o'], 'cached object\n')

    def test_all_cached_or_empty_sources_need_no_wait(self):
        for count, cached in ((0, ()), (5, range(5))):
            with self.subTest(count=count):
                result, state, _ = self.run_queue(count=count, cached=cached)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(state['started'], [])
                self.assertEqual(state['active'], 0)

    def test_invalid_job_limits_fail_before_compiling(self):
        for jobs in ('0', '-1', '01', 'two'):
            with self.subTest(jobs=jobs):
                result, state, _ = self.run_queue(jobs=jobs)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('invalid job limit', result.stderr)
                self.assertEqual(state['started'], [])

    def test_default_uses_nproc(self):
        result, state, _ = self.run_queue(jobs=None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLessEqual(state['peak'], 2)
        self.assertEqual(len(state['started']), 5)


class NativeBuildPreflightTests(unittest.TestCase):
    def test_early_failure_removes_previous_success_report(self):
        cases = (
            ({'BUILD_JOBS': '0'}, 'BUILD_JOBS must be a positive integer'),
            ({'BUILD_JOBS': '2', 'LLVM_CONFIG': 'ps5lm-nonexistent-llvm-config-for-test'},
             'LLVM_CONFIG'),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with tempfile.TemporaryDirectory(prefix='ps5lm-native-preflight-') as directory:
                    root = Path(directory)
                    (root / 'scripts').mkdir()
                    script = root / 'scripts/test-native-build.sh'
                    script.write_text((ROOT / 'scripts/test-native-build.sh').read_text())
                    report = root / 'build/native-ci/result.json'
                    report.parent.mkdir(parents=True)
                    report.write_text('{"status": "passed"}\n')
                    env = os.environ.copy()
                    env.update(overrides)
                    result = subprocess.run(
                        ['bash', str(script)], env=env,
                        capture_output=True, text=True, timeout=5,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(message, result.stderr)
                    self.assertFalse(report.exists())
                    # These failures must occur before any dependency bootstrap.
                    self.assertFalse((root / '.deps').exists())



class ApplyPatchesTests(unittest.TestCase):
    SCRIPT = str(ROOT / 'scripts/apply-patches.sh')

    def init_repo(self, root: Path) -> Path:
        tree = root / 'tree'
        tree.mkdir()
        subprocess.run(['git', '-C', str(tree), 'init', '-q'], check=True)
        subprocess.run(['git', '-C', str(tree), 'config', 'user.name', 'Test'], check=True)
        subprocess.run(['git', '-C', str(tree), 'config', 'user.email', 'test@example.com'], check=True)
        (tree / 'a.txt').write_text('line1\nline2\nline3\n', encoding='utf-8')
        subprocess.run(['git', '-C', str(tree), 'add', 'a.txt'], check=True)
        subprocess.run(['git', '-C', str(tree), 'commit', '-q', '-m', 'init'], check=True)
        return tree

    def make_patch(self, tree: Path, out: Path, files: dict, reset_after: bool = True) -> Path:
        for rel, content in files.items():
            target = tree / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding='utf-8')
            subprocess.run(['git', '-C', str(tree), 'add', '-N', rel], check=True)
        diff = subprocess.check_output(['git', '-C', str(tree), 'diff'], text=True)
        out.write_text(diff, encoding='utf-8')
        if reset_after:
            subprocess.run(['git', '-C', str(tree), 'reset', '-q', '--hard', 'HEAD'], check=True)
            subprocess.run(['git', '-C', str(tree), 'clean', '-q', '-fd'], check=True)
        return out

    def run_apply(self, tree: Path, *patches: Path):
        return subprocess.run(
            ['bash', self.SCRIPT, str(tree), *(str(p) for p in patches)],
            capture_output=True, text=True, timeout=10,
        )

    def test_idempotent_double_apply_with_overlapping_patches(self):
        with tempfile.TemporaryDirectory(prefix='ps5lm-apply-overlap-') as d:
            root = Path(d)
            tree = self.init_repo(root)
            p1 = self.make_patch(tree, root / '0001.patch', {'a.txt': 'line1\nline2_p1\nline3\n'}, reset_after=False)
            subprocess.run(['git', '-C', str(tree), 'commit', '-q', '-am', 'p1'], check=True)
            p2 = self.make_patch(tree, root / '0002.patch', {'a.txt': 'line1\nline2_p1\nline3_p2\n'}, reset_after=True)
            subprocess.run(['git', '-C', str(tree), 'reset', '-q', '--hard', 'HEAD~1'], check=True)

            r1 = self.run_apply(tree, p1, p2)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            r2 = self.run_apply(tree, p1, p2)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual((tree / 'a.txt').read_text(encoding='utf-8'), 'line1\nline2_p1\nline3_p2\n')

    def test_edited_patch_resets_and_reapplies_cleanly(self):
        with tempfile.TemporaryDirectory(prefix='ps5lm-apply-edit-') as d:
            root = Path(d)
            tree = self.init_repo(root)
            p1 = self.make_patch(tree, root / '0001.patch', {'a.txt': 'line1\nline2_p1\nline3\n', 'new_hdr.h': '// v1\n'}, reset_after=False)
            subprocess.run(['git', '-C', str(tree), 'add', 'new_hdr.h'], check=True)
            subprocess.run(['git', '-C', str(tree), 'commit', '-q', '-am', 'p1'], check=True)
            p2 = self.make_patch(tree, root / '0002.patch', {'a.txt': 'line1\nline2_p1\nline3_v2\n'}, reset_after=True)
            subprocess.run(['git', '-C', str(tree), 'reset', '-q', '--hard', 'HEAD~1'], check=True)

            self.assertEqual(self.run_apply(tree, p1, p2).returncode, 0)
            self.assertEqual((tree / 'new_hdr.h').read_text(encoding='utf-8'), '// v1\n')

            # Edit 0002.patch in place (simulating v2 -> v3opt patch update).
            p2.write_text(p2.read_text(encoding='utf-8').replace('line3_v2', 'line3_v3'), encoding='utf-8')
            r2 = self.run_apply(tree, p1, p2)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual((tree / 'a.txt').read_text(encoding='utf-8'), 'line1\nline2_p1\nline3_v3\n')

    def test_modified_untracked_file_created_by_patch_is_detected(self):
        with tempfile.TemporaryDirectory(prefix='ps5lm-apply-untracked-') as d:
            root = Path(d)
            tree = self.init_repo(root)
            p1 = self.make_patch(tree, root / '0001.patch', {'new_hdr.h': '// pristine\n'})

            self.assertEqual(self.run_apply(tree, p1).returncode, 0)
            (tree / 'new_hdr.h').write_text('// manual edit\n', encoding='utf-8')

            # Must NOT falsely report clean/up-to-date when an untracked patch file was altered.
            r2 = self.run_apply(tree, p1)
            self.assertNotEqual(r2.returncode, 0)

    def test_appending_patch_preserves_existing_file_mtimes_while_removing_patch_resets(self):
        with tempfile.TemporaryDirectory(prefix='ps5lm-apply-append-') as d:
            root = Path(d)
            tree = self.init_repo(root)
            p1 = self.make_patch(tree, root / '0001.patch', {'a.txt': 'line1\nline2_p1\nline3\n'})
            p2 = self.make_patch(tree, root / '0002.patch', {'b.txt': 'extra\n'})

            self.assertEqual(self.run_apply(tree, p1).returncode, 0)
            mtime_before = (tree / 'a.txt').stat().st_mtime_ns

            # Appending p2 must keep a.txt untouched (same mtime) and add b.txt.
            r_append = self.run_apply(tree, p1, p2)
            self.assertEqual(r_append.returncode, 0, r_append.stderr)
            self.assertEqual((tree / 'a.txt').stat().st_mtime_ns, mtime_before)
            self.assertEqual((tree / 'b.txt').read_text(encoding='utf-8'), 'extra\n')

            # Dropping p2 (like build-llama.sh without fleet patches) resets cleanly.
            r_drop = self.run_apply(tree, p1)
            self.assertEqual(r_drop.returncode, 0, r_drop.stderr)
            self.assertFalse((tree / 'b.txt').exists())

    def test_relative_patch_paths_work_from_any_cwd(self):
        with tempfile.TemporaryDirectory(prefix='ps5lm-apply-rel-') as d:
            root = Path(d)
            tree = self.init_repo(root)
            patches_dir = root / 'pdir'
            patches_dir.mkdir()
            p1 = self.make_patch(tree, patches_dir / '0001.patch', {'a.txt': 'line1\nline2_rel\nline3\n'})
            res = subprocess.run(
                ['bash', self.SCRIPT, str(tree), 'pdir/0001.patch'],
                cwd=str(root), capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((tree / 'a.txt').read_text(encoding='utf-8'), 'line1\nline2_rel\nline3\n')

if __name__ == '__main__':
    unittest.main()
