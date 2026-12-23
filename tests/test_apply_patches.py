"""scripts/apply-patches.sh on a small tree: what it applies, resets and refuses to delete."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('bash') and shutil.which('git'), 'needs bash and git')
class ApplyPatchesTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='apply-patches-'))
        self.addCleanup(shutil.rmtree, self.dir)
        self.tree = self.dir / 'tree'
        self.tree.mkdir()
        self.git('init', '-q')
        (self.tree / 'a.txt').write_text(''.join(f'line {i}\n' for i in range(40)))
        self.git('add', 'a.txt')
        self.git('-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-qm', 'base')
        self.patches = [self.patch('0001.patch', 3, 'one'), self.patch('0002.patch', 30, 'two')]

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.tree), *args], check=True, capture_output=True, text=True).stdout

    def patch(self, name, line, text):
        """A patch that changes one line of a.txt as committed."""
        lines = [f'line {i}\n' for i in range(40)]
        old = lines[line]
        body = ''.join(' ' + x for x in lines[line - 3:line]) + '-' + old + f'+{text}\n' + ''.join(
            ' ' + x for x in lines[line + 1:line + 4])
        path = self.dir / name
        path.write_text(f'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -{line - 2},7 +{line - 2},7 @@\n{body}')
        return path

    def apply(self, *patches):
        env = dict(os.environ, LC_ALL='C')
        return subprocess.run(['bash', str(ROOT / 'scripts/apply-patches.sh'), str(self.tree),
                               *map(str, patches or self.patches)], capture_output=True, text=True, env=env)

    def text(self):
        return (self.tree / 'a.txt').read_text()

    def test_an_empty_stamp_counts_as_none(self):
        self.assertEqual(self.apply().returncode, 0)
        (self.tree / '.git/ps5lm-patches').write_text('')
        self.assertEqual(self.apply().returncode, 0)
        self.assertIn('two\n', self.text())

    def test_applies_and_follows_a_changed_patch(self):
        self.assertEqual(self.apply().returncode, 0)
        self.assertIn('one\n', self.text())
        self.patch('0001.patch', 3, 'uno')
        self.assertEqual(self.apply().returncode, 0)
        self.assertIn('uno\n', self.text())
        self.assertNotIn('one\n', self.text())
        self.assertIn('two\n', self.text())

    def test_keeps_hand_edits_when_a_patch_changes(self):
        self.assertEqual(self.apply().returncode, 0)
        (self.tree / 'a.txt').write_text(self.text().replace('line 15\n', 'my edit\n'))
        (self.tree / 'new.c').write_text('mine\n')
        self.assertEqual(self.apply().returncode, 0)  # as before: checked patch by patch
        self.patch('0001.patch', 3, 'uno')
        done = self.apply()
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('edited by hand', done.stderr)
        self.assertIn('my edit\n', self.text())
        self.assertEqual((self.tree / 'new.c').read_text(), 'mine\n')
        # Once the tree is reset by hand, the new patches go in.
        self.git('reset', '-q', '--hard')
        self.git('clean', '-qfd')
        self.assertEqual(self.apply().returncode, 0)
        self.assertIn('uno\n', self.text())

    def test_adding_a_patch_keeps_the_mark(self):
        self.assertEqual(self.apply(self.patches[0]).returncode, 0)
        (self.tree / 'new.c').write_text('mine\n')
        self.assertEqual(self.apply().returncode, 0)
        self.patch('0002.patch', 30, 'dos')
        self.assertNotEqual(self.apply().returncode, 0)
        self.assertTrue((self.tree / 'new.c').exists())


if __name__ == '__main__':
    unittest.main()
