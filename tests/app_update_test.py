"""Run the native updater against ZIPs in a disposable /data tree. No network."""
# SPDX-License-Identifier: GPL-3.0-or-later
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def fixture(path, extra=None, title='PPSA99575', version='01.013.000'):
    with ZipFile(path, 'w', ZIP_DEFLATED) as z:
        z.mkdir('PPSA99575/')
        z.writestr('PPSA99575/sce_sys/param.json',
                   f'{{"titleId":"{title}","contentVersion":"{version}"}}')
        for name in ['eboot.bin', 'sce_module/libc.prx', 'assets/fonts/manrope-500.huifont', 'sce_sys/icon0.png']:
            z.writestr('PPSA99575/' + name, b'new' * 30000)
        if extra:
            z.writestr(extra, b'bad')


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    if len(sys.argv) == 3:  # optional, locally downloaded v0.13.0 release
        (root / 'good.zip').write_bytes(Path(sys.argv[2]).read_bytes())
    else:
        fixture(root / 'good.zip')
    fixture(root / 'traversal.zip', 'PPSA99575/../../outside')
    fixture(root / 'wrong.zip', title='OTHER')
    fixture(root / 'old.zip', version='01.012.000')
    link = ZipInfo('PPSA99575/link')
    link.external_attr = 0o120777 << 16
    fixture(root / 'link.zip', link)
    (root / 'broken.zip').write_bytes(b'incomplete archive')
    for path in root.glob('*.zip'):
        path.with_suffix('.sha').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    subprocess.run([str(Path(sys.argv[1]).resolve()), directory], check=True, timeout=60)
