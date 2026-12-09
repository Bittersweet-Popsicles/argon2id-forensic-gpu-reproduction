"""Check legacy entry routing without installations, compilation or GPU work."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import portable_cuda_runner as runner
import build_cuda_comparison as build
from vs2026_environment import check_build_path


class EntryPointTests(unittest.TestCase):
    def test_non_ascii_build_root_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'non-ASCII'):
            check_build_path(Path.cwd()/'tmp/한글')

    def test_ascii_build_root_is_accepted(self):
        check_build_path(Path.cwd()/'tmp/ascii')

    def test_build_failure_reports_exit_and_log_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs=Path(tmp)
            (logs/'shared_configure.log').write_text('compiler identification only\n',encoding='utf-8')
            message=str(build.build_failure('12.9','shared','configure',logs,3221226505))
        self.assertIn('0xC0000409',message)
        self.assertIn('compiler identification only',message)
        self.assertIn('shared_configure.log',message)

    def test_vs2026_legacy_command_forwards_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            here=Path(tmp)
            entry=here/'vs2026_reproduce_all.py'
            entry.touch()
            (here/'README_VS2026.md').touch()
            args=['portable_cuda_runner.py','--prepare','--idle-timeout','120']
            with patch.object(runner,'HERE',here),patch.object(sys,'argv',args), \
                    patch.object(runner.subprocess,'run') as run,patch.object(runner,'main') as legacy:
                runner.cli()
            run.assert_called_once_with([sys.executable,str(entry),*args[1:]],check=True)
            legacy.assert_not_called()

    def test_older_package_keeps_original_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(runner,'HERE',Path(tmp)),patch.object(runner,'main') as legacy, \
                    patch.object(runner.subprocess,'run') as run:
                runner.cli()
            legacy.assert_called_once()
            run.assert_not_called()

    def test_vs2026_missing_component_help_matches_pinned_toolset(self):
        with patch.dict(os.environ,{'ARGON2_VS_GENERATION':'2026'}):
            message=str(build.build_tools_error('Missing component'))
        self.assertIn('MSVC v142',message)
        self.assertIn('19.29.30159',message)
        self.assertIn('vs2026_reproduce_all.py',message)
        self.assertNotIn('MSVC v143',message)
        self.assertNotIn('Visual Studio 2022',message)


if __name__=='__main__':unittest.main()
