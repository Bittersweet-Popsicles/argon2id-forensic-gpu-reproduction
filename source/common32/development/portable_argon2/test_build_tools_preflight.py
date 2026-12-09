"""Build prerequisite failure tests; no CUDA compilation or measurements."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import build_cuda_comparison as build
import portable_cuda_runner as runner


class BuildToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.vswhere = self.root / 'Microsoft Visual Studio/Installer/vswhere.exe'
        self.vswhere.parent.mkdir(parents=True)
        self.vswhere.touch()
        self.install = self.root / 'VS 2022'
        self.script = self.install / 'VC/Auxiliary/Build/vcvars64.bat'
        self.script.parent.mkdir(parents=True)
        self.script.touch()
        self.env = patch.dict(os.environ, {'ProgramFiles(x86)': str(self.root)}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def process(self, output='', code=0):
        return subprocess.CompletedProcess([], code, stdout=output, stderr='')

    def test_missing_installer(self):
        self.vswhere.unlink()
        with self.assertRaisesRegex(build.BuildToolsError, 'discovery tool not found'):
            build.developer_environment()

    def test_installer_without_cpp_component(self):
        with patch.object(build.subprocess, 'run', return_value=self.process()):
            with self.assertRaisesRegex(build.BuildToolsError, 'component query returned no installation'):
                build.developer_environment()

    def test_missing_sdk(self):
        responses = [self.process(str(self.install)), self.process('VCToolsVersion=14.40.33807\nPATH=C:\\tools')]
        with patch.object(build.subprocess, 'run', side_effect=responses):
            with self.assertRaisesRegex(build.BuildToolsError, 'Windows SDK was not initialized'):
                build.developer_environment()

    def test_environment_setup_failure(self):
        responses = [self.process(str(self.install)), self.process('SDK not found', 1)]
        with patch.object(build.subprocess, 'run', side_effect=responses):
            with self.assertRaisesRegex(build.BuildToolsError, 'environment setup failed'):
                build.developer_environment()

    def test_valid_environment(self):
        responses = [self.process(str(self.install)), self.process(
            'VCToolsVersion=14.40.33807\nWindowsSDKVersion=10.0.22621.0\\\nPath=C:\\tools')]
        with patch.object(build.subprocess, 'run', side_effect=responses), \
                patch.object(build.shutil, 'which', return_value=r'C:\tools\cl.exe'):
            env = build.developer_environment()
        self.assertEqual(env['VCTOOLSVERSION'], '14.40.33807')
        self.assertEqual(env['WINDOWSSDKVERSION'], '10.0.22621.0\\')

    def test_bootstrap_stops_before_file_preparation(self):
        with patch.object(runner, 'CT', self.root / 'ct'), \
                patch.object(build, 'check_build_tools', side_effect=build.BuildToolsError('missing C++')), \
                patch.object(runner, 'extract_verified') as extract, \
                patch.object(runner, 'verify_sources') as verify:
            with self.assertRaises(build.BuildToolsError):
                runner.bootstrap()
            extract.assert_not_called()
            verify.assert_not_called()
        self.assertFalse((self.root / 'ct').exists())

    def test_check_cli_does_not_bootstrap(self):
        with patch('sys.argv', ['runner', '--check-build-tools']), \
                patch.object(build, 'check_build_tools') as check, \
                patch.object(runner, 'bootstrap') as bootstrap:
            runner.main()
        check.assert_called_once()
        bootstrap.assert_not_called()


if __name__ == '__main__':
    unittest.main()
