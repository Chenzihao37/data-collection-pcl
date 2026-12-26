"""Host admission must not make an existing run unreachable."""
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

from portable import fleet


class HostAdmission(unittest.IsolatedAsyncioTestCase):
    async def test_busy_host_allows_preflight_only(self):
        with patch.object(fleet.runner, "check_resources", side_effect=RuntimeError("busy")), \
                redirect_stderr(StringIO()) as output:
            self.assertTrue(await fleet.host_ready("check", None, False))
            self.assertFalse(await fleet.host_ready("run", None, False))
        self.assertIn("busy", output.getvalue())
        self.assertIn("--wait-for-host", output.getvalue())

    async def test_wait_then_submit(self):
        with patch.object(fleet.runner, "check_resources", side_effect=[RuntimeError("busy"), None]), \
                patch.object(fleet.asyncio, "sleep") as sleep, redirect_stderr(StringIO()):
            self.assertTrue(await fleet.host_ready("run", None, True))
        sleep.assert_awaited_once_with(30)

    async def test_recover_while_running(self):
        with patch.object(fleet.runner, "job_dir", return_value=fleet.HERE), \
                patch.object(fleet.runner, "check_resources") as resources:
            self.assertTrue(await fleet.host_ready("run", "fleet_0123456789abcdef", True))
        resources.assert_not_called()
