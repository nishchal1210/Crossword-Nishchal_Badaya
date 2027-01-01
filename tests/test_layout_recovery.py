import contextlib
import io
import unittest
from unittest.mock import patch
from crossword.grid import LayoutNotFound, build_robust

class LayoutRecoveryTests(unittest.TestCase):
    def test_retry_beam(self):
        expected=object()
        with patch("crossword.grid.build",side_effect=[LayoutNotFound("small beam"),expected]) as mock:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(build_robust([],None,width=10),expected)
            self.assertEqual([x.kwargs["width"] for x in mock.call_args_list],[10,30])

    def test_bounded_retry(self):
        with patch("crossword.grid.build",side_effect=LayoutNotFound("no fit")) as mock:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(LayoutNotFound):
                build_robust([],None,width=10)
            self.assertEqual([x.kwargs["width"] for x in mock.call_args_list],[10,30,60])
