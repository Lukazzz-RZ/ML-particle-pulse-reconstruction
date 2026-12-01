import tempfile
import unittest
from pathlib import Path
import numpy as np
import uproot
from src.root_reader import decode_channels, read_event

class RootReaderTests(unittest.TestCase):
    def test_signed_samples(self):
        channels=decode_channels([7,9],[0,65535,32768,32767],2)
        np.testing.assert_array_equal(channels[7],[0,-1])
        np.testing.assert_array_equal(channels[9],[-32768,32767])

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            decode_channels([1,2],[0,1,2],2)

    def test_root_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"events.root"
            with uproot.recreate(p) as f:
                f["events"]={"timestamp":np.array([10,20]),
                    "signal_ids":np.array([[1,2],[3,4]]),
                    "signal_values":np.array([[0,1,2,3],[65535,5,6,7]],dtype=np.uint16)}
            timestamp,channels=read_event(p,1,samples=2)
            self.assertEqual(timestamp,20)
            np.testing.assert_array_equal(channels[3],[-1,5])
            with self.assertRaises(IndexError):
                read_event(p,2,samples=2)

if __name__=="__main__":
    unittest.main()
