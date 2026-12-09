import csv
import io
import json
from pathlib import Path
import unittest

import numpy as np
from model_runtime.runtime import ContractError, Runtime, decode, preprocess
from model_runtime.import_data import import_record, ImportDataError, preview_upload

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = {"sample_rate_hz":100,"window_samples":128,"stride_samples":10,"input_shape":[1,1,128,1],
            "input_signals":["current_A"],"class_names":["loaded","no_load"],
            "backends":{"ti_quant_pc":{"output_decode":{"kind":"affine_quantized_logits","scale":.125,"zero_point":7}}}}


def recording(n=140, unit=1., time_scale=1.):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["time", "current_A"])
    for i in range(n):
        writer.writerow([i * .01 * time_scale, (.4 + i*.0001) * unit])
    return buffer.getvalue().encode()


class InputContractTests(unittest.TestCase):
    def test_exact_physical_float32_input(self):
        current = np.linspace(-.2, 1.8, 128).tolist()
        tensor = preprocess(current, CONTRACT)
        self.assertEqual(tensor.shape, (1,1,128,1))
        np.testing.assert_array_equal(tensor.reshape(-1),np.asarray(current,dtype=np.float32))

    def test_invalid_input_is_never_normal(self):
        for x in ([0.]*127, [0.]*129, [[0.]*128], [float('nan')]*128, [float('inf')]*128):
            with self.assertRaises(ContractError):
                preprocess(x,CONTRACT)
        for rate in (True,0,99,200,float('nan')):
            with self.assertRaises(ContractError):
                preprocess([0.]*128,CONTRACT,rate)

    def test_integer_output_is_dequantized_before_softmax(self):
        result = decode([[7,15]],CONTRACT,"ti_quant_pc")
        self.assertEqual(result["class_name"],"no_load")
        self.assertAlmostEqual(result["scores"]["no_load"],1/(1+np.exp(-1)),places=12)
        self.assertEqual(result["decoded_logits"],[0.,1.])

    def test_two_column_import_and_units(self):
        raw = recording()
        scaled = recording(unit=1000,time_scale=1000)
        a = import_record(raw,'a.csv',manifest=CONTRACT,time_column=0,current_column=1)
        b = import_record(scaled,'b.csv',manifest=CONTRACT,time_column=0,current_column=1,current_unit='mA',time_unit='ms')
        self.assertIsNone(a['record']['label'])
        self.assertNotIn('voltage_V',a['record'])
        self.assertFalse(a['meta']['trained'])
        np.testing.assert_allclose(a['record']['current_A'],b['record']['current_A'],rtol=0,atol=1e-12)
        self.assertEqual(preview_upload(raw,'a.csv',manifest=CONTRACT)['limits']['min_samples'],128)

    def test_import_rejects_short_nan_bad_timestamps(self):
        values = [recording(n=127), recording().replace(b'0.4\r',b'NaN\r'), recording(time_scale=2),
                  recording().replace(b'0.01,',b'0.0,')]
        for raw in values:
            with self.subTest(raw=raw[:60]):
                with self.assertRaises(ImportDataError):
                    import_record(raw,'a.csv',manifest=CONTRACT,time_column=0,current_column=1)


@unittest.skipUnless((ROOT/'artifacts/active_model.json').exists(),'model not packaged yet')
class PublishedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Runtime(ROOT)

    def test_golden_vectors_match_service_runtime(self):
        runtime = self.runtime
        golden = json.loads((runtime.artifact_dir/'golden_vectors/vectors.json').read_text())
        self.assertEqual(golden['model_id'],runtime.manifest['model_id'])
        for vector in golden['vectors']:
            for backend in ('ti_float_pc','ti_quant_pc'):
                result = runtime.predict(vector['current_A'],backend=backend,end_index=vector['end_index'])
                np.testing.assert_array_equal(result['raw_output'],vector[backend]['raw_output'])
                self.assertEqual(result['class_name'],vector[backend]['class_name'])

    def test_board_is_unavailable(self):
        with self.assertRaises(ContractError):
            self.runtime.predict([0.]*128,backend='ti_npu_board')


if __name__ == '__main__':
    unittest.main()
