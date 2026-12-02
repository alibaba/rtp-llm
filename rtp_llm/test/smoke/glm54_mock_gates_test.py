import json
import math
import struct
import unittest

from smoke.data.model.glm5.glm54_mock_gates import make_mock_gate_shard


class Glm54MockGatesTest(unittest.TestCase):
    def test_serialized_gates_are_distinct_and_token_dependent(self):
        hidden_size = 32
        keys, shard, payload_size = make_mock_gate_shard(hidden_size)
        self.assertEqual((keys, shard, payload_size), make_mock_gate_shard(hidden_size))
        (header_size,) = struct.unpack_from("<Q", shard)
        payload_start = 8 + header_size
        header = json.loads(shard[8:payload_start])
        self.assertEqual(tuple(header), keys)
        self.assertEqual(len(keys), 4)
        self.assertEqual(payload_size, 4 * hidden_size * 4)
        self.assertEqual(len(shard) - payload_start, payload_size)

        def tensor(name, shape):
            spec = header[name]
            self.assertEqual(spec["dtype"], "F32")
            self.assertEqual(spec["shape"], shape)
            start, end = spec["data_offsets"]
            self.assertEqual(end - start, 4 * hidden_size)
            return struct.unpack_from(f"<{hidden_size}f", shard, payload_start + start)

        beta = []
        for pass_index in range(2):
            prefix = f"model.loop_damp_gates.{pass_index}"
            gain = tensor(f"{prefix}.norm.weight", [hidden_size])
            projection = tensor(f"{prefix}.proj.weight", [1, hidden_size])
            # Compare a token with only the first channel set to its negation.
            score = math.sqrt(hidden_size) * gain[0] * projection[0]
            coefficient = 1 / (1 + math.exp(-score))
            opposite = 1 / (1 + math.exp(score))
            self.assertTrue(0 < coefficient < 1)
            self.assertNotEqual(coefficient, opposite)
            beta.append(coefficient)
        self.assertNotEqual(beta[0], beta[1])

    def test_nonpositive_or_nonintegral_hidden_size_rejected(self):
        for hidden_size in (0, -1, False, 1.5):
            with self.subTest(hidden_size=hidden_size):
                with self.assertRaises(ValueError):
                    make_mock_gate_shard(hidden_size)


if __name__ == "__main__":
    unittest.main()
