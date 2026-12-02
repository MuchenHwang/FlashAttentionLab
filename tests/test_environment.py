from __future__ import annotations

import unittest

import yaml

from flashattentionlab.environment import collect_environment


class EnvironmentSerializationTest(unittest.TestCase):
    def test_snapshot_is_yaml_serializable(self) -> None:
        snapshot = collect_environment().to_dict()
        serialized = yaml.safe_dump(snapshot, sort_keys=False)
        self.assertIn("torch_version:", serialized)
        self.assertIn("cuda_devices:", serialized)


if __name__ == "__main__":
    unittest.main()
