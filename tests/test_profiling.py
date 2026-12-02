from __future__ import annotations

import unittest

from flashattentionlab.profiling import parse_ncu_csv, parse_supported_metrics


class ProfilingParserTest(unittest.TestCase):
    def test_metric_discovery_parser(self) -> None:
        output = """
        dram__bytes.sum                           Memory bytes
        sm__warps_active.avg.pct_of_peak_sustained_active Occupancy
        not a metric line
        """
        self.assertEqual(
            parse_supported_metrics(output),
            [
                "dram__bytes.sum",
                "sm__warps_active.avg.pct_of_peak_sustained_active",
            ],
        )

    def test_ncu_metric_table_parser(self) -> None:
        output = '''"ID","Process ID","Kernel Name"
"0","123","kernel"

"ID","Metric Name","Metric Unit","Metric Value"
"0","dram__bytes.sum","byte","1024"
"1","sm__warps_active.avg.pct_of_peak_sustained_active","%","50.5"
'''
        self.assertEqual(
            parse_ncu_csv(output),
            [
                {"metric": "dram__bytes.sum", "unit": "byte", "value": 1024.0},
                {
                    "metric": "sm__warps_active.avg.pct_of_peak_sustained_active",
                    "unit": "%",
                    "value": 50.5,
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
