import json


def master_configuration():
    return {
        "FLEXLB_CONFIG": '{ "schemaVersion": 3, "requestLifecycle": {"request": {"timeoutMs": 60000}} }',
        "MODEL_SERVICE_CONFIG": json.dumps(
            {
                "service_id": "aigc.text-generation.generation.mock",
                "role_endpoints": [
                    {
                        "group": "group",
                        "prefill_endpoint": {"address": "p-domain", "protocol": "grpc"},
                        "decode_endpoint": {"address": "d-domain", "protocol": "grpc"},
                    }
                ],
                "hosts": {"p-domain": ["old-host:9000"]},
            }
        ),
    }
