import json
from pathlib import Path
import sys
import unittest

EXAMPLES = Path(__file__).resolve().parents[1] / 'skills/inference-optimisation/examples'
sys.path.insert(0, str(EXAMPLES.parent / 'scripts'))
import bench


class RecipeTests(unittest.TestCase):
    def test_all_benchmark_configs_pass_command_validation(self):
        for path in EXAMPLES.glob('config-*.json'):
            with self.subTest(path=path.name):
                cfg = json.loads(path.read_text())
                bench.validate_commands(cfg)
                self.assertTrue(cfg['model'])
                self.assertGreater(cfg['concurrency'], 0)

    def test_gitops_stub_is_inert_and_service_selects_deployment(self):
        app = json.loads((EXAMPLES / 'argocd-application.json').read_text())
        deployment = json.loads((EXAMPLES / 'kubernetes/deployment.json').read_text())
        service = json.loads((EXAMPLES / 'kubernetes/service.json').read_text())
        self.assertNotIn('automated', app['spec'].get('syncPolicy', {}))
        self.assertEqual(deployment['spec']['replicas'], 0)
        self.assertEqual(service['spec']['type'], 'ClusterIP')
        labels = deployment['spec']['template']['metadata']['labels']
        self.assertEqual(service['spec']['selector'], labels)
        self.assertEqual(deployment['spec']['selector']['matchLabels'], labels)
        pod = deployment['spec']['template']['spec']
        self.assertFalse(pod['automountServiceAccountToken'])
        self.assertTrue(pod['containers'][0]['volumeMounts'][0]['readOnly'])
