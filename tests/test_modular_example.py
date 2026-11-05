import unittest
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('Optional PyTorch tests')
from examples.demo_model import DemoConfig, OneLayerTransformer, build_data, fixed_probe_tokens
from examples.train_modular import jsonable, RESUME_FIELDS, validate_resume_settings


class ModularExampleTests(unittest.TestCase):
    def test_mod47_domains_labels_and_model_output(self):
        for task in ['addition','multiplication']:
            cfg = DemoConfig(task=task,p=47)
            data = build_data(cfg)
            x,y = data['tokens'],data['targets']
            self.assertEqual(len(x),(46 if task=='multiplication' else 47)**2)
            self.assertEqual(cfg.vocab_size,48)
            self.assertTrue((x[:,2]==47).all())
            target = (x[:,0]*x[:,1])%47-1 if task=='multiplication' else (x[:,0]+x[:,1])%47
            np.testing.assert_array_equal(y,target)
            self.assertEqual(set(y),set(range(cfg.num_classes)))
            train = {tuple(row) for row in data['train_tokens']}
            test = {tuple(row) for row in data['test_tokens']}
            self.assertFalse(train & test)
            self.assertEqual(len(train)+len(test),len(x))
            probes = fixed_probe_tokens(cfg,data)
            self.assertTrue(all(tuple(row) in test for row in probes))
            with torch.no_grad():
                logits,q,k = OneLayerTransformer(cfg)(torch.tensor(probes[:2]))
            self.assertEqual(tuple(logits.shape),(2,cfg.num_classes))
            self.assertEqual(tuple(q.shape),(2,4,3,32))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(tuple(k.shape),tuple(q.shape))

    def test_prime_validation_and_default_compatibility(self):
        for p in [True,2,4,49,47.0]:
            with self.assertRaises(ValueError):
                DemoConfig(p=p).validate()
        self.assertEqual(DemoConfig().p,113)
        self.assertEqual(DemoConfig().vocab_size,114)
        self.assertEqual(DemoConfig(task='multiplication').num_classes,112)

    def test_numeric_diagnostics_serialize_without_invalid_json(self):
        values = {'locals':np.array([0.2,np.nan,np.inf]),'numeric_pass':np.bool_(False)}
        self.assertEqual(jsonable(values),{'locals':[.2,None,None],'numeric_pass':False})

    def test_resume_rejects_architecture_optimizer_and_seed_changes(self):
        original={key:key for key in RESUME_FIELDS}
        for field in ['optimizer','d_model','model_seed','p','torch','device']:
            changed={**original,field:'different'}
            with self.assertRaisesRegex(ValueError,field):
                validate_resume_settings(original,changed)
        with self.assertRaises(ValueError):
            validate_resume_settings({},original)

    def test_resume_checks_model_code_fingerprint(self):
        original={**{key:key for key in RESUME_FIELDS},'model_source_sha256':'abc'}
        self.assertTrue(validate_resume_settings(original,original.copy()))
        with self.assertRaisesRegex(ValueError,'source'):
            validate_resume_settings(original,{**original,'model_source_sha256':'def'})

    def test_legacy_resume_reports_unverified_source_identity(self):
        legacy={key:key for key in RESUME_FIELDS}
        self.assertFalse(validate_resume_settings(legacy,{**legacy,'model_source_sha256':'abc'}))


if __name__=='__main__':
    unittest.main()
