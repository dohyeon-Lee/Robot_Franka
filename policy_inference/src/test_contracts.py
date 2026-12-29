"""Check both downloaded model contracts and reject a mislabeled action space."""
from pathlib import Path
import json
import shutil
import tempfile
import unittest

from safetensors.numpy import load_file

from common import ROOT, load_pi05_config
from contracts import validate_checkpoint,validate_stats
from ft_reference import load_reference,MODEL_FILES,REFERENCE


class ContractTests(unittest.TestCase):
    def model(self,name):
        path=ROOT/'checkpoints'/name
        if not path.is_dir():self.skipTest('Local checkpoint metadata unavailable')
        return path

    def test_snu_step_selection(self):
        from main import model_args
        import sys
        path = ROOT / 'config.yaml'
        if not path.is_file():
            self.skipTest('Local config unavailable')
        for step in (5000, 10000):
            cfg = load_pi05_config(path, step)
            self.assertEqual(Path(cfg['paths']['checkpoint']).name, f'pi05_ft_{step // 1000}k')
            self.assertIn(f'/checkpoints/{step:06d}/', cfg['hf']['path_in_repo'])
            cfg['paths']['inference_env'] = sys.prefix
            self.assertEqual(model_args(cfg, path, 'server')[-2:], ['--ft-step', str(step)])

    def test_snu_normalizers(self):
        for name in ('pi05_ft_5k', 'pi05_ft_10k'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                source = self.model(name)
                report = validate_checkpoint(source)
                self.assertEqual(report['statistics_scope'], 'pretraining')
                self.assertEqual(report['action_space'], 'joint_velocity')
                for filename in (*MODEL_FILES, 'config.json'):
                    shutil.copyfile(source / filename, Path(folder) / filename)
                normalizer = Path(folder) / 'policy_preprocessor_step_3_normalizer_processor.safetensors'
                normalizer.write_bytes(b'invalid')
                with self.assertRaisesRegex(ValueError, 'Unexpected SNU'):
                    validate_checkpoint(Path(folder))

    def test_auto_detect_all_downloaded_models(self):
        for name,expected in [('coffee_v2_100000','joint_velocity'),
                              ('coffee_v3_050000','joint_velocity'),
                              ('coffee_v3_joint_position_050000','joint_position'),
                              ('coffee_v3_play_pt100k_ft005000','joint_velocity')]:
            with self.subTest(name=name):
                report=validate_checkpoint(self.model(name))
                self.assertEqual(report['action_space'],expected)
                self.assertEqual(report['backend_mode'],'original' if expected=='joint_position' else 'droid')

    def test_position_statistics_cannot_be_declared_velocity(self):
        saved=load_file(self.model('coffee_v3_joint_position_050000')/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
        with self.assertRaises(ValueError):validate_stats(saved,'droid/coffee_joint_velocity')

    def test_velocity_statistics_cannot_be_declared_absolute(self):
        saved=load_file(self.model('coffee_v3_050000')/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
        with self.assertRaises(ValueError):validate_stats(saved,'droid/coffee_joint_position')

    def test_ft_subset_requires_verified_reference(self):
        p=self.model('coffee_v3_play_pt100k_ft005000')
        saved=load_file(p/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
        dataset=json.loads((p/'train_config.json').read_text())['dataset']['repo_id']
        with self.assertRaises(ValueError):validate_stats(saved,dataset)
        report=validate_checkpoint(p)
        self.assertEqual(report['statistics_scope'],'verified_selected_episodes')
        self.assertEqual(report['frames'],1693)

    def test_ft_primary_statistics_cannot_change(self):
        p=self.model('coffee_v3_play_pt100k_ft005000')
        saved=load_file(p/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
        ref=load_reference(p,saved)
        saved['action.mean']=saved['action.mean'].copy();saved['action.mean'][0]+=.1
        dataset=json.loads((p/'train_config.json').read_text())['dataset']['repo_id']
        with self.assertRaisesRegex(ValueError,'FT 선택 에피소드 통계 불일치'):
            validate_stats(saved,dataset,ref)

    def test_ft_reference_is_bound_to_checkpoint_configuration(self):
        p=self.model('coffee_v3_play_pt100k_ft005000')
        saved=load_file(p/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)
            for name in (*MODEL_FILES,REFERENCE):shutil.copy2(p/name,target/name)
            cfg=json.loads((target/'train_config.json').read_text());cfg['dataset']['episodes']=[0]
            (target/'train_config.json').write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'현재 체크포인트와 다릅니다'):load_reference(target,saved)

    def test_ambiguous_action_name_is_rejected(self):
        saved=load_file(self.model('coffee_v3_050000')/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
        with self.assertRaisesRegex(ValueError,'자동 판별할 수 없습니다'):
            validate_stats(saved,'droid/coffee_joint_velocity_joint_position_pi05_self123')


if __name__=='__main__':unittest.main()
