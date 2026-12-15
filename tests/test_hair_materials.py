import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/hair_materials/VTuber_Hair_MToon.py'


class TestHairMaterials(unittest.TestCase):
    def load_script(self):
        tree = ast.parse(SCRIPT.read_text(encoding='utf-8'))
        tree.body = [node for node in tree.body if not isinstance(node, ast.Import)]
        env = {'__name__': 'hair_test'}
        exec(compile(tree, str(SCRIPT), 'exec'), env)
        return env

    def test_linear_hex(self):
        convert = self.load_script()['linear_hex']
        self.assertEqual(convert('#000000'), (0.0, 0.0, 0.0))
        self.assertEqual(convert('#FFFFFF'), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(convert('#808080')[0], 0.2158605, places=6)
        for invalid in ('#FFF', '##123456', '-12345', 'GG1234', '12 456'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                convert(invalid)

    def test_first_setup_policy(self):
        env = self.load_script()
        decide = env['should_assign_base']
        blank = SimpleNamespace(material_slots=[])
        existing = SimpleNamespace(material_slots=[SimpleNamespace(material={})])
        self.assertTrue(decide(blank, {}))
        self.assertFalse(decide(existing, {}))
        env['REPLACE_EXISTING_ON_FIRST_SETUP'] = True
        self.assertTrue(decide(existing, {}))
        self.assertFalse(decide(existing, {env['NAMES'][0]: 0}))

    def test_rerun_preserves_face_assignments(self):
        env = self.load_script()
        tag, names = env['TAG'], env['NAMES']
        slots = [SimpleNamespace(material={}),
                 SimpleNamespace(material={tag: names[0]}),
                 SimpleNamespace(material={tag: names[1]}),
                 SimpleNamespace(material={tag: names[2]})]
        faces = [SimpleNamespace(material_index=i) for i in range(4)]
        mesh = SimpleNamespace(users=1, library=None, polygons=faces, update=lambda: None)
        obj = SimpleNamespace(type='MESH', data=mesh, library=None, material_slots=slots, name='TestHair')
        env['bpy'] = SimpleNamespace(
            context=SimpleNamespace(mode='OBJECT', selected_objects=[obj]),
            types=SimpleNamespace(Material=SimpleNamespace(vrm_addon_extension=True)))
        env['make_material'] = lambda name, base, shade: {tag: name, 'base': base}
        env['setup']()
        self.assertEqual([face.material_index for face in faces], [0, 1, 2, 3])
        self.assertEqual(slots[0].material, {})
        self.assertEqual([slot.material[tag] for slot in slots[1:]], list(names))


if __name__ == '__main__':
    unittest.main()
