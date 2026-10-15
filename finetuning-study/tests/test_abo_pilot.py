import hashlib,importlib.util,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('abo_pilot',Path(__file__).resolve().parents[1]/'abo_pilot.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ProductIdentitySafetyTests(unittest.TestCase):
    def rows(self,tmp):
        rows=[]
        for i,role in enumerate(['Gallery','Query']):
            p=Path(tmp)/str(i);p.write_bytes(str(i).encode())
            rows.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'item_id':'productA','image_id':str(i),'role':role,'physical_id_verified':False})
        return rows
    def test_product_group_does_not_assign_physical_identity(self):
        with tempfile.TemporaryDirectory() as t:
            rows=self.rows(t);self.assertEqual(m.validate_plan(rows),{'productA'});self.assertTrue(all(not r['physical_id_verified'] for r in rows))
    def test_changed_source_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            rows=self.rows(t);Path(rows[0]['path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed source'):m.validate_plan(rows)
    def test_duplicate_source_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            rows=self.rows(t);rows[1]['sha256']=rows[0]['sha256']
            with self.assertRaisesRegex(ValueError,'duplicate'):m.validate_plan(rows)
    def test_physical_promotion_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            rows=self.rows(t);rows[0]['physical_id_verified']=True
            with self.assertRaisesRegex(ValueError,'physical IDs'):m.validate_plan(rows)
    def test_missing_query_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            rows=self.rows(t);rows[1]['role']='Gallery'
            with self.assertRaisesRegex(ValueError,'one gallery'):m.validate_plan(rows)

if __name__=='__main__':unittest.main()
