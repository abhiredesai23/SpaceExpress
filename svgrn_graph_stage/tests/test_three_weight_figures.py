import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import anndata as ad
import numpy as np
import pandas as pd
from plot_three_weight_figures import main, resolve, file_sha256

class PilotTest(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(resolve('5-ht7', ['5-HT7']), '5-HT7')
        self.assertEqual(resolve('Dop3', ['LOC408995']), 'LOC408995')
        self.assertIsNone(resolve('Oa1', ['Dop3']))
        with self.assertRaises(ValueError): resolve('Dop3', ['Dop3','LOC408995'])

    def test_end_to_end_rank_order_maps_and_raw_curves(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); graphs=root/'spaceexpress_f2_s18'; aligned=graphs/'shared_alignment'; aligned.mkdir(parents=True)
            n=36; x=np.linspace(-1,1,n); xy=np.c_[x,x*x]; rng=np.random.default_rng(4); inputs={}
            for section in ['f2','s18']:
                g=graphs/section;g.mkdir();maps=[]
                c=pd.DataFrame(dict(node_id=np.arange(n),x=xy[:,0],y=xy[:,1]))
                for d in range(1,5):c[f'intrinsic_{d}']=x*d
                c.to_csv(aligned/f'{section}_coordinates.csv',index=False)
                c[['node_id','x','y']].to_csv(g/'nodes.csv',index=False)
                sr=root/f'{section}_by_source_d';part=sr/'partitions';part.mkdir(parents=True)
                table=pd.DataFrame(dict(TF=['low','high'],TG=['Dop3','Dop3']))
                for group in ['02','022','038','043']:
                    table[f'moran_I_{group}']=.9
                    order=rng.permutation(n); ids=[f'{section}_{group}_{i}' for i in order]
                    obs=pd.DataFrame(dict(source=section,source_d=group,x=xy[order,0],y=xy[order,1]),index=ids)
                    ad.AnnData(np.ones((n,2)),obs=obs).write_h5ad(part/f'{section}_source_d_{group}.h5ad')
                    folder=sr/f'source_d_{group}/stage2/epochs_150/{section}';folder.mkdir(parents=True)
                    for i,node in enumerate(order):
                        value=.8+.02*x[node]+(.1 if section=='s18' else 0)+['02','022','038','043'].index(group)*.002
                        np.savez(folder/f'cell_{i:06d}.npz',TF=['low','high'],TG=['Dop3'],weights=[[.1,value]],cell_id=ids[i],x=xy[node,0],y=xy[node,1],epochs=150)
                        maps.append(dict(source_d=group,cell_index=i,cell_id=ids[i],node_id=int(node)))
                (sr/'spatial_comparison').mkdir();table.to_csv(sr/'spatial_comparison/all_edges_by_source_d.csv',index=False)
                pd.DataFrame(maps).to_csv(g/'cell_mapping.csv',index=False)
                inputs[section]=dict(nodes_sha256=file_sha256(g/'nodes.csv'),mapping_sha256=file_sha256(g/'cell_mapping.csv'))
            np.savez(aligned/'support.npz',supported=np.ones(n,bool),supported_f2=np.ones(n,bool))
            hashes={p.name:file_sha256(p) for p in [aligned/'support.npz',aligned/'f2_coordinates.csv',aligned/'s18_coordinates.csv']}
            (aligned/'alignment_status.json').write_text(json.dumps(dict(output_hashes=hashes)))
            (aligned/'run_manifest.json').write_text(json.dumps(dict(inputs=inputs)))
            out=root/'figures';args=SimpleNamespace(results=str(root),output_dir=str(out),targets=['Dop3','Oa1'],top=1,pdf=True)
            main(args)
            self.assertEqual(json.loads((out/'completion.json').read_text())['plotted_edges'],1)
            ranks=pd.read_csv(out/'Dop3/TF_rankings.csv');self.assertEqual(ranks.TF.iloc[0],'high')
            self.assertAlmostEqual(ranks.mean_f2.iloc[0],.803,places=6)
            curves=pd.read_csv(out/'Dop3/high/combined_source_d/E_curve_values.csv')
            for d in range(1,5):
                v=curves[curves.dimension.eq(d)]
                f=v[v.section.eq('f2')].fitted_weight.to_numpy();s=v[v.section.eq('s18')].fitted_weight.to_numpy()
                np.testing.assert_allclose(s-f,.1,atol=1e-6)
                self.assertGreater(f[-1],f[0])
            self.assertEqual(len(list(out.rglob('D_spatial_weights.png'))),1)
            self.assertFalse(list(out.glob('*/*/source_d_*')))
            self.assertEqual(len(list(out.rglob('E_weight_vs_coordinates.pdf'))),1)
            self.assertEqual(len(list(out.rglob('Figure4_BDE_dimension_*.png'))),0)
            self.assertEqual(len(list((out/'Dop3/high/combined_source_d').glob('*.png'))),3)
            self.assertEqual(len(list((out/'Dop3/high/combined_source_d').glob('*.pdf'))),3)
            combined=pd.read_csv(out/'Dop3/high/combined_source_d/combined_cell_weights.csv')
            fv=combined.loc[combined.section.eq('f2'),'mean_source_d_weight']
            np.testing.assert_allclose(fv,.803+.02*x,atol=1e-7)
            # Reusing caches must preserve results, and changed mappings must be rejected.
            main(args)
            with (graphs/'f2/cell_mapping.csv').open('a') as handle:handle.write('\n')
            with self.assertRaisesRegex(ValueError,'Graph identity changed'): main(args)
            self.assertFalse((out/'completion.json').exists())
            import shutil
            preview=Path('/private/tmp/topweights-preview');shutil.copytree(out,preview,dirs_exist_ok=True)

if __name__=='__main__':unittest.main()
