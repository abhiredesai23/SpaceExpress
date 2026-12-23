import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd
from test_curve_shapes import score_shapes,score_affine_shapes,basis,bh,read_edge,run,parser,sha


def sample(seed=9,nside=30):
    rng=np.random.default_rng(seed)
    xy=np.array([(i,j) for i in range(nside) for j in range(nside)],float)
    x=(xy[:,0]+rng.uniform(-.2,.2,len(xy)))/(nside-1)
    # Spatially correlated block-level noise plus per-cell measurement error.
    labels=(xy[:,0]//3)*(nside//3)+xy[:,1]//3
    noise=rng.normal(0,.02,int(labels.max())+1)[labels.astype(int)]+rng.normal(0,.01,len(x))
    return x,xy,np.sin(2*np.pi*x)*.06+noise


class ShapeTests(unittest.TestCase):
    def test_affine_invariance_and_peak_changes(self):
        x,xy,y=sample();xs,xys,ys=sample(27)
        options=dict(bootstraps=199,block_multiplier=3,seed=2)
        a,_,_=score_affine_shapes(x,y,xy,xs,ys,xys,**options)
        b,_,_=score_affine_shapes(x,7*y+10,xy,xs,.2*ys-3,xys,**options)
        self.assertAlmostEqual(a['normalized_shape_rms'],b['normalized_shape_rms'],places=9)
        self.assertEqual(a['p_spatial_bootstrap'],b['p_spatial_bootstrap'])
        self.assertGreater(a['p_spatial_bootstrap'],.05)
        # An exact stretched/shifted copy must not be called a shape change.
        exact,_,_=score_affine_shapes(x,y,xy,x,4*y+8,xy,**options)
        self.assertLess(exact['normalized_shape_rms'],1e-8)
        self.assertEqual(exact['p_spatial_bootstrap'],1.)
        changed=ys+.08*np.cos(2*np.pi*xs)
        c,_,_=score_affine_shapes(x,y,xy,xs,changed,xys,**options)
        self.assertLess(c['p_spatial_bootstrap'],.05)
        self.assertGreater(c['normalized_shape_rms'],a['normalized_shape_rms'])

    def test_affine_flat_and_block_guards(self):
        x,xy,y=sample()
        r,_,_=score_affine_shapes(x,np.ones(len(x)),xy,x,y,xy,bootstraps=99,block_multiplier=3)
        self.assertTrue(r['flat_or_nearly_flat_curve']);self.assertTrue(np.isnan(r['p_spatial_bootstrap']))
        r,_,_=score_affine_shapes(x,y,xy,x,y,xy,bootstraps=99,block_multiplier=100)
        self.assertTrue(np.isnan(r['p_spatial_bootstrap']))

    def test_offset_invariance_and_changed_shape(self):
        x,xy,y=sample();xs,xys,ys=sample(27)
        kwargs=dict(bootstraps=199,block_multiplier=3,seed=2)
        a,curves,_=score_shapes(x,y,xy,xs,ys,xys,**kwargs)
        b,_,_=score_shapes(x,y+101,xy,xs,ys-55,xys,**kwargs)
        self.assertAlmostEqual(a['rms_shape_difference'],b['rms_shape_difference'],places=10)
        self.assertEqual(a['p_spatial_bootstrap'],b['p_spatial_bootstrap'])
        self.assertGreater(a['p_spatial_bootstrap'],.05)
        changed=ys+.3*np.cos(2*np.pi*xs)
        c,_,_=score_shapes(x,y,xy,xs,changed,xys,**kwargs)
        self.assertLess(c['p_spatial_bootstrap'],.05)
        self.assertGreater(c['rms_shape_difference'],a['rms_shape_difference']*5)

    def test_scale_metric_flat_curves_and_few_blocks(self):
        x,xy,_=sample();y=.1+np.sin(2*np.pi*x)
        r,_,_=score_shapes(x,y,xy,x,3*y+8,xy,bootstraps=99,block_multiplier=3)
        self.assertLess(r['normalized_shape_rms_descriptive'],1e-8)
        self.assertGreater(r['rms_shape_difference'],.5)
        r,_,_=score_shapes(x,np.ones(len(x)),xy,x,np.ones(len(x))*8,xy,bootstraps=99,block_multiplier=100)
        self.assertTrue(r['flat_or_nearly_flat_curve']);self.assertTrue(np.isnan(r['p_spatial_bootstrap']))
        self.assertTrue(np.isnan(r['normalized_shape_rms_descriptive']))

    def test_bh_and_basis(self):
        b=basis(np.linspace(0,1,100),0,1)
        self.assertEqual(b.shape,(100,15));np.testing.assert_allclose(b.sum(axis=1),1)
        np.testing.assert_allclose(bh([.01,.04,.03]),[.03,.04,.04])

    def test_end_to_end_shuffled_cell_exports_and_input_integrity(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);alignment=root/'alignment';alignment.mkdir();figures=root/'figures';figures.mkdir()
            coord={};frames=[];n=900;rng=np.random.default_rng(17)
            for section,seed in [('f2',9),('s18',27)]:
                x,xy,y=sample(seed);c=pd.DataFrame(dict(node_id=np.arange(n),x=xy[:,0],y=xy[:,1]))
                for d in range(1,5):c[f'intrinsic_{d}']=x*d
                c.to_csv(alignment/f'{section}_coordinates.csv',index=False);coord[section]=c
                a=c[['node_id','x','y']].copy();a['section']=section;a['mean_source_d_weight']=y+(1 if section=='s18' else 0)
                frames.append(a.iloc[rng.permutation(n)])
            np.savez(alignment/'support.npz',supported=np.ones(n,bool),supported_f2=np.ones(n,bool))
            hashes={name:sha(alignment/name) for name in ['f2_coordinates.csv','s18_coordinates.csv','support.npz']}
            (alignment/'alignment_status.json').write_text(json.dumps(dict(output_hashes=hashes)))
            (figures/'method.json').write_text(json.dumps(dict(alignment_hashes=hashes,source_d_combination='Arithmetic mean of four weights')))
            target=figures/'Dop3';target.mkdir();pd.DataFrame([dict(rank=1,TF='TF1',TG='Dop3'),dict(rank=2,TF='TF2',TG='Dop3')]).to_csv(target/'TF_rankings.csv',index=False)
            dest=target/'TF1/combined_source_d';dest.mkdir(parents=True)
            path=dest/'combined_cell_weights.csv';pd.concat(frames).to_csv(path,index=False)
            second=target/'TF2/combined_source_d';second.mkdir(parents=True);shutil.copy(path,second/'combined_cell_weights.csv')
            args=parser().parse_args(['--figures-root',str(figures),'--alignment-dir',str(alignment),'--output-dir',str(root/'output'),
                '--targets','Dop3','--top','2','--bootstraps','99','--block-multipliers','3','2'])
            run(args)
            result=pd.read_csv(root/'output/shape_test_summary.csv')
            self.assertEqual(len(result),16);self.assertEqual(result.primary.sum(),8)
            self.assertTrue(result.loc[result.primary,'q_BH_pilot_primary'].notna().all())
            self.assertTrue(result.loc[~result.primary,'q_BH_pilot_primary'].isna().all())
            named=root/'output/Dop3/TF1/TF1__to__Dop3__f2_vs_s18__offset_and_scale.png'
            self.assertTrue(named.is_file())
            self.assertFalse((named.parent/'shape_comparison.png').exists())
            self.assertTrue(result.test_type.eq('offset_and_positive_scale').all())
            names=[p.name for p in (root/'output').rglob('*.png')]
            self.assertEqual(len(names),2);self.assertEqual(len(set(names)),2)
            self.assertEqual(len(pd.read_csv(root/'output/figure_manifest.csv')),2)
            original=read_edge(path,coord)['f2'];np.testing.assert_allclose(original,frames[0].set_index('node_id').loc[range(n)].mean_source_d_weight)
            a=pd.read_csv(path);a.loc[0,'x']+=1;a.to_csv(path,index=False)
            with self.assertRaises(AssertionError):read_edge(path,coord)
            shutil.copytree(root/'output','/private/tmp/shape-pilot-preview',dirs_exist_ok=True)

if __name__=='__main__':unittest.main()
