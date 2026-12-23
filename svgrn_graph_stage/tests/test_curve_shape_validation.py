import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from validate_curve_shapes import (spatial_pairs,variogram,fit_covariance,
    ExponentialField,interval,summarize,parser,run)
from test_curve_shapes import sha


class ValidationTests(unittest.TestCase):
    def test_fft_covariance_and_memory_cap(self):
        xy=np.array([(i,j) for i in range(6) for j in range(6)],float)
        model=dict(variance=1.,nugget_fraction=.2,exponential_scale=3.)
        f=ExponentialField(xy,model);rng=np.random.default_rng(7)
        draws=np.array([f.draw(rng) for _ in range(2000)])
        covariance=np.cov(draws,rowvar=False)
        self.assertAlmostEqual(covariance[0,0],1.,delta=.1)
        expected=.8*np.exp(-np.linalg.norm(xy[0]-xy[1])/3)
        self.assertAlmostEqual(covariance[0,1],expected,delta=.08)
        self.assertLessEqual(f.info['max_snap_distance_over_covariance_scale'],.15)
        with self.assertRaises(ValueError):ExponentialField(xy,model,max_grid_points=16)

    def test_variogram_fit_and_pair_integrity(self):
        xy=np.array([(i,j) for i in range(30) for j in range(30)],float)
        pairs=spatial_pairs(xy,anchors=200,random_pairs=1000)
        self.assertTrue(np.all(pairs['i']<pairs['j']))
        self.assertEqual(len(np.unique(pairs['i']*len(xy)+pairs['j'])),len(pairs['i']))
        profile=variogram(np.ones(len(xy)),pairs)
        self.assertTrue(profile.semivariance.eq(0).all())
        d=np.geomspace(.25,20,20)
        exact=pd.DataFrame(dict(direction='all',pairs=100,distance=d,semivariance=.2+.8*(1-np.exp(-d/3))))
        m=fit_covariance(exact,1.,1.,40.)
        self.assertAlmostEqual(m['exponential_scale'],3.,places=4)
        self.assertAlmostEqual(m['nugget_fraction'],.2,places=4)
        self.assertFalse(m['poor_isotropic_fit'])

    def test_false_positive_summary_does_not_certify(self):
        rows=[]
        for i in range(100):
            rows.append(dict(TF='TF1',TG='TG1',dimension=1,range_factor=1.,block_multiplier=20.,
                simulation=i,p_spatial_bootstrap=.01 if i<20 else .5))
        r=summarize(pd.DataFrame(rows),100).iloc[0]
        self.assertEqual(r.diagnostic,'false_positive_inflation_flag')
        self.assertGreater(r.binomial_ci_low,.05)
        self.assertEqual(interval(0,100)[0],0.)
        rows[0]['p_spatial_bootstrap']=np.nan
        self.assertEqual(summarize(pd.DataFrame(rows),100).iloc[0].diagnostic,'simulation_failures_review')

    def test_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);a=root/'alignment';a.mkdir();f=root/'figures';f.mkdir()
            frames=[];n=30;xy=np.array([(i,j) for i in range(n) for j in range(n)],float)
            x=xy[:,0]/(n-1);model=dict(variance=.03,nugget_fraction=.3,exponential_scale=1.5)
            generator=ExponentialField(xy,model)
            for section,seed in [('f2',1),('s18',2)]:
                c=pd.DataFrame(dict(node_id=np.arange(len(x)),x=xy[:,0],y=xy[:,1]))
                for d in range(1,5):c[f'intrinsic_{d}']=x*d
                c.to_csv(a/f'{section}_coordinates.csv',index=False)
                frame=c[['node_id','x','y']].copy();frame['section']=section
                frame['mean_source_d_weight']=np.sin(2*np.pi*x)+generator.draw(np.random.default_rng(seed))+(2 if section=='s18' else 0)
                frames.append(frame)
            np.savez(a/'support.npz',supported=np.ones(len(x),bool),supported_f2=np.ones(len(x),bool))
            hashes={name:sha(a/name) for name in ['f2_coordinates.csv','s18_coordinates.csv','support.npz']}
            (a/'alignment_status.json').write_text(json.dumps(dict(output_hashes=hashes)))
            (f/'method.json').write_text(json.dumps(dict(alignment_hashes=hashes,source_d_combination='Arithmetic mean of four weights')))
            target=f/'Dop3';target.mkdir();pd.DataFrame([dict(rank=1,TF='TF1',TG='Dop3')]).to_csv(target/'TF_rankings.csv',index=False)
            dest=target/'TF1/combined_source_d';dest.mkdir(parents=True)
            pd.concat(frames).to_csv(dest/'combined_cell_weights.csv',index=False)
            args=parser().parse_args(['--figures-root',str(f),'--alignment-dir',str(a),'--output-dir',str(root/'out'),
                '--top','1','--targets','Dop3','--dimensions','2','--null-runs','2','--bootstraps','99',
                '--block-multipliers','3','4','--range-factors','1'])
            run(args)
            checkpoint=root/'out/Dop3/TF1/dimension_2/null_simulations.csv'
            initial=checkpoint.read_bytes();result=pd.read_csv(checkpoint)
            self.assertEqual(len(result),4);self.assertTrue(result.p_spatial_bootstrap.notna().all())
            report=json.loads((root/'out/completion.json').read_text())
            self.assertFalse(report['scientifically_validated'])
            self.assertTrue((checkpoint.parent/'TF1__to__Dop3__dim_2__residual_dependence.png').exists())
            # A full rerun reuses simulation rows instead of duplicating them.
            run(args);self.assertEqual(checkpoint.read_bytes(),initial)
            args.output_dir=str(root/'failed_simulator')
            with patch('validate_curve_shapes.ExponentialField',side_effect=ValueError('memory cap test')):
                run(args)
            failed=pd.read_csv(root/'failed_simulator/calibration_summary.csv')
            self.assertTrue(failed.valid.eq(0).all())
            self.assertTrue(failed.diagnostic.eq('simulation_failures_review').all())
            self.assertFalse(json.loads((root/'failed_simulator/completion.json').read_text())['all_tests_evaluable'])
            # Model-parameter changes cannot silently reuse old simulations.
            args.output_dir=str(root/'out')
            args.null_runs=3
            with self.assertRaises(ValueError):run(args)


if __name__=='__main__':unittest.main()
