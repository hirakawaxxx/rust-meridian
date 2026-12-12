"""本家で小さいモデルを学習して save_meridian し、中身を棚卸しする。"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from common import make_data, official_input_data

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
csv, cfg = make_data(out)
from meridian.model import model, spec
from meridian.schema.serde import meridian_serde

idata = official_input_data(csv, cfg)
mmm = model.Meridian(input_data=idata, model_spec=spec.ModelSpec(max_lag=8))
mmm.sample_prior(50, seed=1)
mmm.sample_posterior(n_chains=2, n_adapt=100, n_burnin=0, n_keep=100, seed=1)
meridian_serde.save_meridian(mmm, os.path.join(out, "official.binpb"))
meridian_serde.save_meridian(mmm, os.path.join(out, "official.txtpb"))

inv = {}
for g in mmm.inference_data.groups():
    ds = mmm.inference_data[g]
    inv[g] = {
        "dims": {k: int(v) for k, v in ds.sizes.items()},
        "vars": {n: list(ds[n].dims) for n in ds.data_vars},
    }
print(json.dumps(inv, indent=1))
print("binpb bytes", os.path.getsize(os.path.join(out, "official.binpb")))
